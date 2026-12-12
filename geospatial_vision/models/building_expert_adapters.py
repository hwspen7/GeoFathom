"""Operator-local, isolated pretrained expert inference adapters.

Upstream code and weights are not bundled, downloaded or executed by CI.
Each adapter refuses silent CUDA fallback. Always use reviewed checkpoints.
"""

from pathlib import Path
from contextlib import contextmanager
import os
import sys

import numpy as np

from .building_experts import PROMPTS, from_polygon, shift_roof, hisup_polygons
from .building_candidate_pool import candidate


@contextmanager
def hisup_numpy_compatibility():
    """Restore only the legacy aliases used by pinned HiSup, within its calls.

    np.int was the builtin int, and np.int0 was np.intp. Avoid changing
    upstream files or requiring an obsolete NumPy distribution.
    """
    added = []
    try:
        for name, value in (("int", int), ("int0", np.intp)):
            if name not in vars(np):
                setattr(np, name, value)
                added.append(name)
        yield
    finally:
        for name in added:
            delattr(np, name)


def hisup(checkpoint, device):
    import torch
    from hisup.config import cfg
    from hisup.detector import BuildingDetector
    from hisup.dataset.transforms import Compose, ResizeImage, ToTensor, Normalize

    cfg = cfg.clone()
    cfg.merge_from_file("config-files/crowdai_hrnet48.yaml")
    cfg.MODEL.PRETRAINED = ""
    cfg.MODEL.DEVICE = device
    with hisup_numpy_compatibility():
        model = BuildingDetector(cfg, test=True)
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in raw["model"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    # Identical upstream image transform without importing training datasets.
    transform = Compose(
        [
            ResizeImage(cfg.DATASETS.IMAGE.HEIGHT, cfg.DATASETS.IMAGE.WIDTH),
            ToTensor(),
            Normalize(
                cfg.DATASETS.IMAGE.PIXEL_MEAN,
                cfg.DATASETS.IMAGE.PIXEL_STD,
                cfg.DATASETS.IMAGE.TO_255,
            ),
        ]
    )

    def predict(rgb):
        if rgb.shape != (300, 300, 3):
            raise ValueError("HiSup CrowdAI expects 300px source tiles")
        with hisup_numpy_compatibility(), torch.inference_mode():
            tensor = transform(rgb.astype(float))[None].to(device)
            out, _ = model(tensor, [{"height": 300, "width": 300}])
        result = []
        polys, scores = out["polys_pred"][0], out["scores"][0]
        if len(polys) != len(scores):
            raise ValueError("HiSup polygon/score count differs")
        for p, score in zip(polys, scores):
            result.extend(hisup_polygons(p, rgb.shape[:2], float(score)))
        # Retain native segmentation evidence even if polygon reconstruction
        # fails; source alternatives share the HiSup family.
        from scipy import ndimage as ndi

        prob = np.asarray(out["mask_pred"][0], np.float32)
        if prob.shape != rgb.shape[:2] or not np.isfinite(prob).all():
            raise ValueError("HiSup dense mask grid differs")
        for threshold in (0.35, 0.5, 0.65):
            ids, _ = ndi.label(prob >= threshold)
            for j, w in enumerate(ndi.find_objects(ids), 1):
                m = ids[w] == j
                if m.sum() < 4:
                    continue
                c = candidate(
                    m,
                    offset=(w[0].start, w[1].start),
                    family="hisup",
                    source="crowdai-dense-" + str(threshold),
                    representation="mask",
                    score=float(prob[w][m].mean()),
                )
                if c is not None:
                    result.append(c)
        return result

    return predict


def sam3(checkpoint, device):
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        compile=False,
    )
    processor = Sam3Processor(model, device=device, confidence_threshold=0.25)

    def predict(rgb):
        # Upstream fused MLP explicitly produces BF16 activations even when
        # model weights are FP32. Keep the image and every text forward in
        # the same autocast context, without changing the upstream checkout.
        result = []
        with (
            torch.inference_mode(),
            torch.autocast(device_type=device, dtype=torch.bfloat16),
        ):
            state = processor.set_image(Image.fromarray(rgb))
            for prompt in PROMPTS:
                processor.reset_all_prompts(state)
                state = processor.set_text_prompt(prompt=prompt, state=state)
                # NumPy cannot represent torch BF16 scores. Preserve masks
                # as boolean and export scores as FP32 before crossing to CPU.
                masks = state["masks"].detach().bool().cpu().numpy()
                scores = (
                    state["scores"].detach().float().cpu().numpy().reshape(-1)
                )
                if masks.ndim == 4 and masks.shape[1] == 1:
                    masks = masks[:, 0]
                if masks.shape != (len(scores), *rgb.shape[:2]):
                    raise ValueError("SAM3 did not return native tile masks")
                for m, score in zip(masks, scores):
                    c = candidate(
                        m,
                        family="sam3",
                        source=prompt,
                        representation="mask",
                        score=float(score),
                    )
                    if c is not None:
                        result.append(c)
        return result

    return predict


def loft(checkpoint, device):
    from mmdet.apis import init_detector, inference_detector

    config = "configs/loft_foa/loft_foa_r50_fpn_2x_bonai.py"
    model = init_detector(config, str(checkpoint), device=device)

    def predict(rgb):
        output = inference_detector(model, rgb[:, :, ::-1].copy())
        if not isinstance(output, tuple) or len(output) not in (3, 4):
            raise ValueError("Unexpected BONAI roof/offset inference contract")
        boxes, masks, offsets = output[:3]
        if isinstance(masks, tuple):
            masks = masks[0]
        if isinstance(offsets, tuple):
            offsets = offsets[0]
        scores = np.concatenate(boxes, axis=0)[:, -1]
        flat = [m for group in masks for m in group]
        offsets = np.asarray(offsets)
        if len(flat) != len(scores) or offsets.shape != (len(scores), 2):
            raise ValueError("LOFT detection, roof and offset arrays disagree")
        result = []
        for roof, score, (dx, dy) in zip(flat, scores, offsets):
            if score < 0.25:
                continue
            roof = np.asarray(roof, bool)
            if roof.shape != rgb.shape[:2]:
                raise ValueError("LOFT roof not on native tile grid")
            # Keep both representations for separate oracle diagnostics.
            for name, m in (
                ("roof", roof),
                ("footprint", shift_roof(roof, dx, dy)),
            ):
                c = candidate(
                    m,
                    family="loft",
                    source=name,
                    representation="mask",
                    score=float(score),
                    metadata={"roof_offset_xy": [float(dx), float(dy)]},
                )
                if c is not None:
                    result.append(c)
        return result

    return predict


def acpv(checkpoint, device, auxiliary):
    """Published WHU binary model: DDIM, KL decoder, vertices and PSLG."""
    import json
    from tempfile import TemporaryDirectory
    import torch
    from omegaconf import OmegaConf
    import yaml
    from topomapper.config import cfg
    from topomapper.upernet_detector_vh_m_ldm import BuildingUPerNetDetector
    from latent_decoder_accelerated import LatentDecoder
    from tools.extract_vertices_from_heatmap import extract_vertices
    from tools.polygonize_pslg_one_image import process_one_image_categories
    from .building_experts import coco_candidates

    cfg = cfg.clone()
    cfg.merge_from_file(
        "config-files/whu_building_vmamba-small_512_vh_m_ldm_kl4_b8.yaml"
    )
    cfg.MODEL.DEVICE = device
    cfg.MODEL.BACKBONE.PRETRAINED = str(auxiliary["vmamba"])
    cfg.SAMPLER = "ddim"
    cfg.DDIM_STEPS = 200
    model = BuildingUPerNetDetector(cfg, test=True)
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in raw["model"].items()}
    if "model_ema" in raw:
        state.update({"model_ema." + k: v for k, v in raw["model_ema"].items()})
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    with open("config-files/autoencoder_kl_f4.yaml", encoding="utf-8") as f:
        ae_cfg = OmegaConf.create(
            yaml.safe_load(f)
        ).model.params.first_stage_config
    # Do not let upstream silently accept missing decoder tensors.
    ae_cfg.params.ckpt_path = None
    decoder = LatentDecoder(ae_cfg, scale_factor=0.086164)
    vae_raw = torch.load(
        str(auxiliary["vae"]), map_location="cpu", weights_only=True
    )
    vae_state = vae_raw.get("state_dict", vae_raw)
    required = decoder.model.state_dict()
    decoder.model.load_state_dict(
        {k: vae_state[k] for k in required}, strict=True
    )
    decoder.to(device)
    mean = np.array(cfg.DATASETS.IMAGE.PIXEL_MEAN, np.float32)
    std = np.array(cfg.DATASETS.IMAGE.PIXEL_STD, np.float32)

    def predict(rgb):
        # Stable per-image seed permits cache continuation.
        import hashlib

        seed = int.from_bytes(
            hashlib.sha256(rgb.tobytes()).digest()[:4], "little"
        )
        torch.manual_seed(seed)
        x = np.ascontiguousarray(
            ((rgb.astype(np.float32) - mean) / std).transpose(2, 0, 1)
        )
        with torch.inference_mode():
            output, _ = model(torch.from_numpy(x[None]).to(device))
            seg = output["seg_mask"][0].detach().cpu().numpy()
            prob = output["mask_prob"][0, 1].detach().cpu().numpy()
            heat = (
                decoder.decode(output["vertex_heatmap_latent_recon"])[0]
                .float()
                .cpu()
                .numpy()
            )
        if (
            seg.shape != (512, 512)
            or prob.shape != seg.shape
            or heat.shape != (3, 512, 512)
        ):
            raise ValueError("ACPV native field layout differs")
        if not np.isfinite(heat).all() or not np.isfinite(prob).all():
            raise ValueError("ACPV nonfinite fields")
        vertices = extract_vertices(heat, 0.5, 1000, 3)
        with TemporaryDirectory(prefix="geofathom-acpv-") as tmp:
            segfile = Path(tmp) / "mask.npy"
            verticesfile = Path(tmp) / "vertices.json"
            np.save(segfile, seg, allow_pickle=False)
            verticesfile.write_text(json.dumps(vertices), encoding="utf-8")
            # WHU binary configuration explicitly sets background=0, building=1.
            instances = process_one_image_categories(
                str(segfile),
                str(verticesfile),
                [1],
                dist_thresh=5.0,
                corner_eps=2.0,
                vss=True,
                dp_fix=True,
            ).get(1, [])
        records = [
            {"segmentation": rings, "ring_semantics": "exterior_then_holes"}
            for rings in instances
            if rings
        ]
        return coco_candidates(records, seg.shape, family="acpv")

    return predict


def load(name, upstream, checkpoint, device, auxiliary=None):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    # Enforce tensor-only loading even for legacy upstream load_checkpoint.
    from tooling.building_external_predict import safe_load

    safe_load(torch)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    if name == "acpv":
        return acpv(checkpoint, device, auxiliary or {})
    if name in (
        "rsprompter",
        "polyrcnn",
        "polyworld",
        "hot-dino-large",
        "satlas-building",
        "roipoly",
    ):
        from .building_additional_adapters import rsprompter, polyrcnn, polyworld, hot_dino_large, satlas_building, roipoly

        return {
            "rsprompter": rsprompter,
            "polyrcnn": polyrcnn,
            "polyworld": polyworld,
            "hot-dino-large": hot_dino_large,
            "satlas-building": satlas_building,
            "roipoly": roipoly,
        }[name](checkpoint, device, auxiliary or {})
    return {"hisup": hisup, "sam3": sam3, "loft": loft}[name](
        checkpoint, device
    )
