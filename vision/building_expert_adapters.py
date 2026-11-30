"""Operator-local, isolated pretrained expert inference adapters.

Upstream code and weights are not bundled, downloaded or executed by CI.
Each adapter refuses silent CUDA fallback. Always use reviewed checkpoints.
"""
from pathlib import Path
import os
import sys

import numpy as np

from .building_experts import PROMPTS, from_polygon, shift_roof
from .building_candidate_pool import candidate


def hisup(checkpoint, device):
    import torch
    from hisup.config import cfg
    from hisup.detector import BuildingDetector
    from hisup.dataset.build import build_transform
    cfg = cfg.clone()
    cfg.merge_from_file("config-files/crowdai_hrnet48.yaml")
    cfg.MODEL.PRETRAINED = ""
    cfg.MODEL.DEVICE = device
    model = BuildingDetector(cfg, test=True)
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in raw["model"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    transform = build_transform(cfg)

    def predict(rgb):
        if rgb.shape != (300, 300, 3):
            raise ValueError("HiSup CrowdAI expects 300px source tiles")
        with torch.inference_mode():
            tensor = transform(rgb.astype(float))[None].to(device)
            out, _ = model(tensor, [{"height": 300, "width": 300}])
        result = []
        polys, scores = out["polys_pred"][0], out["scores"][0]
        if len(polys) != len(scores):
            raise ValueError("HiSup polygon/score count differs")
        for p, score in zip(polys, scores):
            c = from_polygon(p, rgb.shape[:2], "hisup", "crowdai-hrnet48", float(score))
            if c is not None:
                result.append(c)
        return result
    return predict


def sam3(checkpoint, device):
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False,
                                   device=device, eval_mode=True, compile=False)
    processor = Sam3Processor(model, device=device, confidence_threshold=.25)

    def predict(rgb):
        state = processor.set_image(Image.fromarray(rgb))
        result = []
        for prompt in PROMPTS:
            processor.reset_all_prompts(state)
            state = processor.set_text_prompt(prompt=prompt, state=state)
            masks = state["masks"].detach().cpu().numpy()
            scores = state["scores"].detach().cpu().numpy().reshape(-1)
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            if masks.shape != (len(scores), *rgb.shape[:2]):
                raise ValueError("SAM3 did not return native tile masks")
            for m, score in zip(masks, scores):
                c = candidate(m.astype(bool), family="sam3", source=prompt,
                              representation="mask", score=float(score))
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
            if score < .25:
                continue
            roof = np.asarray(roof, bool)
            if roof.shape != rgb.shape[:2]:
                raise ValueError("LOFT roof not on native tile grid")
            # Keep both representations for separate oracle diagnostics.
            for name, m in (("roof", roof), ("footprint", shift_roof(roof, dx, dy))):
                c = candidate(m, family="loft", source=name, representation="mask",
                              score=float(score), metadata={"roof_offset_xy": [float(dx), float(dy)]})
                if c is not None:
                    result.append(c)
        return result
    return predict


def load(name, upstream, checkpoint, device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    # Enforce tensor-only loading even for legacy upstream load_checkpoint.
    from scripts.building_external_predict import safe_load
    safe_load(torch)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    return {"hisup": hisup, "sam3": sam3, "loft": loft}[name](checkpoint, device)
