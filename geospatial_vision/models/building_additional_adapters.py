"""Additional upstream-specific inference paths; no bundled checkpoints."""

import numpy as np
from .building_candidate_pool import candidate
from .building_experts import from_polygon


def rsprompter(checkpoint, device, auxiliary):
    from mmengine.config import Config
    from mmdet.apis import init_detector, inference_detector
    from pathlib import Path

    cfg = Config.fromfile("configs/rsprompter/rsprompter_anchor-whu.py")
    sam = str(auxiliary["sam"])
    # The published config expects a local Hugging Face SAM base model.
    # Repoint all three SAM consumers to the same reviewed local artifact.
    for node in (
        cfg.model.backbone,
        cfg.model.shared_image_embedding,
        cfg.model.roi_head.mask_head.mask_decoder,
    ):
        node.hf_pretrain_name = str(Path(sam).parent)
        node.init_cfg = dict(type="Pretrained", checkpoint=sam)
    cfg.model.neck.feature_aggregator.in_channels = str(Path(sam).parent)
    model = init_detector(cfg, str(checkpoint), device=device)

    def predict(rgb):
        result = inference_detector(
            model, rgb[:, :, ::-1].copy()
        ).pred_instances.cpu()
        masks = result.masks.numpy()
        scores = result.scores.numpy()
        labels = result.labels.numpy()
        if masks.shape != (len(scores), *rgb.shape[:2]) or len(labels) != len(
            scores
        ):
            raise ValueError("RSPrompter native mask layout differs")
        out = []
        for m, score, label in zip(masks, scores, labels):
            if label != 0 or score < 0.1:
                continue
            c = candidate(
                m,
                family="rsprompter",
                source="whu-anchor",
                representation="mask",
                score=float(score),
            )
            if c is not None:
                out.append(c)
        return out

    return predict


def polyrcnn(checkpoint, device, auxiliary):
    import torch
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from polyrcnn import add_polyrcnn_config

    cfg = get_cfg()
    add_polyrcnn_config(cfg)
    cfg.merge_from_file("configs/polyrcnn.res50.100pro.aicrowd.yaml")
    cfg.MODEL.DEVICE = device
    cfg.MODEL.WEIGHTS = ""
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.1
    model = build_model(cfg)
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in raw["model"].items()},
        strict=True,
    )
    model.to(device).eval()

    def predict(rgb):
        h, w = rgb.shape[:2]
        x = torch.from_numpy(
            np.ascontiguousarray(rgb.transpose(2, 0, 1))
        ).float()
        with torch.inference_mode():
            r = model([{"image": x, "height": h, "width": w}])[0][
                "instances"
            ].to("cpu")
        scores = r.scores.numpy()
        from .building_experts import checked_proposals

        predict.proposals = checked_proposals(
            [
                {"xyxy": list(map(float, box)), "score": float(score)}
                for box, score in zip(r.pred_boxes.tensor.numpy(), scores)
            ],
            (h, w),
        )
        corners = r.corner_scores.numpy()
        polygons = r.pred_polygons.numpy().reshape(
            len(scores), corners.shape[1], 2
        )
        out = []
        for p, c, score in zip(polygons, corners, scores):
            if score < 0.1:
                continue
            # Preserve threshold alternatives; never turn corner queries into
            # detector boxes or use annotated proposals.
            for threshold in (0.2, 0.4):
                obj = from_polygon(
                    p[c > threshold],
                    (h, w),
                    "polyrcnn",
                    "res50-corners-" + str(threshold),
                    float(score),
                )
                if obj is not None:
                    out.append(obj)
        return out

    return predict


def polyworld(checkpoint, device, auxiliary):
    import torch
    from skimage.transform import resize
    from models.backbone import R2U_Net, NonMaxSuppression, DetectionBranch
    from models.matching import OptimalMatching

    if device != "cuda":
        raise ValueError(
            "Official PolyWorld uses CUDA-specific graph operators"
        )
    backbone, head, matching = R2U_Net(), DetectionBranch(), OptimalMatching()
    for module, path in (
        (backbone, checkpoint),
        (head, auxiliary["seg-head"]),
        (matching, auxiliary["matching"]),
    ):
        module.load_state_dict(
            torch.load(str(path), map_location="cpu", weights_only=True),
            strict=True,
        )
        module.to(device).train()
    suppression = NonMaxSuppression().to(device)
    # Official code uses batch statistics at inference. Restore running
    # statistics after each tile to eliminate cache-order dependence.
    modules = (backbone, head, matching)
    buffers = [(b, b.detach().clone()) for m in modules for b in m.buffers()]

    def predict(rgb):
        x = (
            resize(
                rgb, (320, 320, 3), anti_aliasing=True, preserve_range=True
            ).astype(np.float32)
            / 255.0
        )
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[
            None
        ].to(device)
        try:
            with torch.no_grad():
                f = backbone(x)
                _, graph = suppression(head(f))
                polygons = matching.predict(x, f, graph)[0]
        finally:
            with torch.no_grad():
                for b, initial in buffers:
                    b.copy_(initial)
        out = []
        for polygon in polygons:
            # Upstream COCO conversion emits coordinates on the 300px
            # CrowdAI source grid (verify against official demo before admission).
            c = from_polygon(
                polygon, rgb.shape[:2], "polyworld", "crowdai-graph", None
            )
            if c is not None:
                out.append(c)
        return out

    return predict


def hot_dino_large(checkpoint, device, auxiliary):
    """Use the actual upstream Lightning decoder and separately supplied ViT-L."""
    import torch
    import torch.nn.functional as F
    from dinov3_hot.model import DinoV3HotLit
    from .building_experts import probability_candidates

    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state = raw["state_dict"]
    lit = DinoV3HotLit.load_from_checkpoint(
        str(checkpoint),
        map_location="cpu",
        ckpt_path=str(auxiliary["backbone"]),
        strict=False,
    )
    # Verify every provided tensor actually loaded, and no trainable decoder
    # parameter is missing. The checkpoint intentionally excludes the encoder.
    loaded = lit.state_dict()
    for key, value in state.items():
        if (
            key not in loaded
            or loaded[key].shape != value.shape
            or not torch.equal(loaded[key].cpu(), value.cpu())
        ):
            raise ValueError("HOT decoder tensor not loaded: " + key)
    for key, value in lit.named_parameters():
        if value.requires_grad and key not in state:
            raise ValueError(
                "HOT checkpoint omitted trainable parameter: " + key
            )
    model = lit.net
    if not any(
        len(getattr(module, "blocks", ())) == 24
        and getattr(module, "embed_dim", 0) == 1024
        for module in model.modules()
    ):
        raise ValueError("HOT requires the actual DINOv3 ViT-L/16 encoder")
    model.to(device).eval()
    mean = np.array([0.4297, 0.4002, 0.3433], np.float32)
    std = np.array([0.2056, 0.1674, 0.1599], np.float32)

    def predict(rgb):
        z = (
            ((rgb.astype(np.float32) / 255.0 - mean) / std)
            .transpose(2, 0, 1)
            .copy()
        )
        with torch.inference_mode():
            logits = model(torch.from_numpy(z[None]).to(device))[0]
            if logits.ndim != 4 or logits.shape[1] != 3:
                raise ValueError("HOT three-field output contract differs")
            logits = F.interpolate(
                logits, size=rgb.shape[:2], mode="bilinear", align_corners=False
            )
            prob = logits[0, 0].sigmoid().cpu().numpy()
        return probability_candidates(
            prob, rgb.shape[:2], family="hot-dino-large"
        )

    return predict


def satlas_building(checkpoint, device, auxiliary):
    import torch
    from safetensors.torch import load_file
    from .building_satlas import create_model
    from .building_experts import probability_candidates

    model = create_model(auxiliary["backbone"])
    model.head.load_state_dict(load_file(str(checkpoint)), strict=True)
    model.to(device).eval()

    def predict(rgb):
        x = (
            torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
            .to(device)
            .float()
            / 255.0
        )
        with torch.inference_mode():
            p = model(x)[0, 0].sigmoid().cpu().numpy()
        return probability_candidates(
            p, rgb.shape[:2], family="satlas-building"
        )

    return predict


def roipoly(checkpoint, device, auxiliary):
    """Refine independently predicted PolyR-CNN boxes; no GT boxes or masks.

    The upstream inference API calls its proposal container gt_boxes, but the
    values supplied here come exclusively from sealed detector predictions.
    This is a correlated PolyR-CNN -> RoIPoly chain, not an independent
    discovery model or reproduction of the paper's Sparse R-CNN proposals.
    """
    import torch
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.structures import Instances, Boxes
    from roipoly import add_roipoly_config
    from .building_experts import checked_proposals

    cfg = get_cfg()
    add_roipoly_config(cfg)
    cfg.merge_from_file("configs/roipoly.res50.34pro.aicrowd.yaml")
    cfg.MODEL.DEVICE = device
    cfg.MODEL.WEIGHTS = ""
    model = build_model(cfg)
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in raw["model"].items()},
        strict=True,
    )
    model.to(device).eval()
    capacity = int(model.num_proposals)
    if capacity < 1:
        raise ValueError("RoIPoly proposal budget differs")

    def predict(rgb, proposals):
        h, w = rgb.shape[:2]
        proposals = checked_proposals(proposals, (h, w))
        image = rgb if cfg.INPUT.FORMAT == "RGB" else rgb[:, :, ::-1]
        tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )
        result = []
        for start in range(0, len(proposals), capacity):
            batch = proposals[start : start + capacity]
            instances = Instances((h, w))
            instances.gt_boxes = Boxes(
                torch.tensor([r["xyxy"] for r in batch], dtype=torch.float32)
            )
            with torch.inference_mode():
                output = model(
                    [
                        {
                            "image": tensor,
                            "instances": instances,
                            "height": h,
                            "width": w,
                        }
                    ]
                )
                logits = (
                    output["pred_logits"][0, : len(batch)]
                    .sigmoid()
                    .cpu()
                    .numpy()
                )
                coords = output["pred_coords"][0, : len(batch)].cpu().numpy()
            if coords.shape != (len(batch), logits.shape[1], 2):
                raise ValueError("RoIPoly corner output differs")
            for p, probs, proposal in zip(coords, logits, batch):
                for threshold in (0.3, 0.4, 0.5):
                    keep = probs > threshold
                    if keep.sum() < 3:
                        continue
                    c = from_polygon(
                        p[keep],
                        (h, w),
                        "roipoly",
                        "polyrcnn-proposals-" + str(threshold),
                        float(proposal["score"] * probs[keep].mean()),
                    )
                    if c is not None:
                        c["metadata"]["proposal_family"] = "polyrcnn"
                        result.append(c)
        return result

    return predict
