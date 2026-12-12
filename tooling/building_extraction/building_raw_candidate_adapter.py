"""Pinned upstream candidate capture, separate from legacy inference adapters."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import sys
import numpy as np
from tooling.building_external_predict import (
    safe_load,
    source_rgb,
    windows,
    sam_upgrade_config,
    sam_polygon_output_config,
    sam_single_device_config,
    verified_sam_results,
)
from geospatial_vision.building_candidate_pool import encode_mask


def capture_sam_instances(pred, threshold):
    """Capture original masks and polygon alternatives before COCO ownership."""
    if not len(pred):
        return []
    scores = pred["scores"].detach().cpu().numpy()
    masks = pred["masks"].detach().cpu().numpy()
    polygons = pred["polygons"]
    mask_scores = pred["mask_scores"]
    if hasattr(mask_scores, "detach"):
        mask_scores = mask_scores.detach().cpu().numpy()
    if not len(scores) == len(masks) == len(polygons) == len(mask_scores):
        raise ValueError("SAM raw prediction fields differ.")
    out = []
    for i, (s, m, poly, ms) in enumerate(
        zip(scores, masks, polygons, mask_scores)
    ):
        if s < threshold:
            continue
        if m.ndim != 2:
            raise ValueError("Unexpected SAM mask grid.")
        m = m.astype(bool)
        score = float(s)
        ms = float(ms)
        if not np.isfinite([score, ms]).all():
            raise ValueError("Invalid SAM scores.")
        out.append(
            {
                "rings": []
                if poly is None
                else [np.asarray(poly).ravel().tolist()],
                "score": float(np.clip(score, 0, 1)),
                "mask_score": float(np.clip(ms, 0, 1)),
                "mask_runs": encode_mask(m),
                "mask_shape": list(m.shape),
                "metadata": {
                    "classification_score": score,
                    "mask_score": ms,
                    "raw_index": i,
                    "score_kind": "upstream_uncalibrated",
                },
            }
        )
    return out


def raw_pix_loader(checkpoint, device, variant="inria", encoder_cache=False):
    import torch
    from config import CFG
    from tokenizer import Tokenizer
    from models.model import Encoder, Decoder, EncoderDecoder
    from utils import test_generate, postprocess, permutations_to_polygons

    CFG.DEVICE = torch.device(device)
    from geospatial_vision.building_pix2poly import configure_variant, cached_encoder
    from contextlib import nullcontext

    configure_variant(CFG, variant)
    tokenizer = Tokenizer(
        num_classes=1,
        num_bins=CFG.NUM_BINS,
        width=CFG.INPUT_WIDTH,
        height=CFG.INPUT_HEIGHT,
        max_len=CFG.MAX_LEN,
    )
    CFG.PAD_IDX = tokenizer.PAD_code
    encoder = Encoder(model_name=CFG.MODEL_NAME, pretrained=False, out_dim=256)
    decoder = Decoder(
        cfg=CFG,
        vocab_size=tokenizer.vocab_size,
        encoder_len=CFG.NUM_PATCHES,
        dim=256,
        num_heads=8,
        num_layers=6,
    )
    model = (
        EncoderDecoder(cfg=CFG, encoder=encoder, decoder=decoder)
        .to(device)
        .eval()
    )
    data = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(data["state_dict"], strict=True)

    def predict(rgb):
        size = 224
        tiles = windows(rgb.shape[:2], size, 168)
        # Keep every raw polygon; ownership is decided downstream.
        result = []
        with torch.inference_mode():
            for y, x, h, w in tiles:
                patch = np.zeros((size, size, 3), np.uint8)
                patch[:h, :w] = rgb[y : y + h, x : x + w]
                tensor = (
                    torch.from_numpy(patch.transpose(2, 0, 1).copy())[None]
                    .to(device)
                    .float()
                    / 255.0
                )
                with (
                    cached_encoder(model, tensor)
                    if encoder_cache
                    else nullcontext()
                ):
                    pred, conf, perm = test_generate(
                        model,
                        tensor,
                        tokenizer,
                        max_len=CFG.generation_steps,
                        top_k=0,
                        top_p=1,
                    )
                coords, confidence = postprocess(pred, conf, tokenizer)
                coord = (
                    torch.as_tensor(coords[0], dtype=torch.float32)
                    if coords[0] is not None
                    else torch.empty((0, 2))
                )
                if len(coord) > CFG.N_VERTICES:
                    raise ValueError(
                        "Pix2Poly exceeded the configured vertex capacity."
                    )
                graph = torch.cat(
                    [
                        coord,
                        torch.full(
                            (CFG.N_VERTICES - len(coord), 2), float(CFG.PAD_IDX)
                        ),
                    ]
                ).to(perm.device)
                # Pass vertex indices through the exact upstream permutation decoder.
                index_graph = torch.arange(
                    CFG.N_VERTICES, device=perm.device, dtype=torch.float32
                )[:, None].repeat(1, 2)
                for indices in permutations_to_polygons(
                    perm, [index_graph], out="torch"
                )[0]:
                    index = indices[:, 0].detach().cpu().numpy().astype(int)
                    index = index[index < len(coord)]
                    if len(index) < 3:
                        continue
                    poly = graph[index.tolist()]
                    poly = poly.detach().cpu().numpy()

                    if len(poly) < 3:
                        continue
                    ring = poly[:, ::-1].astype(np.float64) + [x, y]
                    scores = (
                        [float(confidence[0][j]) for j in index]
                        if confidence[0] is not None
                        else []
                    )
                    result.append(
                        {
                            "rings": [ring.ravel().tolist()],
                            "score": float(np.mean(scores)) if scores else None,
                            "metadata": {
                                "vertex_confidence": scores,
                                "score_kind": "upstream_vertex_token_mean_uncalibrated",
                            },
                        }
                    )
        return result

    return predict


def raw_sam_predict(
    checkpoint, root, rows, stage, score_threshold, *, max_instances=None
):
    from PIL import Image
    import infer_auto

    inputs = stage / "sam-input"
    inputs.mkdir()
    for row in rows:
        Image.fromarray(source_rgb(row["paths"]["image"])).save(
            inputs / f"{row['index']:06d}.png"
        )
    work = stage / "sam-work"
    old = sys.argv[:]
    original = infer_auto.PLRunner
    processed = []
    counts = [0]
    raw = {}

    class SingleDeviceRunner(original):

        @classmethod
        def from_cfg(cls, cfg):
            if max_instances is not None:
                cfg = sam_upgrade_config(cfg, max_instances)
            runner = super().from_cfg(
                sam_polygon_output_config(sam_single_device_config(cfg))
            )
            metric = runner.model.predict_evaluator
            update = metric.update
            compute = metric.compute

            def checked_compute(*args, **kwargs):
                try:
                    return compute(*args, **kwargs)
                except Exception:
                    # Lightning teardown hashes metric states. Nonempty lists
                    # of COCO dictionaries can mask the original I/O error.
                    metric.reset()
                    raise

            metric.compute = checked_compute

            def tracked(batch, samples):
                for sample in samples:
                    pred = sample.pred_instances
                    key = str(sample.img_id)
                    if key in raw:
                        raise ValueError("Repeated SAM raw image.")
                    raw[key] = capture_sam_instances(pred, score_threshold)
                update(batch, samples)
                processed.extend(str(sample.img_id) for sample in samples)
                counts[0] = len(metric.results_poly)

            metric.update = tracked
            return runner

    infer_auto.PLRunner = SingleDeviceRunner
    try:
        sys.argv = [
            "infer_auto.py",
            "--config",
            str(root / "configs/auto_whumix.py"),
            "--ckpt_path",
            str(checkpoint),
            "--img_dir",
            str(inputs),
            "--img_suffix",
            ".png",
            "--work_dir",
            str(work),
            "--score_thr",
            str(score_threshold),
            "--gpu",
            "0",
        ]
        infer_auto.main()
    finally:
        sys.argv = old
        infer_auto.PLRunner = original
    path = work / "whumix_auto" / "results.json"
    known = {f"{r['index']:06d}" for r in rows}
    verified_sam_results(path, known, processed, counts[0])
    if set(raw) != known:
        raise ValueError("Raw SAM coverage differs.")
    return {r["index"]: raw[f"{r['index']:06d}"] for r in rows}
