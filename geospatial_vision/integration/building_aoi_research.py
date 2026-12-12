"""Label-free spatial disagreement diagnostics and conservative alternative fusion."""

import json
from pathlib import Path
import numpy as np
import rasterio
from imagery.store import file_sha256
from imagery.raster import RasterError
from .building_dataset import canonical_sha
from .building_external import match_instances, additive_instances
from .building_mosaic import MAX_PIXELS, layout
from .building_disagreement import instance_disagreement


def load_aoi(root, source, expected):
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (
        m.get("mode") != expected
        or m.get("sha256")
        != canonical_sha({k: v for k, v in m.items() if k != "sha256"})
        or m.get("source_sha256") != file_sha256(Path(source))
    ):
        raise RasterError(
            "AOI receipt does not match mode or exact source image."
        )
    for name in (
        "instances.tif",
        "mask.tif",
        "footprints.geojson",
        *(("probability.tif",) if expected == "fast" else ()),
    ):
        if m.get("artifacts", {}).get(name) != file_sha256(root / name):
            raise RasterError("AOI artifact integrity mismatch: " + name)
    with (
        rasterio.open(source) as src,
        rasterio.open(root / "instances.tif") as ds,
    ):
        if (
            src.shape != ds.shape
            or src.transform != ds.transform
            or src.crs != ds.crs
            or ds.width * ds.height > MAX_PIXELS
            or list(src.shape) != m["shape"]
            or ds.count != 1
            or ds.dtypes[0] != "int32"
            or ds.nodata != -1
        ):
            raise RasterError("AOI source grid mismatch.")
        raw = ds.read(1)
        valid = raw != -1
        if np.any(raw[valid] < 0) or int(raw.max()) > 100000:
            raise RasterError("Invalid AOI instance identifiers.")
        ids = np.where(valid, raw, 0).astype(np.int32)
        with rasterio.open(root / "mask.tif") as mask:
            if (mask.shape, mask.crs, mask.transform) != (
                src.shape,
                src.crs,
                src.transform,
            ) or not np.array_equal(
                mask.read(1), np.where(valid, ids > 0, 255)
            ):
                raise RasterError("AOI mask and instance artifacts differ.")
        probability = None
        if expected == "fast":
            with rasterio.open(root / "probability.tif") as prob:
                if (prob.shape, prob.crs, prob.transform) != (
                    src.shape,
                    src.crs,
                    src.transform,
                ):
                    raise RasterError("AOI probability grid mismatch.")
                probability = prob.read(1)
            if (
                not np.isfinite(probability).all()
                or np.any((probability[valid] < 0) | (probability[valid] > 1))
                or np.any(probability[~valid] != -1)
            ):
                raise RasterError("Invalid AOI probability support.")
    return m, ids, valid, probability


def diagnostics(precision, fast, sam, valid, probability):
    arrays = [precision, fast] + ([sam] if sam is not None else [])
    if any(a.shape != valid.shape or np.any((a > 0) & ~valid) for a in arrays):
        raise RasterError("AOI model supports disagree.")
    if probability.shape != valid.shape or not np.isfinite(probability).all():
        raise RasterError("Invalid semantic evidence.")
    votes = np.zeros(valid.shape, np.uint8)
    code = np.zeros(valid.shape, np.uint8)
    for i, a in enumerate(arrays):
        votes += (a > 0).astype(np.uint8)
        code |= (a > 0).astype(np.uint8) << i
    disagreement = valid & (votes > 0) & (votes < len(arrays))
    foreground = valid & (votes > 0)
    report = {
        "models": len(arrays),
        "valid_pixels": int(valid.sum()),
        "union_pixels": int(foreground.sum()),
        "all_model_foreground_pixels": int(
            (valid & (votes == len(arrays))).sum()
        ),
        "disagreement_pixels": int(disagreement.sum()),
        "disagreement_fraction_of_union": float(
            disagreement.sum() / max(1, foreground.sum())
        ),
        "bit_counts": {
            str(i): int((valid & (code == i)).sum())
            for i in range(2 ** len(arrays))
        },
        "interpretation": "Model agreement is not calibrated confidence or an error probability.",
    }
    pairs = {}
    counts = np.bincount(precision.ravel())
    support = np.bincount(
        precision.ravel(),
        weights=np.where(valid, probability, 0).ravel(),
        minlength=len(counts),
    )
    for name, array in (("fast", fast), ("sam", sam)):
        if array is None:
            continue
        matches = match_instances(precision, array)
        pairs[name] = {
            "matches": len(matches),
            "precision_instances": int((counts[1:] > 0).sum()),
            "other_instances": int(len(np.unique(array[array > 0]))),
            "mean_matched_iou": float(np.mean([m["iou"] for m in matches]))
            if matches
            else None,
            "partition_disagreement": instance_disagreement(
                precision, array, valid
            ),
        }
    report["pairs"] = pairs
    report["mean_semantic_support_per_precision_instance"] = (
        float(
            np.mean((support[1:] / np.maximum(counts[1:], 1))[counts[1:] > 0])
        )
        if counts[1:].any()
        else None
    )
    code[~valid] = 255
    return code, report


def recommend(shape, objective, *, sam_available=False):
    """Explicit task/workload policy, not a learned or validated accuracy router."""
    if (
        len(shape) != 2
        or min(shape) < 1
        or objective not in ("coverage", "footprints", "comparison")
    ):
        raise RasterError("Invalid AOI routing request.")
    pixels = int(shape[0]) * int(shape[1])
    if pixels > MAX_PIXELS:
        raise RasterError("Invalid AOI routing request or pixel budget.")
    mode = {
        "coverage": "fast",
        "footprints": "precision",
        "comparison": "research",
    }[objective]
    required = (
        ["fast", "precision"] + (["sam"] if sam_available else [])
        if mode == "research"
        else [mode]
    )
    workloads = {}
    for name in required:
        size, stride = (224, 168) if name == "precision" else (512, 384)
        try:
            tiles = layout(shape, size, stride)
            supported = name != "sam" or len(tiles) <= 128
            workloads[name] = {
                "runnable": supported,
                "tile_size": size,
                "stride": stride,
                "windows": len(tiles),
                "retained_tile_pixels": sum(h * w for _, _, h, w in tiles),
                "reason": None
                if supported
                else "SAM exceeds 128-window execution limit.",
            }
        except RasterError as exc:
            workloads[name] = {
                "runnable": False,
                "tile_size": size,
                "stride": stride,
                "windows": None,
                "retained_tile_pixels": None,
                "reason": str(exc),
            }
    return {
        "mode": mode,
        "pixels": pixels,
        "required_runs": required,
        "workloads": workloads,
        "runnable": all(w["runnable"] for w in workloads.values()),
        "reason": {
            "fast": "Coverage favors semantic inference.",
            "precision": "Footprints favor native instance prediction.",
            "research": "Comparison requires independently computed model artifacts.",
        }[mode],
        "estimated_accuracy": None,
        "policy": "objective_based_not_accuracy_calibrated",
    }
