"""Operator-local georeferenced Fast/Precision building inference.

No remote download, API execution, untrusted weights or silent fallback.
Use each model's established runtime; outputs import into GIS as GeoJSON/TIFF.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import rasterio
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha
from geospatial_vision.building_external import upstream_identity, native_instances
from geospatial_vision.building_mosaic import layout, InstanceTile, stitch, semantic_mosaic
from geospatial_vision.building_geo_export import export_footprints
from tooling.building_external_predict import safe_load, unibuild_loader, pix2poly_loader, sam_predict


def run(
    mode,
    source,
    upstream,
    checkpoint,
    output,
    device,
    authorized,
    verified_checkpoint=None,
):
    import torch
    from geospatial_vision.building_instances import separate_components

    source = Path(source).resolve()
    root = Path(upstream).resolve()
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new AOI output directory.")
    name = {"fast": "unibuild", "precision": "pix2poly", "sam": "sampolybuild"}[
        mode
    ]
    identity = upstream_identity(name, root, checkpoint, authorized=authorized)
    if mode == "sam" and (
        device != "cuda" or verified_checkpoint != identity["checkpoint_sha256"]
    ):
        raise ValueError(
            "SAM requires CUDA and the explicitly verified tensor-only checkpoint SHA-256."
        )
    source_sha = file_sha256(source)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable.")
    size, stride = (224, 168) if mode == "precision" else (512, 384)
    with rasterio.open(source) as src:
        if (
            not src.crs
            or src.transform.is_identity
            or src.count < 3
            or any(t != "uint8" for t in src.dtypes[:3])
        ):
            raise ValueError(
                "Require georeferenced uint8 RGB GeoTIFF with a real transform."
            )
        shape = src.shape
        tiles = layout(shape, size, stride)
    if mode == "sam" and len(tiles) > 128:
        raise ValueError(
            "SAM AOI is limited to 128 input windows per local execution."
        )
    safe_load(torch)
    sys.dont_write_bytecode = True
    torch.manual_seed(731)
    np.random.seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    # Only the in-process predictors have attributable PyTorch allocator peaks.
    # SAM executes in a separate runtime; parent statistics cannot qualify it.
    if device == "cuda" and mode != "sam":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    cwd = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        predict = (
            unibuild_loader(checkpoint, device)
            if mode == "fast"
            else pix2poly_loader(checkpoint, device, "inria", True)
            if mode == "precision"
            else None
        )
        with rasterio.open(source) as src:

            def read(y, x, h, w):
                data = src.read(
                    [1, 2, 3], window=Window(x, y, w, h), masked=True
                )
                valid = ~np.ma.getmaskarray(data).any(0)
                rgb = np.moveaxis(
                    np.where(valid[None], data.data, 0), 0, -1
                ).astype(np.uint8)
                return rgb, valid

            if mode == "fast":
                fields, diag = semantic_mosaic(
                    shape, predict, read, size=size, stride=stride
                )
                valid = fields["valid"]
                prob = fields["probability"]
                ids = separate_components(
                    valid & (prob >= 0.5),
                    np.maximum(prob, 0),
                    seed_distance=6,
                    graph=True,
                ).astype(np.int32)
                # Components below 9 native pixels are excluded, matching the
                # external native-instance minimum support.
                from skimage.measure import label

                counts = np.bincount(ids.ravel())
                keep = counts >= 9
                keep[0] = False
                ids = label(
                    np.where(keep[ids], ids, 0), background=0, connectivity=1
                ).astype(np.int32)
            else:
                from skimage.measure import label

                parts = []
                valid = np.zeros(shape, bool)
                invalid = 0
                clipped = 0
                sam_records = {}
                if mode == "sam":
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(
                        prefix=".sam-aoi-", dir=output.parent
                    ) as temp:
                        stage = Path(temp)
                        rows = []
                        for index, (y, x, h, w) in enumerate(tiles):
                            rgb, local = read(y, x, h, w)
                            if not local.any():
                                continue
                            path = stage / f"tile-{index:06d}.tif"
                            with rasterio.open(
                                path,
                                "w",
                                driver="GTiff",
                                height=h,
                                width=w,
                                count=3,
                                dtype="uint8",
                                crs=src.crs,
                                transform=src.window_transform(
                                    Window(x, y, w, h)
                                ),
                            ) as dst:
                                dst.write(np.moveaxis(rgb, -1, 0))
                            rows.append(
                                {"index": index, "paths": {"image": path}}
                            )
                        if rows:
                            sam_records = sam_predict(
                                checkpoint, root, rows, stage, 0.3
                            )
                for index, (y, x, h, w) in enumerate(tiles):
                    rgb, local = read(y, x, h, w)
                    valid[y : y + h, x : x + w] |= local
                    records = (
                        (
                            sam_records.get(index, [])
                            if mode == "sam"
                            else predict(rgb)
                        )
                        if local.any()
                        else []
                    )
                    ids, d = native_instances(records, (h, w))
                    ids = label(
                        np.where(local, ids, 0), background=0, connectivity=1
                    ).astype(np.int32)
                    parts.append(InstanceTile(y, x, ids))
                    invalid += d["invalid_rings"]
                    clipped += d["clipped_rings"]
                    print(f"AOI tile {index+1}/{len(tiles)}", flush=True)
                ids, diag = stitch(parts, shape, size, stride)
                prob = None
                diag.update(
                    invalid_candidate_rings=invalid,
                    clipped_candidate_rings=clipped,
                )
        if device == "cuda" and mode != "sam":
            torch.cuda.synchronize()
            memory = {
                "scope": "in_process_pytorch_allocator_not_total_device",
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
        else:
            memory = {
                "scope": "unavailable_for_cpu_or_external_sam_process",
                "peak_allocated_bytes": None,
                "peak_reserved_bytes": None,
            }
        inference_seconds = time.monotonic() - start
        if (
            upstream_identity(name, root, checkpoint, authorized=authorized)
            != identity
            or file_sha256(source) != source_sha
        ):
            raise ValueError("AOI source or model changed during processing.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".aoi-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            geometry = export_footprints(
                stage, ids, valid, source, probability=prob
            )
            artifacts = {p.name: file_sha256(p) for p in stage.iterdir()}
            report = {
                "mode": mode,
                "model": identity,
                "source_sha256": source_sha,
                "shape": list(shape),
                "device": device,
                "tile_size": size,
                "stride": stride,
                "geometry": geometry,
                "mosaic": diag,
                "verified_checkpoint_sha256": verified_checkpoint
                if mode == "sam"
                else None,
                "valid_pixels": int(valid.sum()),
                "unknown_pixels": int((~valid).sum()),
                "nodata_policy": "zero-fill context only; unknown output masked",
                "seconds": time.monotonic() - start,
                "artifacts": artifacts,
                "runtime": {
                    "inference_and_stitch_seconds": inference_seconds,
                    "valid_pixels_per_second": int(valid.sum())
                    / max(inference_seconds, 1e-9),
                    "memory": memory,
                },
                "qualification": "operator_local_candidate_not_independent_accuracy",
            }
            report["sha256"] = canonical_sha(report)
            (stage / "manifest.json").write_text(
                json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
            )
            stage.replace(output)
    finally:
        os.chdir(cwd)
        sys.path.remove(str(root))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=("fast", "precision", "sam"), required=True
    )
    for name in ("source", "upstream", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    p.add_argument(
        "--verified-checkpoint-sha256",
        help="Required for SAM: SHA-256 of reviewed tensor-only conversion.",
    )
    a = p.parse_args()
    run(
        a.mode,
        a.source,
        a.upstream,
        a.checkpoint,
        a.output,
        a.device,
        a.authorized,
        a.verified_checkpoint_sha256,
    )
