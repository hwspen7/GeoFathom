"""Operator-local large-scene UniBuild coverage or Pix2Poly global instance raster."""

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
from geospatial_vision.building_stream_instances import stream_instances
from geospatial_vision.building_stream_vectors import export_stream_vectors
from geospatial_vision.building_stream import stream_plan, stream_semantic
from tooling.building_external_predict import safe_load, unibuild_loader, pix2poly_loader


def run(
    source,
    upstream,
    checkpoint,
    output,
    device,
    authorized,
    mode="fast",
    vectors=False,
):
    import torch

    if vectors and mode != "precision":
        raise ValueError("Global vectors require Precision instance inference.")
    source, root, checkpoint, output = map(
        lambda p: Path(p).resolve(), (source, upstream, checkpoint, output)
    )
    if output.exists():
        raise ValueError("Choose a new streaming output directory.")
    with rasterio.open(source) as src:
        if (
            not src.crs
            or src.transform.is_identity
            or src.count < 3
            or any(t != "uint8" for t in src.dtypes[:3])
        ):
            raise ValueError("Require georeferenced uint8 RGB imagery.")
        plan = (
            stream_plan(src.shape, 224, 168)
            if mode == "precision"
            else stream_plan(src.shape)
        )
    name = "pix2poly" if mode == "precision" else "unibuild"
    identity = upstream_identity(name, root, checkpoint, authorized=authorized)
    digest = file_sha256(source)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable.")
    safe_load(torch)
    sys.dont_write_bytecode = True
    torch.manual_seed(731)
    np.random.seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    cwd = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        predict = (
            pix2poly_loader(checkpoint, device, "inria", True)
            if mode == "precision"
            else unibuild_loader(checkpoint, device)
        )
        with TemporaryDirectory(
            prefix=".stream-building-", dir=output.parent
        ) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            with rasterio.open(source) as src:
                profile = {
                    "driver": "GTiff",
                    "height": src.height,
                    "width": src.width,
                    "count": 1,
                    "crs": src.crs,
                    "transform": src.transform,
                    "tiled": True,
                    "blockxsize": 256,
                    "blockysize": 256,
                    "compress": "deflate",
                    "BIGTIFF": "IF_SAFER",
                }

                def read(y, x, h, w):
                    data = src.read(
                        [1, 2, 3], window=Window(x, y, w, h), masked=True
                    )
                    valid = ~np.ma.getmaskarray(data).any(0)
                    return (
                        np.moveaxis(
                            np.where(valid[None], data.data, 0), 0, -1
                        ).astype(np.uint8),
                        valid,
                    )

                if mode == "precision":
                    with (
                        rasterio.open(
                            stage / "instances.tif",
                            "w",
                            **profile,
                            dtype="int32",
                            nodata=-1,
                        ) as instances,
                        rasterio.open(
                            stage / "mask.tif",
                            "w",
                            **profile,
                            dtype="uint8",
                            nodata=255,
                        ) as mask,
                    ):

                        def predict_ids(rgb):
                            return native_instances(
                                predict(rgb), rgb.shape[:2]
                            )[0]

                        def write(y, ids, valid):
                            window = Window(0, y, src.width, len(ids))
                            instances.write(
                                np.where(valid, ids, -1).astype(np.int32),
                                1,
                                window=window,
                            )
                            mask.write(
                                np.where(valid, ids > 0, 255).astype(np.uint8),
                                1,
                                window=window,
                            )

                        diag = stream_instances(
                            src.shape, predict_ids, read, write, Path(temp)
                        )
                else:
                    with (
                        rasterio.open(
                            stage / "probability.tif",
                            "w",
                            **profile,
                            dtype="float32",
                            nodata=-1,
                        ) as prob,
                        rasterio.open(
                            stage / "mask.tif",
                            "w",
                            **profile,
                            dtype="uint8",
                            nodata=255,
                        ) as mask,
                    ):

                        def write(y, p, valid):
                            window = Window(0, y, src.width, p.shape[0])
                            prob.write(p, 1, window=window)
                            mask.write(
                                np.where(valid, p >= 0.5, 255).astype(np.uint8),
                                1,
                                window=window,
                            )

                        diag = stream_semantic(src.shape, predict, read, write)
            if device == "cuda":
                torch.cuda.synchronize()
            inference_seconds = time.monotonic() - start
            vector_start = time.monotonic()
            geometry = (
                export_stream_vectors(
                    stage / "instances.tif", stage, diag["instances"]
                )
                if vectors
                else None
            )
            vector_seconds = (
                time.monotonic() - vector_start if vectors else None
            )
            if (
                upstream_identity(name, root, checkpoint, authorized=authorized)
                != identity
                or file_sha256(source) != digest
            ):
                raise ValueError(
                    "Streaming source or model changed during inference."
                )
            report = {
                "mode": "streaming_instances"
                if mode == "precision"
                else "streaming_semantic",
                "model": identity,
                "source_sha256": digest,
                "shape": [plan["height"], plan["width"]],
                "device": device,
                "mosaic": diag,
                "geometry": geometry,
                "threshold": None if mode == "precision" else 0.5,
                "seconds": time.monotonic() - start,
                "runtime": {
                    "load_inference_stitch_raster_seconds": inference_seconds,
                    "vector_export_seconds": vector_seconds,
                    "valid_pixels_per_second": diag["valid_pixels"]
                    / max(inference_seconds, 1e-9),
                    "scope": "Measured operator-local wall time; includes model load and raster writes.",
                },
                "memory": {
                    "scope": "in_process_pytorch_allocator"
                    if device == "cuda"
                    else "unavailable",
                    "peak_allocated_bytes": int(
                        torch.cuda.max_memory_allocated()
                    )
                    if device == "cuda"
                    else None,
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())
                    if device == "cuda"
                    else None,
                },
                "artifacts": {p.name: file_sha256(p) for p in stage.iterdir()},
                "qualification": "operator_local_unqualified_streaming_output",
                "limitation": (
                    "Bounded global vector export; no independent accuracy claim."
                    if vectors
                    else "No global vector export or independent accuracy claim."
                )
                if mode == "precision"
                else "No global instance partition, polygons or independent accuracy claim.",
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
    for name in ("source", "upstream", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("fast", "precision"), default="fast")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    p.add_argument(
        "--vectors",
        action="store_true",
        help="Optional bounded global footprint export in Precision mode.",
    )
    a = p.parse_args()
    run(
        a.source,
        a.upstream,
        a.checkpoint,
        a.output,
        a.device,
        a.authorized,
        a.mode,
        a.vectors,
    )
