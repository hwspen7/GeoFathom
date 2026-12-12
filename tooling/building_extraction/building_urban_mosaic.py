"""Operator-local fusion of aligned model raster evidence and GIS vector export."""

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
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from tooling.building_urban_audit import ground_sampling
from geospatial_vision.building_urban_mosaic import fuse_mosaic
from geospatial_vision.building_stream_vectors import export_stream_vectors
from geospatial_vision.building_urban_outline import orthogonal_outline
from geospatial_vision.building_study_cache import sealed


def run(probability, sam, pix, output, size=1024, stride=768):
    probability, sam, pix, output = map(
        lambda p: Path(p).resolve(), (probability, sam, pix, output)
    )
    if output.exists():
        raise ValueError("Choose a fresh output directory.")
    sources = {str(p): file_sha256(p) for p in (probability, sam, pix)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".urban-mosaic-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        with rasterio.open(probability) as src:
            profile = dict(
                driver="GTiff",
                height=src.height,
                width=src.width,
                count=1,
                crs=src.crs,
                transform=src.transform,
                compress="deflate",
                tiled=True,
                blockxsize=256,
                blockysize=256,
                BIGTIFF="IF_SAFER",
            )
            gsd = ground_sampling(src)
            width = src.width
        with (
            rasterio.open(
                stage / "instances.tif",
                "w",
                **profile,
                dtype="int32",
                nodata=-1,
            ) as dst,
            rasterio.open(
                stage / "mask.tif", "w", **profile, dtype="uint8", nodata=255
            ) as mask,
        ):

            def write(y, ids, valid):
                w = Window(0, y, width, len(ids))
                dst.write(
                    np.where(valid, ids, -1).astype(np.int32), 1, window=w
                )
                mask.write(
                    np.where(valid, ids > 0, 255).astype(np.uint8), 1, window=w
                )

            diag = fuse_mosaic(
                probability,
                sam,
                pix,
                gsd,
                write,
                temp,
                size=size,
                stride=stride,
            )
        vectors = export_stream_vectors(
            stage / "instances.tif",
            stage,
            diag["instances"],
            outline=orthogonal_outline,
        )
        if any(file_sha256(Path(p)) != h for p, h in sources.items()):
            raise ValueError("Model evidence changed during urban fusion.")
        report = sealed(
            {
                "mode": "urban_mosaic",
                "source_hashes": sources,
                "gsd_m": list(gsd),
                "mosaic": diag,
                "geometry": vectors,
                "qualification": "operator_local_unqualified",
                "artifacts": {p.name: file_sha256(p) for p in stage.iterdir()},
            }
        )
        (stage / "manifest.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(output)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("probability", "sam", "pix", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--stride", type=int, default=768)
    a = p.parse_args()
    run(a.probability, a.sam, a.pix, a.output, a.size, a.stride)
