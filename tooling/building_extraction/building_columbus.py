"""Download the pinned NAIP source and unresampled nested Columbus crops."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256

CATALOG = "https://planetarycomputer.microsoft.com/api/stac/v1"
ITEM = "oh_m_4008364_se_17_060_20250623"
SIZES = (1024, 2048, 4096, 8192)


def center_window(width, height, size):
    if size > min(width, height) or size < 1:
        raise ValueError("Crop exceeds source grid.")
    return Window((width - size) // 2, (height - size) // 2, size, size)


def run(output):
    import planetary_computer
    from pystac_client import Client

    output = Path(output)
    if output.exists():
        raise ValueError(
            "Preserve existing AOI results; choose a fresh output directory."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    items = list(
        Client.open(CATALOG).search(collections=["naip"], ids=[ITEM]).items()
    )
    if len(items) != 1 or items[0].id != ITEM:
        raise ValueError("Pinned NAIP acquisition unavailable.")
    item = items[0]
    href = planetary_computer.sign(item.assets["image"].href)
    with TemporaryDirectory(prefix=".columbus-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        with rasterio.open(href) as src:
            if (
                src.count < 3
                or any(t != "uint8" for t in src.dtypes[:3])
                or src.crs is None
                or src.transform.is_identity
            ):
                raise ValueError("Unexpected NAIP source RGB grid.")
            report = {
                "catalog": CATALOG,
                "collection": "naip",
                "item": ITEM,
                "datetime": item.datetime.isoformat(),
                "source_shape": list(src.shape),
                "source_crs": str(src.crs),
                "resolution": list(src.res),
                "selection": "Concentric native-grid center crops; no resampling.",
                "crops": [],
            }
            for size in SIZES:
                window = center_window(src.width, src.height, size)
                profile = dict(
                    driver="GTiff",
                    width=size,
                    height=size,
                    count=3,
                    dtype="uint8",
                    crs=src.crs,
                    transform=src.window_transform(window),
                    tiled=True,
                    blockxsize=256,
                    blockysize=256,
                    compress="deflate",
                )
                path = stage / f"columbus-{size}.tif"
                valid_count = 0
                with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                    with rasterio.open(path, "w", **profile) as dst:
                        for _, local in dst.block_windows(1):
                            remote = Window(
                                window.col_off + local.col_off,
                                window.row_off + local.row_off,
                                local.width,
                                local.height,
                            )
                            data = src.read(
                                [1, 2, 3], window=remote, masked=True
                            )
                            valid = ~np.ma.getmaskarray(data).any(0)
                            dst.write(data.filled(0), window=local)
                            dst.write_mask(
                                valid.astype(np.uint8) * 255, window=local
                            )
                            valid_count += int(valid.sum())
                report["crops"].append(
                    {
                        "file": path.name,
                        "shape": [size, size],
                        "sha256": file_sha256(path),
                        "window": [
                            int(window.col_off),
                            int(window.row_off),
                            size,
                            size,
                        ],
                        "valid_pixels": valid_count,
                        "valid_fraction": valid_count / (size * size),
                    }
                )
        (stage / "source.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(output)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, default=Path("data/real-aoi/columbus")
    )
    a = p.parse_args()
    run(a.output)
