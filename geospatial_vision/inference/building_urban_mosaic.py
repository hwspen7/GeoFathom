"""Bounded fusion on overlapping windows using existing global streaming graph.

The fusion operates on source-aligned model rasters, not truth labels. Read
whole source objects in a halo when they fit the bounded window; never infer
missing off-scene pixels. Existing stream stitching remains the default.
"""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from skimage.measure import label
from .building_stream_instances import stream_instances
from .building_urban_fusion import selective_geometry, recover_coverage
from .building_external import vector_consensus
from .building_instances import separate_components


def fuse_mosaic(
    probability, sam, pix, gsd, write, scratch, *, size=1024, stride=768
):
    """Read co-registered disk predictions and emit contiguous global IDs.

    Probability nodata -1; instance rasters nodata -1; 0 is observed
    background. Source valid support must agree between all three rasters.
    Each overlapping window is fused, then matched by shared observations;
    conflicting same-tile IDs and ambiguous merges remain separate.
    """
    if not 128 <= size <= 1024 or not size // 2 <= stride < size:
        raise ValueError("Invalid urban mosaic windows.")
    with (
        rasterio.open(probability) as p,
        rasterio.open(sam) as a,
        rasterio.open(pix) as b,
    ):
        key = (p.shape, p.crs, p.transform)
        if (
            not p.crs
            or p.count != 1
            or p.dtypes[0] != "float32"
            or p.nodata != -1
            or any(
                (d.shape, d.crs, d.transform) != key
                or d.count != 1
                or d.dtypes[0] != "int32"
                or d.nodata != -1
                for d in (a, b)
            )
        ):
            raise ValueError(
                "Mosaic requires aligned georeferenced prediction rasters."
            )

        # stream_instances expects an RGB-like payload, but it is a generic
        # callback; keep native IDs in separate arrays, no float32 packing.
        def read(y, x, h, w):
            window = Window(x, y, w, h)
            prob = p.read(1, window=window)
            sa = a.read(1, window=window)
            px = b.read(1, window=window)
            valid = prob != -1
            if (
                not np.array_equal(sa >= 0, valid)
                or not np.array_equal(px >= 0, valid)
                or not np.isfinite(prob).all()
                or np.any((prob[valid] < 0) | (prob[valid] > 1))
                or np.any(sa < -1)
                or np.any(px < -1)
            ):
                raise ValueError("Mosaic prediction supports differ.")
            sa = label(np.maximum(sa, 0), background=0, connectivity=1).astype(
                np.int32
            )
            px = label(np.maximum(px, 0), background=0, connectivity=1).astype(
                np.int32
            )
            return (prob, sa, px, valid), valid

        def predict(payload):
            prob, sa, px, valid = payload
            fields = {"probability": prob, "valid": valid}
            fast = separate_components(
                valid & (prob >= 0.5),
                np.maximum(prob, 0),
                seed_distance=6,
                graph=True,
            ).astype(np.int32)
            base = vector_consensus(sa, px, fields)[0]
            ids, _ = selective_geometry(
                base, px, fast, fields, gsd, mode="split"
            )
            ids, _ = recover_coverage(ids, fast, fields, gsd)
            return label(ids, background=0, connectivity=1).astype(np.int32)

        return stream_instances(
            p.shape,
            predict,
            read,
            write,
            Path(scratch),
            size=size,
            stride=stride,
        )
