"""Explicit coarsest-source horizontal alignment for calibrated mission inputs.

No upsampling, synthetic values, changed vertical datum or mutation of
original assets. The derived stack retains exact calibrated sample values and
nearest-neighbor QA codes, while each source's receipt records the source and
template bytes. This is not independent accuracy or anti-aliasing.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom, reproject, Resampling

from imagery.store import image_file, describe, imagery_dir, store_upload, file_sha256
from imagery.harmonize import _grid, MAX_BYTES
from storage.snapshots import copy_verified


def grid_identity(ds):
    return (ds.crs, ds.transform, ds.width, ds.height)


def cell_size(ds):
    # Grid preflight independently checks local projection scale error.
    from terrain.projection import grid_scale_error_percent

    _grid(ds, True)
    grid_scale_error_percent(ds)
    return (abs(ds.transform.a), abs(ds.transform.e))


def align_assets(area, roles, updated, minimum):
    ids = {role: updated[role + "_id"] for role in roles}
    if not all(ids.values()):
        return {}, []
    metadata = {}
    for role, uid in ids.items():
        with rasterio.open(image_file(uid)) as ds:
            metadata[role] = {"grid": grid_identity(ds), "size": cell_size(ds)}
    # Choose an existing grid that is no finer along either axis than any
    # source. Anisotropic incomparable grids require explicit manual design.
    target = next(
        (
            r
            for r in sorted(roles)
            if all(
                all(
                    a + 1e-9 >= b
                    for a, b in zip(
                        metadata[r]["size"], metadata[other]["size"]
                    )
                )
                for other in roles
            )
        ),
        None,
    )
    if target is None:
        raise ValueError(
            "No existing coarsest common grid; explicit derived template required."
        )
    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    updates = {}
    receipts = []
    with TemporaryDirectory(prefix=".mission-grid-", dir=root) as folder:
        base = Path(folder)
        snapshots = {}
        hashes = {}
        for role, uid in ids.items():
            source = image_file(uid)
            if not 0 < source.stat().st_size <= MAX_BYTES:
                raise ValueError(
                    "Mission alignment source exceeds byte budget."
                )
            hashes[role] = describe(uid)["sha256"]
            path = base / (role + ".tif")
            if copy_verified(source, path) != hashes[role]:
                raise ValueError("Mission alignment source changed.")
            snapshots[role] = path
        with rasterio.open(snapshots[target]) as template:
            shape = (template.height, template.width)
            if grid_identity(template) != metadata[target]["grid"]:
                raise ValueError("Template identity changed.")
            inside = geometry_mask(
                [transform_geom("EPSG:4326", template.crs, area)],
                out_shape=shape,
                transform=template.transform,
                invert=True,
            )
            if not inside.any():
                raise ValueError(
                    "Study area has no cell centers in coarsest grid."
                )
            for role in roles:
                if metadata[role]["grid"] == metadata[target]["grid"]:
                    continue
                with rasterio.open(snapshots[role]) as src:
                    if grid_identity(src) != metadata[role]["grid"]:
                        raise ValueError("Source identity changed.")
                    if (
                        src.count > 24
                        or any(s != 1 for s in src.scales)
                        or any(o != 0 for o in src.offsets)
                    ):
                        raise ValueError(
                            "Mission alignment requires calibrated physical source bands."
                        )
                    if src.count * shape[0] * shape[1] * 8 > 48 * 1024**2:
                        raise ValueError(
                            "Derived grid exceeds mission memory budget."
                        )
                    arrays = np.full(
                        (src.count, *shape), np.nan, dtype=np.float64
                    )
                    for b in range(src.count):
                        raw = (
                            src.read(b + 1, masked=True)
                            .astype(np.float64)
                            .filled(np.nan)
                        )
                        reproject(
                            raw,
                            arrays[b],
                            src_transform=src.transform,
                            src_crs=src.crs,
                            src_nodata=np.nan,
                            dst_transform=template.transform,
                            dst_crs=template.crs,
                            dst_nodata=np.nan,
                            resampling=Resampling.nearest,
                        )
                    valid = np.isfinite(arrays).all(axis=0) & inside
                    if role != "dem":
                        config = updated.get("optical_config") or {}
                        qa = config.get("qa_band")
                        if config.get("qa_scheme") != "binary" or not qa:
                            raise ValueError(
                                "Mission optical alignment requires calibrated binary QA."
                            )
                        valid &= arrays[qa - 1] == 1
                    fraction = float(valid.sum() / inside.sum())
                    if fraction < minimum:
                        raise ValueError(
                            "Derived source valid AOI fraction below approved minimum."
                        )
                    path = base / (role + "-aligned.tif")
                    with rasterio.open(
                        path,
                        "w",
                        driver="GTiff",
                        count=src.count,
                        width=template.width,
                        height=template.height,
                        dtype="float64",
                        crs=template.crs,
                        transform=template.transform,
                        nodata=np.nan,
                        compress="deflate",
                    ) as dst:
                        dst.write(arrays)
                        dst.update_tags(**src.tags())
                        dst.update_tags(
                            ALIGNMENT_METHOD="nearest",
                            ALIGNMENT_KIND="mission_coarsest_grid",
                        )
                        for b in range(1, src.count + 1):
                            dst.update_tags(b, **src.tags(b))
                            if src.units[b - 1]:
                                dst.set_band_unit(b, src.units[b - 1])
                            if src.descriptions[b - 1]:
                                dst.set_band_description(
                                    b, src.descriptions[b - 1]
                                )
                    provenance = {
                        "schema": "geofathom-mission-alignment-1",
                        "source_id": ids[role],
                        "source_sha256": hashes[role],
                        "template_id": ids[target],
                        "template_sha256": hashes[target],
                        "output_sha256": file_sha256(path),
                        "method": "nearest",
                        "valid_aoi_fraction": fraction,
                        "shape": list(shape),
                        "source_cell_m": list(metadata[role]["size"]),
                        "target_cell_m": list(metadata[target]["size"]),
                        "qualification": "Derived horizontal grid; no added native resolution, vertical conversion or independent accuracy.",
                    }
                    asset = store_upload(
                        path,
                        "mission-" + role + "-aligned.tif",
                        provenance=json.dumps(
                            provenance, sort_keys=True, allow_nan=False
                        ),
                    )
                    updates[role + "_id"] = asset["id"]
                    receipts.append(
                        {"role": role, "asset": asset, "alignment": provenance}
                    )
    return updates, receipts
