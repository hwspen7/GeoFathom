"""Georeferenced footprint artifacts with guarded geometry and topology audit."""

import csv
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import shapes, rasterize
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from shapely import make_valid
from shapely.strtree import STRtree
from imagery.raster import RasterError
from .building_outline import fitted_outline


def repair_native_geometry(polygon, identifier, ids, transform):
    """Repair polygonal raster contours only if exact native cells survive."""
    if polygon.is_valid and not polygon.is_empty:
        return polygon, "native_valid"
    repaired = make_valid(polygon)

    def parts(g):
        if g.geom_type == "Polygon":
            return [g]
        if g.geom_type in ("MultiPolygon", "GeometryCollection"):
            return [p for child in g.geoms for p in parts(child)]
        return []

    candidate = unary_union(parts(repaired))
    if (
        candidate.is_empty
        or not candidate.is_valid
        or candidate.geom_type not in ("Polygon", "MultiPolygon")
    ):
        raise RasterError(
            "Native geometry cannot be repaired without losing polygonal support."
        )
    from shapely.affinity import affine_transform

    inv = ~transform
    pixel = affine_transform(
        candidate, [inv.a, inv.b, inv.d, inv.e, inv.c, inv.f]
    )
    x0, y0, x1, y1 = pixel.bounds
    x0 = max(0, math.floor(x0) - 1)
    y0 = max(0, math.floor(y0) - 1)
    x1 = min(ids.shape[1], math.ceil(x1) + 1)
    y1 = min(ids.shape[0], math.ceil(y1) + 1)
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > 4_194_304:
        raise RasterError(
            "Geometry repair exceeds the exact-support allowance."
        )
    window = ids[y0:y1, x0:x1] == identifier
    from rasterio.transform import Affine

    cells = rasterize(
        [(mapping(pixel), 1)],
        out_shape=window.shape,
        transform=Affine.translation(x0, y0),
        dtype="uint8",
    )
    if not np.array_equal(cells > 0, window):
        raise RasterError("Geometry repair would alter native instance pixels.")
    return candidate, "native_repaired_exact_support"


def export_footprints(
    destination, ids, valid, source, *, probability=None, outline_mode="fitted"
):
    if outline_mode not in ("fitted", "orthogonal"):
        raise RasterError("Unknown footprint outline mode.")
    if (
        ids.shape != valid.shape
        or ids.dtype != np.int32
        or valid.dtype != np.bool_
        or np.any(ids < 0)
        or np.any((ids > 0) & ~valid)
    ):
        raise RasterError("Invalid geographic instance support.")
    root = Path(destination)
    with rasterio.open(source) as src:
        if not src.crs or src.transform.is_identity or src.shape != ids.shape:
            raise RasterError(
                "AOI output requires a real aligned source CRS and transform."
            )
        crs, transform = src.crs, src.transform
    profile = {
        "driver": "GTiff",
        "width": ids.shape[1],
        "height": ids.shape[0],
        "count": 1,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(
        root / "instances.tif", "w", **profile, dtype="int32", nodata=-1
    ) as dst:
        dst.write(np.where(valid, ids, -1).astype(np.int32), 1)
    with rasterio.open(
        root / "mask.tif", "w", **profile, dtype="uint8", nodata=255
    ) as dst:
        dst.write(np.where(valid, ids > 0, 255).astype(np.uint8), 1)
    if probability is not None:
        if (
            probability.shape != ids.shape
            or not np.isfinite(probability).all()
            or np.any((probability[valid] < 0) | (probability[valid] > 1))
        ):
            raise RasterError("Invalid georeferenced probability field.")
        with rasterio.open(
            root / "probability.tif", "w", **profile, dtype="float32", nodata=-1
        ) as dst:
            dst.write(np.where(valid, probability, -1).astype(np.float32), 1)
    native = []
    geo = []
    geoms = []
    statuses = {}
    seen = set()
    repairs = 0
    counts = np.bincount(ids.ravel())
    for geom, value in shapes(
        ids, mask=ids > 0, transform=transform, connectivity=4
    ):
        identifier = int(value)
        polygon = shape(geom)
        if identifier in seen:
            raise RasterError(
                "Output requires unique connected instance geometry."
            )
        seen.add(identifier)
        polygon, repair = repair_native_geometry(
            polygon, identifier, ids, transform
        )
        repairs += int(repair != "native_valid")
        if outline_mode == "orthogonal":
            from .building_urban_outline import orthogonal_outline

            refined, diag = orthogonal_outline(polygon, transform)
        else:
            refined, diag = fitted_outline(polygon, transform)
        if not refined.is_valid or refined.is_empty:
            raise RasterError("Guarded geometry failed validity.")
        status = diag["outline_status"]
        statuses[status] = statuses.get(status, 0) + 1
        parts = (
            [refined] if refined.geom_type == "Polygon" else list(refined.geoms)
        )
        props = {
            "instance_id": identifier,
            "pixel_area": int(counts[identifier]),
            "outline_status": status,
            "repair_status": repair,
            "vertices": sum(
                len(p.exterior.coords)
                - 1
                + sum(len(r.coords) - 1 for r in p.interiors)
                for p in parts
            ),
            "holes": sum(len(p.interiors) for p in parts),
            "compactness": float(4 * math.pi * refined.area / refined.length**2)
            if refined.length
            else None,
        }
        if crs.is_projected:
            factor = crs.linear_units_factor[1]
            props.update(
                area_m2=float(refined.area * factor**2),
                perimeter_m=float(refined.length * factor),
            )
        native.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": mapping(refined),
            }
        )
        wgs = transform_geom(
            crs,
            "EPSG:4326",
            mapping(refined),
            antimeridian_cutting=True,
            precision=-1,
        )
        g = shape(wgs)
        if (
            g.is_empty
            or not g.is_valid
            or not all(np.isfinite(g.bounds))
            or not (
                -180.000001 <= g.bounds[0] <= g.bounds[2] <= 180.000001
                and -90.000001 <= g.bounds[1] <= g.bounds[3] <= 90.000001
            )
        ):
            raise RasterError("WGS84 footprint transform is not valid.")
        geo.append({"type": "Feature", "properties": props, "geometry": wgs})
        geoms.append(refined)
    if geoms:
        tree = STRtree(geoms)
        comparisons = 0
        for i, g in enumerate(geoms):
            for j in tree.query(g):
                if j <= i:
                    continue
                comparisons += 1
                if comparisons > 2_000_000:
                    raise RasterError(
                        "Topology audit exceeds its comparison allowance."
                    )
                if g.intersection(geoms[j]).area > max(
                    1e-8, min(g.area, geoms[j].area) * 1e-9
                ):
                    raise RasterError(
                        "Positive-area overlap in final building topology."
                    )
    else:
        comparisons = 0
    (root / "footprints-native.json").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "coordinate_space": "native_crs",
                "crs_wkt": crs.to_wkt(),
                "features": native,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    (root / "footprints.geojson").write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": geo}, allow_nan=False
        ),
        encoding="utf-8",
    )
    with (root / "building_geometry.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        columns = (
            "instance_id",
            "pixel_area",
            "area_m2",
            "perimeter_m",
            "vertices",
            "holes",
            "compactness",
            "outline_status",
            "repair_status",
        )
        writer = csv.DictWriter(
            stream, fieldnames=columns, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(f["properties"] for f in native)
    return {
        "features": len(geo),
        "valid_geometry": True,
        "positive_area_overlap": 0,
        "exact_support_repairs": repairs,
        "topology_pairs_checked": comparisons,
        "outline_statuses": statuses,
        "area_units": "projected_square_metres"
        if crs.is_projected
        else "pixel_area_only",
        "crs": str(crs),
        "transform": list(transform),
        "positional_accuracy": "not_established",
    }
