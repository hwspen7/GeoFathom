"""Bounded per-instance window polygonization of a global instance raster."""

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes, rasterize
from rasterio.windows import Window
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from imagery.raster import RasterError
from .building_geo_export import repair_native_geometry
from .building_outline import fitted_outline

MAX_OBJECTS = 500_000
MAX_OBJECT_WINDOW = 4_194_304
MAX_BOX_WORK = 536_870_912


def export_stream_vectors(
    source,
    destination,
    expected_instances,
    *,
    outline=fitted_outline,
    maximum_object_window=MAX_OBJECT_WINDOW,
):
    """Scan bounded raster blocks for object boxes, then emit one feature at a time.

    Every output native polygon must rasterize to its complete ID support. The
    fitted polygon cannot extend beyond that native contour. This is a native
    support guarantee, not a survey-accuracy or WGS84 topology certification.
    """
    if (
        type(expected_instances) is not int
        or not 0 <= expected_instances <= MAX_OBJECTS
    ):
        raise RasterError("Streaming vector instance count exceeds budget.")
    if not MAX_OBJECT_WINDOW <= maximum_object_window <= 16_777_216:
        raise RasterError(
            "Invalid explicit per-object vector window allowance."
        )
    n = expected_instances + 1
    left = np.full(n, np.iinfo(np.int32).max, np.int32)
    top = left.copy()
    right = np.full(n, -1, np.int32)
    bottom = right.copy()
    counts = np.zeros(n, np.int64)
    destination = Path(destination)
    with rasterio.open(source) as ds:
        if (
            ds.count != 1
            or ds.dtypes[0] != "int32"
            or ds.nodata != -1
            or not ds.crs
        ):
            raise RasterError(
                "Require a georeferenced global int32 instance raster."
            )
        for _, window in ds.block_windows(1):
            raw = ds.read(1, window=window)
            if int(raw.min()) < -1 or int(raw.max()) >= n:
                raise RasterError("Unexpected global instance identifier.")
            y, x = np.nonzero(raw > 0)
            v = raw[y, x]
            x = x + int(window.col_off)
            y = y + int(window.row_off)
            np.minimum.at(left, v, x)
            np.minimum.at(top, v, y)
            np.maximum.at(right, v, x)
            np.maximum.at(bottom, v, y)
            np.add.at(counts, v, 1)
        if np.any(counts[1:] == 0):
            raise RasterError("Global IDs must be contiguous and observed.")
        widths = right[1:].astype(np.int64) - left[1:] + 1
        heights = bottom[1:].astype(np.int64) - top[1:] + 1
        work = widths * heights
        if (
            np.any(work > maximum_object_window)
            or int(work.sum()) > MAX_BOX_WORK
        ):
            raise RasterError(
                "Global vector window budget exceeded; raster retained in staged workflow only."
            )
        with (
            (destination / "footprints.geojson").open(
                "w", encoding="utf-8"
            ) as geo,
            (destination / "footprints-native.json").open(
                "w", encoding="utf-8"
            ) as native,
            (destination / "building_geometry.csv").open(
                "w", encoding="utf-8", newline=""
            ) as table,
        ):
            geo.write('{"type":"FeatureCollection","features":[')
            native.write(
                '{"type":"FeatureCollection","coordinate_space":"native_crs","crs_wkt":'
                + json.dumps(ds.crs.to_wkt())
                + ',"features":['
            )
            writer = csv.DictWriter(
                table,
                fieldnames=(
                    "instance_id",
                    "pixel_area",
                    "outline_status",
                    "repair_status",
                ),
            )
            writer.writeheader()
            for i in range(1, n):
                window = Window(
                    int(left[i]),
                    int(top[i]),
                    int(widths[i - 1]),
                    int(heights[i - 1]),
                )
                mask = ds.read(1, window=window) == i
                t = ds.window_transform(window)
                contours = list(
                    shapes(
                        mask.astype(np.uint8),
                        mask=mask,
                        transform=t,
                        connectivity=4,
                    )
                )
                if len(contours) != 1:
                    raise RasterError(
                        "Global instance must have exactly one connected support."
                    )
                original, repair = repair_native_geometry(
                    shape(contours[0][0]), 1, mask.astype(np.int32), t
                )
                refined, diag = outline(original, t)
                if (
                    not refined.is_valid
                    or refined.is_empty
                    or refined.difference(original).area
                    > max(1e-8, original.area * 1e-12)
                    or not np.array_equal(
                        rasterize(
                            [(mapping(refined), 1)],
                            out_shape=mask.shape,
                            transform=t,
                            dtype="uint8",
                        )
                        > 0,
                        mask,
                    )
                ):
                    raise RasterError(
                        "Streaming outline changed exact native support."
                    )
                wgs = transform_geom(
                    ds.crs,
                    "EPSG:4326",
                    mapping(refined),
                    antimeridian_cutting=True,
                    precision=-1,
                )
                g = shape(wgs)
                if (
                    g.is_empty
                    or not g.is_valid
                    or not np.isfinite(g.bounds).all()
                    or not (
                        -180.000001 <= g.bounds[0] <= g.bounds[2] <= 180.000001
                        and -90.000001
                        <= g.bounds[1]
                        <= g.bounds[3]
                        <= 90.000001
                    )
                ):
                    raise RasterError("Invalid geographic streaming footprint.")
                props = {
                    "instance_id": i,
                    "pixel_area": int(counts[i]),
                    "outline_status": diag["outline_status"],
                    "repair_status": repair,
                }
                writer.writerow(props)
                for stream, geometry in (
                    (geo, wgs),
                    (native, mapping(refined)),
                ):
                    if i > 1:
                        stream.write(",")
                    json.dump(
                        {
                            "type": "Feature",
                            "properties": props,
                            "geometry": geometry,
                        },
                        stream,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
            geo.write("]}")
            native.write("]}")
    return {
        "features": expected_instances,
        "bounding_box_pixels": int(work.sum()),
        "exact_native_pixel_support": True,
        "outward_expansion_guard": True,
        "qualification": "not_surveyed_or_global_wgs84_topology_audit",
    }
