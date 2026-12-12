"""Independent, bounded artifact consistency and projected topology audit."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_window, rasterize
from shapely.geometry import shape, mapping
from shapely.ops import transform
from shapely.strtree import STRtree
from pyproj import CRS, Transformer

from .building_dataset import canonical_sha
from .building_stream import MAX_SCENE_PIXELS
from .building_stream_vectors import MAX_OBJECTS, MAX_OBJECT_WINDOW, MAX_BOX_WORK

REQUIRED = {
    "instances.tif",
    "mask.tif",
    "footprints-native.json",
    "footprints.geojson",
    "building_geometry.csv",
}
OVERLAP_TOLERANCE_M2 = 1e-6
COORDINATE_TOLERANCE_M = 0.001
MAX_VECTOR_BYTES = 256 * 1024**2
MAX_PAIR_CHECKS = 2_000_000


def digest(path):
    # Do not reuse the inference process's cached digest.
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_features(path, n):
    if path.stat().st_size > MAX_VECTOR_BYTES:
        raise ValueError("Vector audit exceeds file budget.")
    data = json.loads(path.read_text(encoding="utf-8"))
    features = data["features"]
    if data["type"] != "FeatureCollection" or len(features) != n:
        raise ValueError("Unexpected vector collection or count.")
    result = {}
    for feature in features:
        props = feature["properties"]
        i = props["instance_id"]
        if type(i) is not int or not 1 <= i <= n or i in result:
            raise ValueError("Duplicate or invalid vector ID.")
        g = shape(feature["geometry"])
        if (
            g.geom_type not in ("Polygon", "MultiPolygon")
            or g.is_empty
            or not g.is_valid
            or g.area <= 0
            or not np.isfinite(g.bounds).all()
        ):
            raise ValueError("Invalid polygon geometry.")
        result[i] = (g, props["pixel_area"])
    return data, result


def overlaps(geometries):
    tree = STRtree(geometries)
    count = 0
    maximum = 0.0
    checks = 0
    for i, g in enumerate(geometries):
        for j in tree.query(g, predicate="intersects"):
            if j <= i:
                continue
            checks += 1
            if checks > MAX_PAIR_CHECKS:
                raise ValueError("Topology pair budget exceeded.")
            area = float(g.intersection(geometries[j]).area)
            maximum = max(maximum, area)
            count += int(area > OVERLAP_TOLERANCE_M2)
    return count, maximum


def audit(source, root):
    source = Path(source)
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (
        m.get("mode") != "streaming_instances"
        or m.get("sha256")
        != canonical_sha({k: v for k, v in m.items() if k != "sha256"})
        or set(m.get("artifacts", {})) != REQUIRED
        or m.get("source_sha256") != digest(source)
    ):
        raise ValueError("Streaming receipt or source identity mismatch.")
    for name, expected in m["artifacts"].items():
        p = root / name
        if p.is_symlink() or digest(p) != expected:
            raise ValueError("Artifact checksum mismatch: " + name)
    n = m["mosaic"]["instances"]
    if type(n) is not int or not 0 <= n <= MAX_OBJECTS:
        raise ValueError("Instance audit exceeds count budget.")
    native_data, native = load_features(root / "footprints-native.json", n)
    _, wgs = load_features(root / "footprints.geojson", n)
    if any(
        not (
            -180 <= g.bounds[0] <= g.bounds[2] <= 180
            and -90 <= g.bounds[1] <= g.bounds[3] <= 90
        )
        for g, _ in wgs.values()
    ):
        raise ValueError("Geographic coordinate range invalid.")
    counts = np.zeros(n + 1, np.int64)
    mask_errors = valid_errors = support_errors = coordinate_errors = (
        attribute_errors
    ) = unknown = work = 0
    max_error = 0.0
    restored = []
    with (
        rasterio.open(source) as src,
        rasterio.open(root / "instances.tif") as ds,
        rasterio.open(root / "mask.tif") as mask,
    ):
        crs = CRS.from_user_input(ds.crs)
        if (
            not crs.is_projected
            or any(
                abs(a.unit_conversion_factor - 1) > 1e-12
                for a in crs.axis_info[:2]
            )
            or native_data.get("coordinate_space") != "native_crs"
            or CRS.from_wkt(native_data["crs_wkt"]) != crs
        ):
            raise ValueError(
                "Metric topology audit requires a matching metre-based projected CRS."
            )
        if (
            src.width * src.height > MAX_SCENE_PIXELS
            or src.count < 3
            or list(src.shape) != m["shape"]
            or (src.shape, src.transform, src.crs)
            != (ds.shape, ds.transform, ds.crs)
            or (src.shape, src.transform, src.crs)
            != (mask.shape, mask.transform, mask.crs)
            or ds.count != 1
            or ds.dtypes[0] != "int32"
            or ds.nodata != -1
            or mask.count != 1
            or mask.dtypes[0] != "uint8"
            or mask.nodata != 255
        ):
            raise ValueError("Source and result grids or encodings differ.")
        for _, window in ds.block_windows(1):
            ids = ds.read(1, window=window)
            binary = mask.read(1, window=window)
            if int(ids.min()) < -1 or int(ids.max()) > n:
                raise ValueError("Unexpected raster ID.")
            valid = (src.read_masks([1, 2, 3], window=window) > 0).all(axis=0)
            valid_errors += int(np.count_nonzero(valid != (ids >= 0)))
            unknown += int((ids < 0).sum())
            mask_errors += int(
                np.count_nonzero(binary != np.where(ids < 0, 255, ids > 0))
            )
            counts += np.bincount(ids[ids >= 0], minlength=n + 1)
        project = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        for i in range(1, n + 1):
            g, pixels = native[i]
            geo, gpixels = wgs[i]
            window = geometry_window(ds, [mapping(g)], pad_x=1, pad_y=1)
            cost = int(window.width * window.height)
            work += cost
            if cost > MAX_OBJECT_WINDOW or work > MAX_BOX_WORK:
                raise ValueError(
                    "Native support audit exceeds raster window budget."
                )
            actual = ds.read(1, window=window) == i
            reconstructed = rasterize(
                [(mapping(g), 1)],
                out_shape=actual.shape,
                transform=ds.window_transform(window),
                dtype="uint8",
            ).astype(bool)
            support_errors += int(
                not np.array_equal(actual, reconstructed)
                or int(actual.sum()) != int(counts[i])
            )
            attribute_errors += int(
                pixels != int(counts[i]) or gpixels != int(counts[i])
            )
            back = transform(project.transform, geo)
            if not back.is_valid or back.is_empty:
                raise ValueError("Invalid restored geographic geometry.")
            error = float(g.hausdorff_distance(back))
            max_error = max(max_error, error)
            coordinate_errors += int(
                not np.isfinite(error) or error > COORDINATE_TOLERANCE_M
            )
            restored.append(back)
    native_pairs, native_max = overlaps([native[i][0] for i in range(1, n + 1)])
    geo_pairs, geo_max = overlaps(restored)
    with (root / "building_geometry.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != n or {int(r["instance_id"]) for r in rows} != set(native):
        raise ValueError("CSV identifiers do not match vector IDs.")
    csv_errors = sum(
        int(int(r["pixel_area"]) != int(counts[int(r["instance_id"])]))
        for r in rows
    )
    report = {
        "schema": "geofathom-stream-topology-audit-1",
        "receipt_sha256": m["sha256"],
        "source_sha256": m["source_sha256"],
        "instances": n,
        "artifact_checksums_verified": True,
        "source_grid_identical": True,
        "missing_instance_ids": int((counts[1:] == 0).sum()),
        "invalid_native_geometries": 0,
        "invalid_wgs84_geometries": 0,
        "native_overlapping_pairs": native_pairs,
        "wgs84_overlapping_pairs": geo_pairs,
        "maximum_native_overlap_m2": native_max,
        "maximum_wgs84_overlap_m2": geo_max,
        "raster_mask_mismatch_pixels": mask_errors,
        "source_validity_mismatch_pixels": valid_errors,
        "native_support_mismatch": support_errors,
        "coordinate_mismatch": coordinate_errors,
        "maximum_coordinate_error_m": max_error,
        "csv_pixel_area_mismatch": csv_errors,
        "vector_pixel_area_mismatch": attribute_errors,
        "foreground_pixels": int(counts[1:].sum()),
        "valid_pixels": int(counts.sum()),
        "unknown_pixels": unknown,
        "overlap_tolerance_m2": OVERLAP_TOLERANCE_M2,
        "coordinate_tolerance_m": COORDINATE_TOLERANCE_M,
        "scope": "Artifact integrity and numerical geometry only; not independent detection or survey accuracy.",
    }
    report["passed"] = bool(
        not any(
            (
                report["missing_instance_ids"],
                native_pairs,
                geo_pairs,
                mask_errors,
                valid_errors,
                support_errors,
                coordinate_errors,
                csv_errors,
                attribute_errors,
            )
        )
        and all(
            report[k] == m["mosaic"][k]
            for k in ("foreground_pixels", "valid_pixels", "unknown_pixels")
        )
    )
    if digest(source) != m["source_sha256"] or any(
        digest(root / k) != v for k, v in m["artifacts"].items()
    ):
        raise ValueError("Source or result changed during audit.")
    report["sha256"] = canonical_sha(report)
    return report
