"""Plan and materialize bounded Open Cities candidate development chips.

Spatial sampling is fixed before label geometries are read. The result is
a sealed candidate package, not a qualified holdout or an accuracy claim.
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
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import numpy as np
import rasterio
from rasterio.enums import MergeAlg
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely import transform, is_valid_reason, get_coordinates
from shapely.geometry import shape, box, mapping
from shapely.strtree import STRtree
from pyproj import CRS, Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha
from tooling.building_open_cities import ROOTS, REGIONS, linked
from tooling.building_reference_io import (
    cached_reference,
    feature_collection_header,
    feature_records,
    DEFAULT_LABEL_BYTES,
    MAX_LABEL_BYTES,
)

MAX_FEATURES = 2_000_000
MAX_RETAINED_COORDINATES = 4_000_000
MAX_RETAINED_GEOMETRIES = 100_000
MAX_ISSUE_DETAILS = 10_000
MAX_GRID_WINDOWS = 1_000_000
MAX_CHIPS = 512
SCHEMA = "geofathom-open-cities-candidate-plan-1"


def seal(data):
    return {**data, "sha256": canonical_sha(data)}


def verify(data, schema):
    if data.get("schema") != schema or data.get("sha256") != canonical_sha(
        {k: v for k, v in data.items() if k != "sha256"}
    ):
        raise ValueError("Invalid sealed " + schema)
    return data


def choose_windows(width, height, size, count, key, seed=731):
    """Full, disjoint native-grid chips chosen without labels or predictions."""
    nx, ny = width // size, height // size
    n = nx * ny
    if not 1 <= n <= MAX_GRID_WINDOWS:
        raise ValueError("Scene has no full chips or exceeds grid budget.")

    def rank(index):
        return hashlib.sha256(f"{seed}:{key}:{index}".encode()).digest()

    indices = sorted(range(n), key=rank)[:count]
    return [[i % nx * size, i // nx * size, size, size] for i in indices]


def valid_asset(root, url, suffix):
    if (
        root not in ROOTS
        or linked(root, url, root) != url
        or not urlparse(url).path.lower().endswith(suffix)
    ):
        raise ValueError("Unexpected source asset path.")
    return url


def grid(ds):
    if (
        ds.count < 3
        or any(t != "uint8" for t in ds.dtypes[:3])
        or not ds.crs
        or ds.transform.is_identity
        or not np.isfinite(tuple(ds.transform)).all()
        or abs(ds.transform.determinant) <= 0
    ):
        raise ValueError("Expected native georeferenced RGB uint8 raster.")
    return {
        "width": ds.width,
        "height": ds.height,
        "crs": ds.crs.to_wkt(),
        "transform": list(ds.transform),
        "resolution": list(ds.res),
        "bounds": list(ds.bounds),
        "bands": ds.count,
        "dtypes": list(ds.dtypes),
    }


def plan(
    inventory,
    *,
    size=512,
    count=8,
    all_scenes=False,
    seed=731,
    opener=rasterio.open,
):
    inventory = Path(inventory)
    raw = json.loads(inventory.read_text(encoding="utf-8"))
    if (
        raw.get("schema") != "geofathom-open-cities-inventory-1"
        or raw.get("catalog") not in ROOTS
        or not 128 <= size <= 1024
        or not 1 <= count <= 16
        or not 1 <= len(raw["scenes"]) <= 200
    ):
        raise ValueError("Invalid inventory or sampling budget.")
    root = raw["catalog"]
    scenes = []
    used = set()
    ids = set()
    for item in sorted(
        raw["scenes"], key=lambda s: (s["region_code"], s["scene_id"])
    ):
        code, key = item["region_code"], item["scene_id"]
        if not all(
            re.fullmatch(r"[A-Za-z0-9_-]{1,80}", v) for v in (code, key)
        ):
            raise ValueError("Invalid source identity.")
        if (code, key) in ids:
            raise ValueError("Duplicate source identity.")
        ids.add((code, key))
        if not all_scenes and code in used:
            continue
        used.add(code)
        image = valid_asset(root, item["image"], (".tif", ".tiff"))
        labels = valid_asset(root, item["labels"], (".geojson",))
        # Only raster header/metadata is accessed here; no label data.
        with opener(image) as ds:
            g = grid(ds)
        windows = choose_windows(
            g["width"], g["height"], size, count, key, seed
        )
        scenes.append(
            {
                **item,
                "region": REGIONS.get(code, item["region"]),
                "conservative_group": "open-cities-" + code,
                "image": image,
                "labels": labels,
                "grid": g,
                "windows": windows,
            }
        )
    if not scenes or sum(len(s["windows"]) for s in scenes) > MAX_CHIPS:
        raise ValueError("Candidate chip budget exceeded.")
    return seal(
        {
            "schema": SCHEMA,
            "inventory_sha256": file_sha256(inventory),
            "catalog": root,
            "size": size,
            "chips_per_scene": count,
            "seed": seed,
            "all_scenes": all_scenes,
            "selection": "Lexicographic first scene per region (pilot) or all scenes; SHA-256 ranked nonoverlapping full native windows; no labels or density used.",
            "grouping": "Conservative city grouping; scene IDs are not independent acquisitions.",
            "qualified_holdout": False,
            "scenes": scenes,
        }
    )


def collect_reference(
    features,
    source_crs,
    crs,
    *,
    quarantine=False,
    regions=None,
    scene_extent=None,
):
    """Scan every feature, keeping only geometry relevant to planned windows."""
    source = CRS.from_user_input(source_crs)
    project = Transformer.from_crs(source, crs, always_xy=True)

    def project_xy(coords):
        x, y = project.transform(coords[:, 0], coords[:, 1], errcheck=True)
        return np.column_stack((x, y))

    geometries = []
    envelopes = []
    issues = []
    total = valid_count = quarantined = retained_coords = 0
    intersects_scene = False
    selected = STRtree(regions) if regions is not None else None
    for index, feature in enumerate(features, 1):
        total = index
        if total > MAX_FEATURES:
            raise ValueError("Reference feature scan budget exceeded.")
        try:
            g = shape(feature["geometry"])
            coords = get_coordinates(g)
            if not len(coords) or not np.isfinite(coords).all():
                raise ValueError("Missing or nonfinite geometry coordinates.")
            if source.is_geographic and not (
                -180 <= g.bounds[0] <= g.bounds[2] <= 180
                and -90 <= g.bounds[1] <= g.bounds[3] <= 90
            ):
                raise ValueError(
                    "Reference longitude/latitude outside expected range."
                )
            valid_polygon = (
                g.geom_type in ("Polygon", "MultiPolygon")
                and g.is_valid
                and not g.is_empty
                and g.area > 0
            )
            reason = (
                None
                if valid_polygon
                else f"{g.geom_type}: {is_valid_reason(g)}; area={g.area}"
            )
            native = transform(g, project_xy)
            native_coords = get_coordinates(native)
            if not len(native_coords) or not np.isfinite(native_coords).all():
                raise ValueError("Missing or nonfinite projected coordinates.")
            if reason is None and (
                not native.is_valid or native.is_empty or native.area <= 0
            ):
                reason = "Invalid projected polygon: " + is_valid_reason(native)
        except Exception as exc:
            raise ValueError(
                f"Unlocatable reference feature {index}: {exc}"
            ) from exc
        relevant = selected is None or len(selected.query(native.envelope)) > 0
        if reason is not None:
            if not quarantine:
                raise ValueError(f"Invalid reference polygon {index}: {reason}")
            quarantined += 1
            if len(issues) < MAX_ISSUE_DETAILS:
                issues.append(
                    {
                        "feature_index": index,
                        "reason": reason,
                        "native_bounds": list(native.bounds),
                        "action": "mask_envelope_plus_one_pixel",
                        "intersects_planned_extent": bool(relevant),
                    }
                )
            if relevant:
                envelopes.append(native.envelope)
                retained_coords += 5
        else:
            valid_count += 1
            if scene_extent is None or native.intersects(scene_extent):
                intersects_scene = True
            if relevant:
                geometries.append(native)
                retained_coords += len(native_coords)
        if (
            len(geometries) + len(envelopes) > MAX_RETAINED_GEOMETRIES
            or retained_coords > MAX_RETAINED_COORDINATES
        ):
            raise ValueError(
                "Planned-window reference geometry memory budget exceeded."
            )
    if not total or not valid_count or not intersects_scene:
        raise ValueError(
            "No valid reference polygons intersect the scene; coverage cannot be assumed."
        )
    audit = {
        "reference_features": total,
        "valid_reference_features": valid_count,
        "quarantined_reference_features": quarantined,
        "geometry_issues": issues,
        "geometry_issue_details_truncated": quarantined > len(issues),
        "retained_valid_geometries": len(geometries),
        "retained_suspect_envelopes": len(envelopes),
        "retained_coordinate_count": retained_coords,
    }
    return geometries, envelopes, audit


def reference_geometries(data, crs, *, quarantine=False):
    """In-memory adapter for small fixtures and the strict reference API."""
    if data.get("type") != "FeatureCollection" or not isinstance(
        data.get("features"), list
    ):
        raise ValueError("Expected GeoJSON FeatureCollection.")
    declared = data.get("crs")
    source = declared["properties"]["name"] if declared else "OGC:CRS84"
    geoms, envelopes, audit = collect_reference(
        data["features"], source, crs, quarantine=quarantine
    )
    return (geoms, envelopes, audit["geometry_issues"]) if quarantine else geoms


def stream_reference(path, ds, windows):
    # Bounding boxes are padded by the same native margin as raster_reference.
    # No reference is selected based on building density or model predictions.
    regions = []
    for x, y, w, h in windows:
        t = ds.window_transform(Window(x, y, w, h))
        corners = [t * (a, b) for a, b in ((0, 0), (w, 0), (0, h), (w, h))]
        xs, ys = zip(*corners)
        pad = float(np.hypot(t.a, t.d) + np.hypot(t.b, t.e))
        regions.append(
            box(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        )
    source = feature_collection_header(path)
    return collect_reference(
        feature_records(path),
        source,
        ds.crs,
        quarantine=True,
        regions=regions,
        scene_extent=box(*ds.bounds),
    )


def raster_reference(
    geometries,
    tree,
    transform_,
    shape_,
    valid,
    *,
    suspect_tree=None,
    return_audit=False,
):
    h, w = shape_
    # All four corners are used for rotated affine grids.
    corners = [transform_ * (x, y) for x, y in ((0, 0), (w, 0), (0, h), (w, h))]
    xs, ys = zip(*corners)
    extent = box(min(xs), min(ys), max(xs), max(ys))
    indices = sorted(int(i) for i in tree.query(extent, predicate="intersects"))
    ids = np.zeros(shape_, np.int32)
    hits = np.zeros(shape_, np.uint32)
    if indices:
        ids = rasterize(
            [(mapping(geometries[i]), i + 1) for i in indices],
            out_shape=shape_,
            transform=transform_,
            dtype="int32",
        )
        hits = rasterize(
            [(mapping(geometries[i]), 1) for i in indices],
            out_shape=shape_,
            transform=transform_,
            dtype="uint32",
            merge_alg=MergeAlg.add,
        )
    suspect = np.zeros(shape_, bool)
    if suspect_tree is not None:
        # Mask the entire suspect envelope with one pixel of native padding.
        # This is deliberately conservative, not a repaired reference polygon.
        padding = float(
            np.hypot(transform_.a, transform_.d)
            + np.hypot(transform_.b, transform_.e)
        )
        query = box(
            min(xs) - padding,
            min(ys) - padding,
            max(xs) + padding,
            max(ys) + padding,
        )
        regions = []
        for i in suspect_tree.query(query):
            a, b, c, d = suspect_tree.geometries[int(i)].bounds
            regions.append(
                (
                    mapping(
                        box(a - padding, b - padding, c + padding, d + padding)
                    ),
                    1,
                )
            )
        if regions:
            suspect = rasterize(
                regions,
                out_shape=shape_,
                transform=transform_,
                all_touched=True,
                dtype="uint8",
            ).astype(bool)
    unknown = ~valid | (hits > 1) | suspect
    ids[unknown] = -1
    result = (ids, int((hits > 1).sum()), len(indices))
    return (*result, int(suspect.sum())) if return_audit else result


def write_raster(path, values, profile, nodata=None, valid=None):
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            path,
            "w",
            **profile,
            count=values.shape[0],
            dtype=values.dtype,
            nodata=nodata,
        ) as dst:
            dst.write(values)
            if valid is not None:
                dst.write_mask(valid.astype(np.uint8) * 255)


def materialize(
    plan_path,
    output,
    *,
    opener=rasterio.open,
    fetch=None,
    cache=None,
    max_label_bytes=DEFAULT_LABEL_BYTES,
):
    p = verify(json.loads(Path(plan_path).read_text(encoding="utf-8")), SCHEMA)
    output = Path(output)
    if (
        output.exists()
        or p["qualified_holdout"] is not False
        or p["catalog"] not in ROOTS
    ):
        raise ValueError(
            "Choose fresh candidate output and an unqualified plan."
        )
    if not 1 <= sum(len(s["windows"]) for s in p["scenes"]) <= MAX_CHIPS:
        raise ValueError("Candidate chip budget exceeded.")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache) if cache else output.parent / "reference-cache"
    if not 1 <= max_label_bytes <= MAX_LABEL_BYTES:
        raise ValueError("Invalid reference byte budget.")
    # Check dependency before downloading any source.
    import ijson  # noqa: F401

    with TemporaryDirectory(prefix=".open-cities-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        samples = []
        reports = []
        for index, s in enumerate(p["scenes"]):
            # Recheck paths and the deterministic plan before reading labels.
            image = valid_asset(p["catalog"], s["image"], (".tif", ".tiff"))
            labels = valid_asset(p["catalog"], s["labels"], (".geojson",))
            label_file = stage / f"scene-{index:03d}-reference.geojson"
            with opener(image) as ds:
                g = grid(ds)
                if g != s["grid"] or s["windows"] != choose_windows(
                    ds.width,
                    ds.height,
                    p["size"],
                    p["chips_per_scene"],
                    s["scene_id"],
                    p["seed"],
                ):
                    raise ValueError(
                        "Remote grid or frozen sampling plan changed."
                    )
                receipt = cached_reference(
                    labels,
                    s["label_metadata_sha256"],
                    cache,
                    label_file,
                    max_bytes=max_label_bytes,
                    fetch=fetch,
                )
                label_hash = receipt["sha256"]
                print(
                    f"Reference {s['region']} / {s['scene_id']}: {receipt['bytes']/1024**2:.1f} MiB; scanning",
                    flush=True,
                )
                common = {
                    "scene_id": s["scene_id"],
                    "region": s["region"],
                    "group": s["conservative_group"],
                    "reference_file": label_file.name,
                    "reference_sha256": label_hash,
                    "reference_bytes": receipt["bytes"],
                    "acquisition": s["datetime"],
                    "acquisition_date_unverified": s[
                        "acquisition_date_unverified"
                    ],
                    "image_license": s["image_license"],
                    "label_license": s["label_license"],
                    "training_overlap_review": "unknown",
                    "status": "unknown",
                }
                try:
                    geometries, envelopes, reference_audit = stream_reference(
                        label_file, ds, s["windows"]
                    )
                    tree = STRtree(geometries)
                    if file_sha256(label_file) != label_hash:
                        raise ValueError("Reference bytes changed during scan.")
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    ijson.JSONError,
                ) as exc:
                    reports.append(
                        {
                            **common,
                            "preparation_status": "excluded_unusable_reference",
                            "reason": str(exc),
                            "statistics": {
                                "planned_chips": len(s["windows"]),
                                "chips": 0,
                                "excluded_reference_chips": len(s["windows"]),
                            },
                        }
                    )
                    print(
                        f"Excluded {s['region']} / {s['scene_id']}: {exc}",
                        flush=True,
                    )
                    continue
                suspect_tree = STRtree(envelopes) if envelopes else None
                stats = Counter(planned_chips=len(s["windows"]))
                for k, coords in enumerate(s["windows"]):
                    window = Window(*coords)
                    rgb = ds.read([1, 2, 3], window=window, masked=True)
                    valid = ~np.ma.getmaskarray(rgb).any(axis=0)
                    t = ds.window_transform(window)
                    ids, overlap, candidates, suspect_pixels = raster_reference(
                        geometries,
                        tree,
                        t,
                        valid.shape,
                        valid,
                        suspect_tree=suspect_tree,
                        return_audit=True,
                    )
                    stats[
                        "suspect_reference_pixels_in_planned_chips"
                    ] += suspect_pixels
                    if not (ids >= 0).any():
                        stats["fully_unknown_chips"] += 1
                        continue
                    # Dataset contract: nonnegative instance IDs; semantic
                    # nodata masks unknown pixels for evaluation.
                    semantic = np.where(ids < 0, 255, ids > 0).astype(np.uint8)
                    instances = np.maximum(ids, 0).astype(np.int32)
                    stem = f"oc-{index:03d}-{k:03d}"
                    profile = dict(
                        driver="GTiff",
                        width=valid.shape[1],
                        height=valid.shape[0],
                        crs=ds.crs,
                        transform=t,
                        compress="deflate",
                    )
                    row = {
                        "id": stem,
                        "region": s["region"],
                        "group": s["conservative_group"],
                        "scene_id": s["scene_id"],
                        "coordinate_space": "georeferenced",
                        "source_window": coords,
                        "source_image_url": image,
                        "source_labels_sha256": label_hash,
                        "image_metadata_sha256": s["image_metadata_sha256"],
                        "foreground_pixels": int((ids > 0).sum()),
                        "unknown_pixels": int((ids < 0).sum()),
                        "overlap_pixels": overlap,
                        "suspect_reference_pixels": suspect_pixels,
                        "candidate_polygons": candidates,
                    }
                    for name, values, nodata in (
                        ("image", rgb.filled(0), None),
                        ("labels", semantic[None], 255),
                        ("instances", instances[None], None),
                    ):
                        path = stage / f"{stem}-{name}.tif"
                        write_raster(
                            path,
                            values,
                            profile,
                            nodata,
                            valid=valid if name == "image" else None,
                        )
                        row[name] = path.name
                        row[name + "_sha256"] = file_sha256(path)
                    samples.append(row)
                    stats["chips"] += 1
                    stats["unknown_pixels"] += row["unknown_pixels"]
                    stats["foreground_pixels"] += row["foreground_pixels"]
                    stats["overlap_pixels"] += overlap
                reports.append(
                    {
                        **common,
                        **reference_audit,
                        "preparation_status": "prepared"
                        if stats["chips"]
                        else "excluded_all_unknown",
                        "statistics": dict(stats),
                    }
                )
                print(
                    f"Prepared {s['region']} / {s['scene_id']}: {stats['chips']} chips; "
                    f"{reference_audit['quarantined_reference_features']} suspect reference features quarantined",
                    flush=True,
                )
        report = seal(
            {
                "schema": "geofathom-open-cities-candidates-1",
                "plan_sha256": p["sha256"],
                "qualified_holdout": False,
                "samples": samples,
                "scene_reports": reports,
                "reference_max_bytes": max_label_bytes,
                "reference_parser": "incremental_feature_stream",
                "planned_chips": sum(len(s["windows"]) for s in p["scenes"]),
                "retained_chips": len(samples),
                "preparation_passed": bool(samples),
                "excluded_scenes": sum(
                    r["preparation_status"] != "prepared" for r in reports
                ),
                "quarantined_reference_features": sum(
                    r.get("quarantined_reference_features", 0) for r in reports
                ),
                "region_counts": dict(Counter(r["region"] for r in samples)),
                "source_groups": len({r["group"] for r in samples}),
                "limitations": [
                    "Reference completeness and temporal alignment unverified.",
                    "City groups are conservative, not independently certified.",
                    "Source COG bytes not fully downloaded; only metadata and local chip bytes bound.",
                    "Cached label snapshots bind local bytes, not remote asset immutability.",
                    "Reference overlap, invalid imagery and padded suspect geometry envelopes masked as unknown.",
                    "Unlocatable or otherwise unusable reference scenes excluded without replacement.",
                    "No accuracy evaluation or test split assignment performed.",
                ],
            }
        )
        (stage / "candidate.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(output)
    print(
        json.dumps(
            {
                "samples": len(samples),
                "region_counts": report["region_counts"],
                "source_groups": report["source_groups"],
                "qualified_holdout": False,
                "planned_chips": report["planned_chips"],
                "excluded_scenes": report["excluded_scenes"],
                "quarantined_reference_features": report[
                    "quarantined_reference_features"
                ],
                "preparation_passed": report["preparation_passed"],
                "report": str(output / "candidate.json"),
            },
            indent=2,
        )
    )
    return report


def latest(root):
    entries = list(Path(root).glob("inventory-*.json"))
    if not entries:
        raise ValueError("Run building_open_cities.py first.")
    return max(entries, key=lambda x: (x.stat().st_mtime, x.name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare"))
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--chips-per-scene", type=int, default=8)
    parser.add_argument("--all-scenes", action="store_true")
    parser.add_argument(
        "--label-max-mib", type=int, default=DEFAULT_LABEL_BYTES // 1024**2
    )
    parser.add_argument("--reference-cache", type=Path)
    a = parser.parse_args()
    root = Path("data/open-cities")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    if a.action == "plan":
        report = plan(
            a.inventory or latest(root),
            size=a.size,
            count=a.chips_per_scene,
            all_scenes=a.all_scenes,
        )
        output = a.output or root / ("plan-" + stamp + ".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(
            json.dumps(
                {
                    "scenes": len(report["scenes"]),
                    "chips": sum(len(s["windows"]) for s in report["scenes"]),
                    "qualified_holdout": False,
                    "plan": str(output),
                },
                indent=2,
            )
        )
    else:
        if not a.plan:
            parser.error("prepare requires the frozen --plan path")
        report = materialize(
            a.plan,
            a.output or root / ("candidate-" + stamp),
            cache=a.reference_cache,
            max_label_bytes=a.label_max_mib * 1024**2,
        )
        raise SystemExit(0 if report["preparation_passed"] else 1)
