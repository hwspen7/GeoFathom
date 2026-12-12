"""Build a fresh urban 20m2 development dataset from reviewed public service metadata.

No model predictions are used during sampling. Original train/test files are
copied only to satisfy the frozen dataset contract; this workflow never scores
them. No public-service data is qualified as an independent test set.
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
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.enums import MergeAlg
from scipy import ndimage as ndi
from pyproj import Transformer
from shapely.geometry import shape, box, mapping
from shapely.ops import transform as transform_geometry
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, load_dataset, freeze_dataset
from geospatial_vision.building_study_cache import sealed, read_sealed
from tooling.building_urban_audit import ground_sampling
from tooling.building_urban20_sources import SITES, IMAGERY, LABELS, IMAGERY_INFO, LABEL_INFO
from geospatial_vision.building_urban_metrics import URBAN20_BINS, area_bins
from geospatial_vision.building_urban_fusion import topology

LIMIT = 32 * 1024**2
TRANSFORM = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)


def fetch(url, params=None, limit=LIMIT):
    if params:
        url += "?" + urlencode(params)
    for attempt in range(3):
        try:
            with urlopen(
                Request(
                    url,
                    headers={"User-Agent": "GeoFathom-urban-development/1.0"},
                ),
                timeout=60,
            ) as r:
                data = r.read(limit + 1)
            if not data or len(data) > limit:
                raise ValueError("Remote response exceeds budget or is empty.")
            return data
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise ValueError("Unreachable download state.")


def request_json(url, params=None):
    value = json.loads(fetch(url, params))
    if (
        not isinstance(value, dict)
        or "error" in value
        or value.get("exceededTransferLimit")
    ):
        raise ValueError(
            "Incomplete or failed service response: "
            + str(value.get("error", "transfer limit"))
        )
    return value


def source_metadata():
    imagery = request_json(IMAGERY, {"f": "json"})
    labels = request_json(LABELS, {"f": "json"})
    tile = imagery["tileInfo"]
    if (
        tile["rows"] != 256
        or tile["cols"] != 256
        or tile["spatialReference"].get(
            "latestWkid", tile["spatialReference"].get("wkid")
        )
        not in (3857, 102100)
        or not imagery.get("exportTilesAllowed")
        or labels["geometryType"] != "esriGeometryPolygon"
        or labels["objectIdField"] != "OBJECTID"
    ):
        raise ValueError("Official imagery/label service contract changed.")
    edit = labels.get("editingInfo", {}).get("lastEditDate")
    if edit is None:
        raise ValueError("Building layer must expose a version/edit date.")
    resolutions = {
        int(x["level"]): float(x["resolution"]) for x in tile["lods"]
    }
    if any(
        z not in resolutions
        or not math.isfinite(resolutions[z])
        or resolutions[z] <= 0
        for z in (17, 18, 19, 20)
    ):
        raise ValueError("Official tile resolution unavailable.")
    return {
        "imagery_url": IMAGERY,
        "labels_url": LABELS,
        "imagery_item": imagery.get("serviceItemId"),
        "label_item": labels.get("serviceItemId"),
        "label_last_edit_date": edit,
        "origin": [float(tile["origin"]["x"]), float(tile["origin"]["y"])],
        "resolutions": {str(z): resolutions[z] for z in (17, 18, 19, 20)},
        "imagery_info": IMAGERY_INFO,
        "label_info": LABEL_INFO,
    }


def window_for(site, metadata):
    name, region, kind, lon, lat, z, size = site
    if size not in (1024, 2048) or z not in (17, 18, 19, 20):
        raise ValueError("Unsupported urban chip plan.")
    res = metadata["resolutions"][str(z)]
    ox, oy = metadata["origin"]
    x, y = TRANSFORM.transform(lon, lat, errcheck=True)
    n = size // 256
    col = math.floor((x - ox) / (res * 256)) - n // 2
    row = math.floor((oy - y) / (res * 256)) - n // 2
    t = from_origin(ox + col * 256 * res, oy - row * 256 * res, res, res)
    bounds = list(rasterio.transform.array_bounds(size, size, t))
    return {
        "id": name,
        "region": region,
        "intended_scene": kind,
        "center": [lon, lat],
        "lod": z,
        "size": size,
        "tile_row": row,
        "tile_col": col,
        "tiles_per_side": n,
        "bounds": bounds,
        "transform": list(t)[:6],
    }


def nonoverlap(windows):
    for i, a in enumerate(windows):
        for b in windows[i + 1 :]:
            x0, y0, x1, y1 = a["bounds"]
            u0, v0, u1, v1 = b["bounds"]
            if (
                min(x1, u1) - max(x0, u0) > 1e-5
                and min(y1, v1) - max(y0, v0) > 1e-5
            ):
                raise ValueError(
                    "Overlapping planned urban windows: "
                    + a["id"]
                    + " / "
                    + b["id"]
                )


def cache_tile(root, z, row, col):
    folder = root / f"{z}-{row}-{col}"
    if folder.exists():
        r = read_sealed(folder / "receipt.json")
        if (
            r["tile"] != [z, row, col]
            or file_sha256(folder / "tile") != r["bytes_sha256"]
        ):
            raise ValueError("Cached urban imagery bytes differ.")
        data = (folder / "tile").read_bytes()
    else:
        data = fetch(f"{IMAGERY}/tile/{z}/{row}/{col}", limit=2 * 1024**2)
        # Validate before publishing to the cache.
        decode_tile(data)
        with TemporaryDirectory(prefix=".tile-", dir=root) as temp:
            stage = Path(temp) / "tile"
            stage.mkdir()
            (stage / "tile").write_bytes(data)
            r = sealed(
                {
                    "tile": [z, row, col],
                    "bytes_sha256": file_sha256(stage / "tile"),
                }
            )
            (stage / "receipt.json").write_text(json.dumps(r), encoding="utf-8")
            stage.replace(folder)
        time.sleep(0.08)
    return decode_tile(data), r["bytes_sha256"]


def decode_tile(data):
    with Image.open(BytesIO(data)) as src:
        if src.size != (256, 256) or src.format not in ("JPEG", "PNG"):
            raise ValueError("Unexpected imagery tile response.")
        values = np.asarray(src.convert("RGBA"))
    rgb = values[:, :, :3]
    valid = values[:, :, 3] == 255
    if not valid.any() or not np.any(rgb[valid] != rgb[valid][0]):
        raise ValueError(
            "Blank or placeholder imagery tile; cannot create observed background."
        )
    return rgb, valid


def download_image(w, cache):
    size = w["size"]
    n = w["tiles_per_side"]
    rgb = np.zeros((size, size, 3), np.uint8)
    valid = np.zeros((size, size), bool)
    hashes = {}
    for i in range(n):
        for j in range(n):
            row = w["tile_row"] + i
            col = w["tile_col"] + j
            z = w["lod"]
            (image, v), digest = cache_tile(cache, z, row, col)
            rgb[i * 256 : (i + 1) * 256, j * 256 : (j + 1) * 256] = image
            valid[i * 256 : (i + 1) * 256, j * 256 : (j + 1) * 256] = v
            hashes[f"{z}/{row}/{col}"] = digest
    rgb[~valid] = 0
    return rgb, valid, hashes


def query_ids(bounds):
    q = {
        "f": "json",
        "where": "1=1",
        "geometry": ",".join(map(str, bounds)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 3857,
        "spatialRel": "esriSpatialRelIntersects",
        "returnIdsOnly": "true",
    }
    value = request_json(LABELS + "/query", q)
    if value.get("objectIdFieldName") != "OBJECTID" or not isinstance(
        value.get("objectIds"), list
    ):
        raise ValueError("Unexpected complete label ID query.")
    ids = value["objectIds"]
    if (
        len(ids) != len(set(ids))
        or len(ids) > 20000
        or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise ValueError("Invalid building feature inventory.")
    return sorted(ids)


def download_features(bounds):
    ids = query_ids(bounds)
    features = {}
    for start in range(0, len(ids), 80):
        batch = ids[start : start + 80]
        result = request_json(
            LABELS + "/query",
            {
                "f": "geojson",
                "objectIds": ",".join(map(str, batch)),
                "outFields": "OBJECTID,STRUCT_ID,SOURCETYPE,SOURCEDATE,SOURCEDATA",
                "returnGeometry": "true",
                "outSR": 4326,
            },
        )
        if result.get("type") != "FeatureCollection":
            raise ValueError("Expected GeoJSON feature collection.")
        for f in result["features"]:
            key = f["properties"]["OBJECTID"]
            if key not in batch or key in features:
                raise ValueError("Missing/duplicate label query identity.")
            features[key] = f
        if set(batch) - set(features):
            raise ValueError("Incomplete label query batch.")
        time.sleep(0.1)
    if query_ids(bounds) != ids:
        raise ValueError("Building inventory changed during acquisition.")
    return {"type": "FeatureCollection", "features": [features[i] for i in ids]}


def labels_from_features(features, valid, t):
    """Rasterize exact polygon IDs. Mark overlaps and invalid envelopes unknown."""
    valid = valid.copy()
    size = valid.shape
    bounds = box(*rasterio.transform.array_bounds(*size, t))
    shapes = []
    suspect = []
    source_types = Counter()
    source_dates = Counter()
    source_ids = []
    for f in features["features"]:
        g = shape(f["geometry"])
        if g.is_empty or not np.isfinite(g.bounds).all():
            raise ValueError("Unlocatable reference geometry.")
        g = transform_geometry(TRANSFORM.transform, g)
        if g.is_empty or not np.isfinite(g.bounds).all():
            raise ValueError("Unlocatable transformed reference geometry.")
        if g.geom_type not in ("Polygon", "MultiPolygon") or not g.is_valid:
            area = box(*g.bounds).buffer(abs(t.a) * 2).intersection(bounds)
            if not area.is_empty:
                suspect.append(mapping(area))
            continue
        if not g.intersects(bounds):
            continue
        index = len(source_ids) + 1
        shapes.append((mapping(g), index))
        source_ids.append(f["properties"]["OBJECTID"])
        source_types[str(f["properties"].get("SOURCETYPE"))] += 1
        source_dates[str(f["properties"].get("SOURCEDATE"))] += 1

    def burn(items, dtype, **kw):
        return (
            rasterize(
                items, out_shape=size, transform=t, fill=0, dtype=dtype, **kw
            )
            if items
            else np.zeros(size, dtype)
        )

    ids = burn(shapes, "int32")
    count = burn([(g, 1) for g, _ in shapes], "uint16", merge_alg=MergeAlg.add)
    quarantine = burn([(g, 1) for g in suspect], "uint8", all_touched=True) > 0
    eligible = valid & (count <= 1) & ~quarantine
    ids[~eligible] = 0
    return (
        ids,
        eligible,
        {
            "features_returned": len(features["features"]),
            "rasterized_features": len(shapes),
            "quarantined_features": len(suspect),
            "overlap_pixels": int((count > 1).sum()),
            "unknown_pixels": int((~eligible).sum()),
            "source_types": dict(source_types),
            "source_dates": dict(source_dates),
            "native_id_to_source_objectid": source_ids,
        },
    )


def inventory(ids, eligible, gsd, *, core_area_m2=20):
    ref, n = np.unique(ids[ids > 0], return_counts=True)
    edge = eligible & ~ndi.binary_erosion(eligible, border_value=0)
    clipped = np.unique(ids[edge])
    complete = ~np.isin(ref, clipped)
    area = n * gsd[0] * gsd[1]
    bins = {}
    for name, lo, hi in area_bins(core_area_m2):
        match = (area >= lo) & (area < hi)
        bins[name] = {
            "visible": int(match.sum()),
            "complete": int((match & complete).sum()),
        }
    windows = ndi.find_objects(ids)
    courtyards = 0
    large_courtyards = 0
    for j in ref[complete]:
        m = ids[windows[j - 1]] == j
        if topology(m)[1]:
            courtyards += 1
            if m.sum() * gsd[0] * gsd[1] >= core_area_m2:
                large_courtyards += 1
    return {
        "area_bins": bins,
        "core_complete": int(((area >= core_area_m2) & complete).sum()),
        "reference_ids": len(ref),
        "complete_ids": int(complete.sum()),
        "complete_courtyard_buildings": courtyards,
        "core_complete_courtyard_buildings": large_courtyards,
        "foreground_fraction": float((ids > 0).sum() / max(1, eligible.sum())),
        "known_pixels": int(eligible.sum()),
    }


def review_sheet(rgb, ids, eligible, path):
    # Side-by-side rather than labels covering the only image.
    edge = (ids > 0) & ~ndi.binary_erosion(ids > 0)
    # Include internal boundaries between neighboring IDs.
    edge[:-1] |= (ids[:-1] > 0) & (ids[:-1] != ids[1:])
    edge[:, :-1] |= (ids[:, :-1] > 0) & (ids[:, :-1] != ids[:, 1:])
    overlay = rgb.copy()
    overlay[edge] = [0, 255, 100]
    overlay[~eligible] = [255, 60, 60]
    canvas = Image.new("RGB", (1600, 800))
    for i, data in enumerate((rgb, overlay)):
        im = Image.fromarray(data)
        im.thumbnail((800, 800))
        canvas.paste(im, (i * 800, 0))
    canvas.save(path, quality=91)


def build_site(w, stage, cache, *, core_area_m2=20):
    from rasterio.transform import Affine

    t = Affine(*w["transform"])
    size = w["size"]
    rgb, valid, tile_hashes = download_image(w, cache)
    features = download_features(w["bounds"])
    (stage / "features.geojson").write_text(
        json.dumps(features, allow_nan=False), encoding="utf-8"
    )
    ids, eligible, stats = labels_from_features(features, valid, t)
    profile = dict(
        driver="GTiff",
        width=size,
        height=size,
        crs="EPSG:3857",
        transform=t,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            stage / "image.tif", "w", **profile, count=3, dtype="uint8"
        ) as dst:
            dst.write(np.moveaxis(rgb, -1, 0))
            dst.write_mask(valid.astype(np.uint8) * 255)
        with rasterio.open(
            stage / "labels.tif",
            "w",
            **profile,
            count=1,
            dtype="uint8",
            nodata=255,
        ) as dst:
            dst.write(np.where(eligible, ids > 0, 255).astype(np.uint8), 1)
        with rasterio.open(
            stage / "instances.tif", "w", **profile, count=1, dtype="int32"
        ) as dst:
            dst.write(ids, 1)
    with rasterio.open(stage / "image.tif") as src:
        gsd = ground_sampling(src)
    stats.update(inventory(ids, eligible, gsd, core_area_m2=core_area_m2))
    stats["gsd_m"] = list(gsd)
    review_sheet(rgb, ids, eligible, stage / "review.jpg")
    return {
        "window": w,
        "tile_hashes": tile_hashes,
        "stats": stats,
        "files": {p.name: file_sha256(p) for p in stage.iterdir()},
    }


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def verify_site(path, plan_sha, w):
    r = read_sealed(path / "receipt.json")
    if (
        r["plan_sha256"] != plan_sha
        or r["window"] != w
        or set(r["files"])
        != {
            "image.tif",
            "labels.tif",
            "instances.tif",
            "features.geojson",
            "review.jpg",
        }
        or any(file_sha256(path / k) != v for k, v in r["files"].items())
    ):
        raise ValueError("Prepared urban sample identity differs: " + w["id"])
    return r


def screening(receipts):
    bins = {
        n: sum(r["stats"]["area_bins"][n]["complete"] for r in receipts)
        for n, _, _ in URBAN20_BINS
    }
    regions = Counter()
    kinds = Counter()
    for r in receipts:
        regions[r["window"]["region"]] += r["stats"]["core_complete"]
        kinds[r["window"]["intended_scene"]] += 1
    courtyards = sum(
        r["stats"]["core_complete_courtyard_buildings"] for r in receipts
    )
    checks = {
        "five_metro_areas": len(regions) >= 5,
        "at_least_1000_complete_core_objects": sum(regions.values()) >= 1000,
        "at_least_50_core_per_metro": all(n >= 50 for n in regions.values()),
        "at_least_60_complete_ge500": sum(
            bins[n] for n in ("500_2000", "2000_10000", "over10000")
        )
        >= 60,
        "at_least_20_complete_ge2000": bins["2000_10000"] + bins["over10000"]
        >= 20,
        "at_least_4_complete_ge10000": bins["over10000"] >= 4,
        "at_least_8_core_courtyard_buildings": courtyards >= 8,
        "all_scene_intentions": set(kinds)
        == {
            "commercial",
            "campus",
            "residential",
            "industrial",
            "public",
            "background",
        },
    }
    return {
        "complete_area_bins": bins,
        "complete_core_by_region": dict(regions),
        "intended_scene_counts": dict(kinds),
        "complete_core_courtyard_buildings": courtyards,
        "checks": checks,
        "coverage_screen_passed": all(checks.values()),
    }


def prepare(
    a, *, sites_spec=SITES, screen=screening, extra_plan=None, core_area_m2=20
):
    area_bins(core_area_m2)
    if not a.authorized:
        raise ValueError("Review source usage conditions before --authorized.")
    old = load_dataset(a.development)
    if a.output.exists():
        ds = load_dataset(a.output / "dataset.json")
        r = read_sealed(a.output / "coverage.json")
        frozen = read_sealed(a.output / "plan.json")
        if (
            frozen["old_dataset"] != old["fingerprint"]
            or frozen.get("extra_plan") != extra_plan
            or r["plan_sha256"] != frozen["sha256"]
            or r["dataset_fingerprint"] != ds["fingerprint"]
            or ds["definition"]["provenance"]["core_area_m2"] != core_area_m2
        ):
            raise ValueError("Completed urban dataset identity differs.")
        expected = [window_for(site, frozen["sources"]) for site in sites_spec]
        if frozen["windows"] != expected:
            raise ValueError("Completed urban scene plan differs.")
        for w in expected:
            receipt = verify_site(
                a.output / "sites" / w["id"], frozen["sha256"], w
            )
            if (
                ds["definition"]["provenance"]["scene_receipts"][w["id"]]
                != receipt["sha256"]
            ):
                raise ValueError("Completed urban scene receipt differs.")
        print(
            json.dumps(
                {
                    "dataset": str(a.output / "dataset.json"),
                    "coverage": str(a.output / "coverage.json"),
                    "coverage_screen_passed": r["coverage_screen_passed"],
                    "reused": True,
                },
                indent=2,
            )
        )
        return
    metadata = source_metadata()
    windows = [window_for(site, metadata) for site in sites_spec]
    nonoverlap(windows)
    plan = sealed(
        {
            "core_area_m2": core_area_m2,
            "extra_plan": extra_plan,
            "schema": "geofathom-urban20-source-plan-1",
            "old_dataset": old["fingerprint"],
            "sources": metadata,
            "windows": windows,
            "selection": "fixed manually targeted urban scene windows; no prediction-based filtering",
            "code_sha256": canonical_sha(
                {
                    name: file_sha256(ROOT / name)
                    for name in (
                        "tooling/building_extraction/building_urban20_data.py",
                        "tooling/building_extraction/building_urban20_sources.py",
                        "geospatial_vision/evaluation/building_urban_metrics.py",
                        "geospatial_vision/pipelines/building_urban_fusion.py",
                    )
                }
            ),
        }
    )
    work = a.output.with_name(a.output.name + ".work")
    work.mkdir(parents=True, exist_ok=True)
    path = work / "plan.json"
    if path.exists():
        if read_sealed(path) != plan:
            raise ValueError(
                "Source metadata or plan changed; choose a fresh output snapshot."
            )
    else:
        write(path, plan)
    cache = work / "tiles"
    cache.mkdir(exist_ok=True)
    sites = work / "sites"
    sites.mkdir(exist_ok=True)
    receipts = []
    for i, w in enumerate(windows):
        dest = sites / w["id"]
        if not dest.exists():
            print(
                f"Acquire urban scene {i+1}/{len(windows)}: {w['id']}",
                flush=True,
            )
            with TemporaryDirectory(prefix=".site-", dir=sites) as temp:
                stage = Path(temp) / "result"
                stage.mkdir()
                r = sealed(
                    {
                        "plan_sha256": plan["sha256"],
                        **build_site(
                            w, stage, cache, core_area_m2=core_area_m2
                        ),
                    }
                )
                write(stage / "receipt.json", r)
                stage.replace(dest)
        receipts.append(verify_site(dest, plan["sha256"], w))
        print(
            f"Verified {w['id']}: {receipts[-1]['stats']['core_complete']} complete core references",
            flush=True,
        )
    if source_metadata() != metadata:
        raise ValueError("Public source metadata changed during acquisition.")
    coverage = screen(receipts)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".urban20-", dir=a.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        rows = []
        for i, row in enumerate(
            r for r in old["samples"] if r["split"] != "validation"
        ):
            new = {k: v for k, v in row.items() if k != "paths"}
            for key, p in row["paths"].items():
                dest = stage / f"legacy-{i:04d}-{key}.tif"
                shutil.copyfile(p, dest)
                if file_sha256(dest) != row[key + "_sha256"]:
                    raise ValueError("Legacy split bytes changed.")
                new[key] = dest.name
            rows.append(new)
        for r in receipts:
            w = r["window"]
            name = w["id"]
            source = sites / name
            dest = stage / "sites" / name
            shutil.copytree(source, dest)
            new = {
                "id": "massgis2025-" + name,
                "region": "massgis-" + w["region"],
                "group": "massgis-" + w["region"],
                "split": "validation",
                "coordinate_space": "georeferenced",
                "intended_scene": w["intended_scene"],
                "source": "MassGIS 2025 rendered orthophoto tile service",
                "source_receipt_sha256": r["sha256"],
                "reference_status": "public_roofprint_development_unreviewed",
            }
            for k in ("image", "labels", "instances"):
                new[k] = f"sites/{name}/{k}.tif"
                new[k + "_sha256"] = r["files"][k + ".tif"]
            rows.append(new)
        p = freeze_dataset(
            stage,
            rows,
            provenance={
                "development_only": True,
                "qualified_holdout": False,
                "replaces_validation_of": old["fingerprint"],
                "source_plan_sha256": plan["sha256"],
                "core_area_m2": core_area_m2,
                "training_overlap_review": "unknown",
                "reference_status": "public roofprints, mixed vintages and AI-assisted updates; operator visual review required",
                "source_metadata": metadata,
                "scene_receipts": {
                    r["window"]["id"]: r["sha256"] for r in receipts
                },
                "coverage_screen_passed": coverage["coverage_screen_passed"],
            },
        )
        ds = load_dataset(p)
        result = sealed(
            {
                "core_area_m2": core_area_m2,
                "plan_sha256": plan["sha256"],
                "dataset_fingerprint": ds["fingerprint"],
                "counts": ds["counts"],
                "regions": ds["regions"],
                **coverage,
                "sites": [
                    {"window": r["window"], "stats": r["stats"]}
                    for r in receipts
                ],
                "qualification": "development_only",
                "test_predictions_evaluated": False,
                "limitations": [
                    "Intended scene categories are not confirmed land-use labels.",
                    "MassGIS roofprints may differ from footprints and imagery date; AI-assisted updates are not independent manual truth.",
                    "Rendered Web Mercator tile grid is not native 15cm source imagery.",
                    "All fixed windows retained; no label- or prediction-based filtering.",
                ],
            }
        )
        write(stage / "plan.json", plan)
        write(stage / "coverage.json", result)
        stage.replace(a.output)
    print(
        json.dumps(
            {
                "dataset": str(a.output / "dataset.json"),
                "coverage": str(a.output / "coverage.json"),
                **coverage,
                "counts": ds["counts"],
                "qualification": "development_only",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--development",
        type=Path,
        default=ROOT / "data/building-multiregion-development/dataset.json",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/building-urban20-development",
    )
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    a.development = a.development.resolve()
    a.output = a.output.resolve()
    prepare(a)
