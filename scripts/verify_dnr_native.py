"""Verify downloaded Washington DNR archives against a source preview.

This is a diagnostic only: it never approves acquisition dates, vertical datum,
spatial completeness, independent accuracy, or research execution.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

import laspy
import numpy as np
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import shape

MAX_BYTES = 512 * 1024**2
MAX_FILES = 64
MAX_POINTS = 50_000_000
CHUNK = 250_000


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def extract_archive(root, entry, output):
    # The manifest is evidence, not permission to read arbitrary local paths.
    dataset_id = str(entry["dataset_id"])
    if not dataset_id.isascii() or not dataset_id.isdecimal() or len(dataset_id) > 12:
        raise ValueError("Invalid DNR dataset ID.")
    if entry.get("status") != "archive_received":
        raise ValueError("DNR archive was not successfully received.")
    archive = root / ("dataset-" + dataset_id + ".zip")
    if archive.stat().st_size > MAX_BYTES or digest(archive) != entry["sha256"]:
        raise ValueError("Archive size or SHA-256 verification failed.")
    allowed = {".pdf"} if entry["dataset_name"] == "Metadata" else {".las", ".laz"}
    results = []
    with zipfile.ZipFile(archive) as z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        if not entries or len(entries) > MAX_FILES or sum(i.file_size for i in entries) > MAX_BYTES:
            raise ValueError("Archive expansion budget exceeded.")
        if sorted(i.filename for i in entries) != sorted(entry["archive_members"]):
            raise ValueError("Archive member listing differs from receipt.")
        for i in entries:
            p = PurePosixPath(i.filename)
            if (p.is_absolute() or ".." in p.parts or "\\" in i.filename
                    or ":" in i.filename or i.flag_bits & 1
                    or stat.S_ISLNK(i.external_attr >> 16)):
                raise ValueError("Unsafe archive member.")
            if p.suffix.lower() not in allowed:
                continue
            destination = output / (dataset_id + "-" + p.name)
            try:
                with z.open(i) as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
            except Exception:
                # Do not remove an existing output belonging to another run.
                raise
            if destination.stat().st_size != i.file_size:
                raise ValueError("Extracted size mismatch.")
            with destination.open("rb") as stream:
                signature = stream.read(5)
            if p.suffix.lower() == ".pdf" and signature != b"%PDF-":
                raise ValueError("Metadata member is not a PDF.")
            if p.suffix.lower() in {".las", ".laz"} and signature[:4] != b"LASF":
                raise ValueError("Native member is not LAS/LAZ.")
            results.append({"member": i.filename, "path": str(destination),
                            "bytes": i.file_size, "sha256": digest(destination)})
    if not results:
        raise ValueError("Archive lacks the required data type.")
    return {"dataset_id": dataset_id, "dataset_name": entry["dataset_name"],
            "archive": str(archive), "archive_sha256": entry["sha256"],
            "members": results}


def axes(crs):
    return [{"name": a.name, "unit": a.unit_name,
             "unit_conversion_factor": a.unit_conversion_factor} for a in crs.axis_info]


def diagnostic_interpretations(horizontal, candidates, h, area):
    """Compare explicit coordinate interpretations without authorizing an override."""
    records = []
    for epsg in dict.fromkeys(candidates):
        candidate = CRS.from_epsg(epsg)
        if not candidate.is_projected:
            raise ValueError("Diagnostic CRS must be projected.")
        if candidate.equals(horizontal):
            continue
        transformer = Transformer.from_crs(candidate, 4326, always_xy=True,
                                           allow_ballpark=False)
        inverse = Transformer.from_crs(4326, candidate, always_xy=True,
                                       allow_ballpark=False)
        bounds = transformer.transform_bounds(
            float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]),
            float(h.maxs[1]), densify_pts=21, errcheck=True)
        center = transformer.transform(float((h.mins[0] + h.maxs[0]) / 2),
                                       float((h.mins[1] + h.maxs[1]) / 2),
                                       errcheck=True)
        aoi_bounds = inverse.transform_bounds(*area.bounds, densify_pts=21,
                                               errcheck=True)
        records.append((transformer, {
            "epsg": epsg, "name": candidate.name, "axes": axes(candidate),
            "transformed_tile_bbox": list(bounds), "transformed_tile_center": list(center),
            "aoi_bbox_in_candidate_crs": list(aoi_bounds),
            "aoi_point_count": 0, "aoi_class_2_ground_count": 0,
            "aoi_classification_counts": Counter(),
            "aoi_native_z_min": None, "aoi_native_z_max": None,
            "coordinate_interpretation_only": True, "execution_authorized": False,
        }))
    return records


def count_interpretation(points, area, transformer, record, x, y, z, classification):
    # The actual original polygon is tested under each explicit interpretation.
    # No points are removed from the source and no alternative CRS is adopted.
    lon, lat = transformer.transform(x, y, errcheck=True)
    inside = shapely.intersects_xy(area, lon, lat)
    count = int(np.count_nonzero(inside))
    record["aoi_point_count"] += count
    if count:
        ids, counts = np.unique(classification[inside], return_counts=True)
        record["aoi_classification_counts"].update(
            {int(k): int(v) for k, v in zip(ids, counts)})
        record["aoi_class_2_ground_count"] += int(np.count_nonzero(classification[inside] == 2))
        low, high = float(z[inside].min()), float(z[inside].max())
        previous_low, previous_high = record["aoi_native_z_min"], record["aoi_native_z_max"]
        record["aoi_native_z_min"] = low if previous_low is None else min(low, previous_low)
        record["aoi_native_z_max"] = high if previous_high is None else max(high, previous_high)


def inspect_tile(path, area, diagnostic_crs=()):
    with laspy.open(path) as reader:
        h = reader.header
        if not 0 < h.point_count <= MAX_POINTS:
            raise ValueError("Native point count outside diagnostic budget.")
        crs = h.parse_crs()
        if crs is None:
            raise ValueError("Embedded CRS missing; authoritative metadata required.")
        components = crs.sub_crs_list if crs.is_compound else [crs]
        horizontal = next((c for c in components if c.is_projected or c.is_geographic), None)
        vertical = next((c for c in components if c.is_vertical), None)
        if horizontal is None:
            raise ValueError("Horizontal CRS not resolved.")
        horizontal = horizontal.to_2d()
        transformer = Transformer.from_crs(horizontal, 4326, always_xy=True, allow_ballpark=False)
        embedded_bounds = transformer.transform_bounds(
            float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1]),
            densify_pts=21, errcheck=True)
        alternatives = diagnostic_interpretations(horizontal, diagnostic_crs, h, area)
        total = selected = 0
        classes, all_classes = Counter(), Counter()
        z_min = z_max = None
        for points in reader.chunk_iterator(CHUNK):
            total += len(points)
            if total > MAX_POINTS:
                raise ValueError("Decoded point budget exceeded.")
            x, y, z = (np.asarray(getattr(points, k)) for k in ("x", "y", "z"))
            if not all(np.isfinite(v).all() for v in (x, y, z)):
                raise ValueError("Non-finite native coordinates.")
            classification = np.asarray(points.classification)
            ids, counts = np.unique(classification, return_counts=True)
            all_classes.update({int(k): int(v) for k, v in zip(ids, counts)})
            for candidate_transformer, record in alternatives:
                count_interpretation(points, area, candidate_transformer, record,
                                     x, y, z, classification)
            lon, lat = transformer.transform(x, y, errcheck=True)
            inside = shapely.intersects_xy(area, lon, lat)
            count = int(np.count_nonzero(inside))
            selected += count
            if count:
                ids, counts = np.unique(classification[inside], return_counts=True)
                classes.update({int(k): int(v) for k, v in zip(ids, counts)})
                low, high = float(z[inside].min()), float(z[inside].max())
                z_min = low if z_min is None else min(z_min, low)
                z_max = high if z_max is None else max(z_max, high)
        if total != h.point_count:
            raise ValueError("Decoded point count differs from LAS header.")
        return {
            "path": str(path), "las_version": str(h.version),
            "point_format": int(h.point_format.id), "header_point_count": int(h.point_count),
            "decoded_point_count": total, "scales": h.scales.tolist(),
            "offsets": h.offsets.tolist(), "minimum": h.mins.tolist(),
            "maximum": h.maxs.tolist(), "creation_date_not_acquisition_date": str(h.creation_date),
            "dimensions": list(h.point_format.dimension_names),
            "vlrs": [{"user_id": v.user_id, "record_id": v.record_id,
                      "description": v.description} for v in h.vlrs],
            "embedded_transformed_tile_bbox": list(embedded_bounds),
            "alternative_crs_diagnostics": [record for _, record in alternatives],
            "crs_wkt": crs.to_wkt(), "horizontal_crs": horizontal.name,
            "horizontal_epsg": horizontal.to_epsg(), "horizontal_axes": axes(horizontal),
            "vertical_crs": vertical.name if vertical else None,
            "vertical_epsg": vertical.to_epsg() if vertical else None,
            "vertical_axes": axes(vertical) if vertical else [],
            "vertical_wkt": vertical.to_wkt() if vertical else None,
            "aoi_point_count": selected, "aoi_class_2_ground_count": classes.get(2, 0),
            "aoi_classification_counts": dict(classes), "tile_classification_counts": dict(all_classes),
            "aoi_native_z_min": z_min, "aoi_native_z_max": z_max,
        }


def verify(preview, root, output, diagnostic_crs=()):
    doc = json.loads(preview.read_text(encoding="utf-8-sig"))
    receipt = json.loads((root / "acquisition-summary.json").read_text(encoding="utf-8-sig"))
    if receipt.get("provider") != "washington_dnr":
        raise ValueError("Expected a Washington DNR receipt.")
    context = doc["identity"]["context"]
    area = shape(context["area"])
    if (area.is_empty or not area.is_valid or area.geom_type not in {"Polygon", "MultiPolygon"}
            or not area.area > 0 or not (-180 <= area.bounds[0] < area.bounds[2] <= 180)
            or not (-90 <= area.bounds[1] < area.bounds[3] <= 90)):
        raise ValueError("Invalid original WGS84 AOI.")
    if len(diagnostic_crs) > 4:
        raise ValueError("At most four explicit alternative CRS interpretations are allowed.")
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "geofathom-dnr-native-diagnostic-1",
              "provider": "washington_dnr", "source_preview_sha256": digest(preview),
              "receipt_sha256": digest(root / "acquisition-summary.json"),
              "original_bbox": doc["bbox"], "requested_start": doc["identity"].get("lidar_start"),
              "requested_end": doc["identity"].get("lidar_end"), "archives": [], "tiles": [],
              "thinning_applied": False, "execution_authorized": False,
              "acquisition_dates_verified": False, "vertical_datum_verified": False,
              "spatial_coverage_certified": False, "independent_accuracy_verified": False,
              "diagnostic_crs": list(diagnostic_crs), "crs_override_applied": False}
    try:
        entries = receipt["downloads"]
        if not isinstance(entries, list) or not 1 <= len(entries) <= 8:
            raise ValueError("Unexpected receipt dataset count.")
        if sum((root / ("dataset-" + str(e["dataset_id"]) + ".zip")).stat().st_size
               for e in entries if str(e["dataset_id"]).isascii()
               and str(e["dataset_id"]).isdecimal()) > MAX_BYTES:
            raise ValueError("Combined archive transfer budget exceeded.")
        for entry in entries:
            if entry["dataset_name"] not in {"Metadata", "Point Cloud"}:
                raise ValueError("Unexpected DNR dataset type.")
            archive = extract_archive(root, entry, output)
            report["archives"].append(archive)
            if entry["dataset_name"] == "Point Cloud":
                for member in archive["members"]:
                    report["tiles"].append(inspect_tile(Path(member["path"]), area, diagnostic_crs))
        report["aoi_point_count_before_cross_tile_deduplication"] = sum(
            t["aoi_point_count"] for t in report["tiles"])
        report["aoi_class_2_count_before_cross_tile_deduplication"] = sum(
            t["aoi_class_2_ground_count"] for t in report["tiles"])
        if not report["tiles"] or not report["aoi_point_count_before_cross_tile_deduplication"]:
            matches = sorted({a["epsg"] for t in report["tiles"]
                              for a in t["alternative_crs_diagnostics"]
                              if a["aoi_point_count"] > 0})
            if matches:
                report["status"] = "crs_conflict_unresolved"
                report["candidate_epsg_with_returns"] = matches
                report["error"] = ("Embedded CRS yields no returns; explicit alternative "
                                   "interpretations yield returns. Authoritative tile-level "
                                   "CRS evidence is required before any override.")
                return report
            raise ValueError("No native returns inside the original AOI.")
        if not report["aoi_class_2_count_before_cross_tile_deduplication"]:
            raise ValueError("No classified ground returns inside the AOI.")
        report["status"] = "native_crop_diagnostic_pass"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        (output / "native-verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument("--receipt-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="New directory for extracted members and verification evidence.")
    parser.add_argument("--diagnostic-crs", type=int, action="append", default=[],
                        help="Explicit alternative EPSG for comparison only; repeat up to four times.")
    args = parser.parse_args()
    result = verify(args.preview, args.receipt_dir, args.output, args.diagnostic_crs)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] == "crs_conflict_unresolved":
        print("DNR CRS DIAGNOSTIC: COMPLETE; CRS CONFLICT UNRESOLVED; NOT QUALIFIED")
    else:
        print("DNR NATIVE CROP DIAGNOSTIC: PASS (not research execution approval)")


if __name__ == "__main__":
    main()
