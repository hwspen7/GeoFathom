"""Acquire the same-survey DNR DTM and inspect reference georeferencing.

A reference raster is corroborating evidence only. This diagnostic does not
relabel a point cloud, authorize research, or establish independent accuracy.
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
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import zipfile

import httpx
import rasterio
import laspy
import numpy as np
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import shape

from tooling.verify_dnr_native import digest

BASE = "https://lidarportal.dnr.wa.gov/"
MAX_BYTES = 256 * 1024**2
MAX_EXPANDED = 512 * 1024**2
MAX_SECONDS = 180
HARD_MAX_BYTES = 4 * 1024**3
HARD_MAX_EXPANDED = 8 * 1024**3
HARD_MAX_SECONDS = 1800
MAX_MEMBERS = 512


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_budgets(max_bytes, max_expanded, max_seconds):
    if not 0 < max_bytes <= HARD_MAX_BYTES:
        raise ValueError("Transfer budget must be in (0, 4 GiB].")
    if not 0 < max_expanded <= HARD_MAX_EXPANDED:
        raise ValueError("Expansion budget must be in (0, 8 GiB].")
    if not 0 < max_seconds <= HARD_MAX_SECONDS:
        raise ValueError("Transfer duration must be in (0, 1800 seconds].")


def acquire_reference(
    root,
    output,
    *,
    max_bytes=MAX_BYTES,
    max_expanded=MAX_EXPANDED,
    max_seconds=MAX_SECONDS,
    reference_archive=None,
    reference_source=None,
):
    validate_budgets(max_bytes, max_expanded, max_seconds)
    if (reference_archive is None) != (reference_source is None):
        raise ValueError(
            "Provide both a local reference archive and its provenance description."
        )
    if reference_source is not None and not reference_source.strip():
        raise ValueError("Reference provenance description is empty.")
    geometry = read_json(root / "query-geometry.json")["provider_geometry"]
    receipt = read_json(root / "acquisition-summary.json")
    targets = read_json(root / "target-projects.json")
    results = read_json(root / "aoi-query.json")
    native_ids = {
        str(x["dataset_id"])
        for x in receipt["downloads"]
        if x["dataset_name"] == "Point Cloud"
        and x["status"] == "archive_received"
    }
    matched = [
        p
        for p in targets
        if native_ids.intersection(str(d["ID"]) for d in p["datasets"])
    ]
    if len(matched) != 1:
        raise ValueError(
            "Cannot uniquely associate native receipt with a survey project."
        )
    project = matched[0]
    ids = {str(d["ID"]) for d in project["datasets"] if d["name"] == "DTM"}
    rows = [
        r
        for r in results
        if str(r["dataset_id"]) in ids
        and r["dataset_name"] == "DTM"
        and int(r["files"]) > 0
    ]
    if len(rows) != 1:
        raise ValueError(
            "Expected a unique same-survey DTM dataset intersecting the AOI."
        )
    row = rows[0]
    dataset_id = str(row["dataset_id"])
    if not dataset_id.isascii() or not dataset_id.isdecimal():
        raise ValueError("Invalid DTM dataset ID.")
    estimated_bytes = int(row["bytes"])
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "geofathom-dnr-terrain-reference",
        "project": project["name"],
        "dataset_id": dataset_id,
        "acquisition_receipt_sha256": digest(root / "acquisition-summary.json"),
        "query_geometry": geometry,
        "execution_authorized": False,
        "crs_override_applied": False,
        "independent_accuracy_verified": False,
        "rasters": [],
        "estimated_bytes": estimated_bytes,
        "reference_access": "operator_supplied_archive"
        if reference_archive
        else "dnr_public_download",
        "operator_attested_source": reference_source,
        "reference_survey_association_independently_verified": False,
        "estimated_files": int(row["files"]),
        "budgets": {
            "transfer_bytes": max_bytes,
            "expanded_bytes": max_expanded,
            "transfer_seconds": max_seconds,
        },
    }
    archive = output / "terrain-reference.zip"
    partial = output / "terrain-reference.zip.part"
    try:
        print(
            f"DTM dataset {dataset_id}: {estimated_bytes:,} estimated bytes; "
            f"transfer limit {max_bytes:,} bytes",
            flush=True,
        )
        if estimated_bytes <= 0:
            raise ValueError(
                "Reference DTM catalog has no positive byte estimate."
            )
        if reference_archive is None and estimated_bytes > max_bytes:
            raise ValueError(
                f"Reference DTM estimate {estimated_bytes:,} bytes exceeds "
                f"configured transfer budget {max_bytes:,} bytes."
            )
        free = shutil.disk_usage(output).free
        if free < max_bytes + max_expanded:
            raise ValueError(
                f"Insufficient free disk space: {free:,} bytes; "
                f"configured worst case {max_bytes + max_expanded:,} bytes."
            )
        start = time.monotonic()
        size = 0
        next_progress = 64 * 1024**2
        if reference_archive is not None:
            source = Path(reference_archive)
            if (
                not source.is_file()
                or not 0 < source.stat().st_size <= max_bytes
            ):
                raise ValueError(
                    "Local reference archive missing or outside transfer budget."
                )
            if not zipfile.is_zipfile(source):
                raise ValueError("Local reference archive must be a ZIP.")
            report["operator_archive_sha256"] = digest(source)
            with source.open("rb") as src, partial.open("xb") as dst:
                while True:
                    block = src.read(1024**2)
                    if not block:
                        break
                    size += len(block)
                    if (
                        size > max_bytes
                        or time.monotonic() - start > max_seconds
                    ):
                        raise ValueError(
                            "Local archive copy exceeded configured budget."
                        )
                    dst.write(block)
            if digest(partial) != report["operator_archive_sha256"]:
                raise ValueError("Local archive checksum changed during copy.")
        else:
            with httpx.Client(
                timeout=httpx.Timeout(30.0, connect=10.0),
                follow_redirects=False,
            ) as client:
                request = client.build_request(
                    "GET",
                    BASE + "download",
                    params={
                        "geojson": json.dumps(geometry, separators=(",", ":")),
                        "ids": dataset_id,
                    },
                )
                report["source_url"] = str(request.url)
                with client.stream(
                    "GET", request.url, headers={"Accept-Encoding": "identity"}
                ) as response:
                    report["http_status"] = response.status_code
                    if response.status_code in (401, 403):
                        report["access_state"] = "provider_access_denied"
                        report["retryable"] = False
                        raise ValueError(
                            f"DNR reference download denied (HTTP {response.status_code}); "
                            "use a legitimately obtained same-survey DTM archive or contact the provider."
                        )
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise ValueError(
                            "Expected complete HTTP 200 archive response."
                        )
                    if (
                        response.headers.get(
                            "content-encoding", "identity"
                        ).lower()
                        != "identity"
                    ):
                        raise ValueError(
                            "Unexpected encoded reference response."
                        )
                    length = response.headers.get("content-length")
                    if length is not None:
                        if (
                            not length.isascii()
                            or not length.isdecimal()
                            or len(length) > 12
                        ):
                            raise ValueError(
                                "Invalid reference Content-Length."
                            )
                        if not 0 < int(length) <= max_bytes:
                            raise ValueError(
                                f"Reference Content-Length {length} exceeds transfer budget."
                            )
                    with partial.open("xb") as stream:
                        for block in response.iter_raw(chunk_size=1024**2):
                            size += len(block)
                            if (
                                size > max_bytes
                                or time.monotonic() - start > max_seconds
                            ):
                                raise ValueError(
                                    f"Reference download budget exceeded after {size:,} bytes."
                                )
                            stream.write(block)
                            if size >= next_progress:
                                print(
                                    f"DTM download: {size / 1024**2:.1f} MiB",
                                    flush=True,
                                )
                                next_progress += 64 * 1024**2
                    if not size or (length is not None and size != int(length)):
                        raise ValueError("Incomplete reference download.")
        if not zipfile.is_zipfile(partial):
            raise ValueError("Reference response is not a ZIP archive.")
        partial.replace(archive)
        report["archive_sha256"] = digest(archive)
        report["archive_bytes"] = size
        with zipfile.ZipFile(archive) as z:
            entries = [i for i in z.infolist() if not i.is_dir()]
            expanded = sum(i.file_size for i in entries)
            report["expanded_bytes"] = expanded
            if (
                not entries
                or len(entries) > MAX_MEMBERS
                or expanded > max_expanded
            ):
                raise ValueError(
                    f"Reference archive expansion budget exceeded: "
                    f"{len(entries)} members, {expanded:,} bytes."
                )
            if shutil.disk_usage(output).free < expanded:
                raise ValueError(
                    "Insufficient disk space for reference archive expansion."
                )
            report["archive_members"] = [i.filename for i in entries]
            # Preserve relative paths for raster formats that use sidecar files.
            allowed = {
                ".tif",
                ".tiff",
                ".img",
                ".hdr",
                ".adf",
                ".prj",
                ".tfw",
                ".aux",
                ".xml",
                ".ovr",
            }
            extraction = output / "rasters"
            extraction.mkdir()
            for i in entries:
                p = PurePosixPath(i.filename)
                if (
                    p.is_absolute()
                    or ".." in p.parts
                    or "\\" in i.filename
                    or ":" in i.filename
                    or i.flag_bits & 1
                    or stat.S_ISLNK(i.external_attr >> 16)
                ):
                    raise ValueError("Unsafe reference archive member.")
                if p.suffix.lower() not in allowed:
                    continue
                destination = extraction.joinpath(*p.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
            paths = [
                p
                for p in extraction.rglob("*")
                if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".img"}
            ]
            paths.extend(p.parent for p in extraction.rglob("hdr.adf"))
            for path in sorted(set(paths)):
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                    with rasterio.open(path) as ds:
                        record = {
                            "path": str(path),
                            "driver": ds.driver,
                            "width": ds.width,
                            "height": ds.height,
                            "bounds": list(ds.bounds),
                            "resolution": list(ds.res),
                            "crs_wkt": ds.crs.to_wkt() if ds.crs else None,
                            "epsg": ds.crs.to_epsg() if ds.crs else None,
                            "band_units": list(ds.units),
                            "nodata": str(ds.nodata),
                            "dtypes": list(ds.dtypes),
                            "tags": ds.tags(),
                        }
                        if path.is_file():
                            record["sha256"] = digest(path)
                        report["rasters"].append(record)
        if not report["rasters"] or not all(
            r["crs_wkt"] for r in report["rasters"]
        ):
            raise ValueError(
                "No georeferenced reference terrain raster was verified."
            )
        report["status"] = "reference_metadata_received"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        partial.unlink(missing_ok=True)
        (output / "terrain-reference.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
    return report


def compare_ground(root, preview, report, candidates):
    """Compare exactly the same ground points under all candidate interpretations.

    Restrict comparisons to common valid points and use raw elevation residuals
    under explicitly labeled unit hypotheses. Never choose or apply a CRS.
    """
    if not 2 <= len(candidates) <= 4 or len(set(candidates)) != len(candidates):
        raise ValueError("Provide two to four distinct candidate EPSG codes.")
    doc = read_json(preview)
    area = shape(doc["identity"]["context"]["area"])
    diagnostic = read_json(
        root / "crs-diagnostics" / "native-verification.json"
    )
    if diagnostic["source_preview_sha256"] != digest(preview):
        raise ValueError("CRS diagnostic does not match source preview.")
    if diagnostic["receipt_sha256"] != digest(
        root / "acquisition-summary.json"
    ):
        raise ValueError("CRS diagnostic does not match acquisition receipt.")
    candidates = [CRS.from_epsg(code) for code in candidates]
    if any(not c.is_projected for c in candidates):
        raise ValueError("Expected projected candidate CRSs.")
    transforms = [
        Transformer.from_crs(c, 4326, always_xy=True, allow_ballpark=False)
        for c in candidates
    ]
    all_ground = []
    count = 0
    for archive in diagnostic["archives"]:
        if archive["dataset_name"] != "Point Cloud":
            continue
        for member in archive["members"]:
            path = root / "crs-diagnostics" / Path(member["path"]).name
            if (
                path.suffix.lower() not in {".las", ".laz"}
                or digest(path) != member["sha256"]
            ):
                raise ValueError("Point file does not match verified receipt.")
            with laspy.open(path) as reader:
                if not 0 < reader.header.point_count <= 50_000_000:
                    raise ValueError("Point count exceeds diagnostic budget.")
                for points in reader.chunk_iterator(250_000):
                    count += len(points)
                    if count > 50_000_000:
                        raise ValueError(
                            "Combined native point budget exceeded."
                        )
                    ground = np.asarray(points.classification) == 2
                    if hasattr(points, "withheld"):
                        ground &= ~np.asarray(points.withheld, dtype=bool)
                    x, y, z = (
                        np.asarray(getattr(points, k))[ground]
                        for k in ("x", "y", "z")
                    )
                    common = np.ones(len(x), dtype=bool)
                    for t in transforms:
                        lon, lat = t.transform(x, y, errcheck=True)
                        common &= shapely.intersects_xy(area, lon, lat)
                    if np.any(common):
                        all_ground.append(
                            np.column_stack((x[common], y[common], z[common]))
                        )
                    if sum(len(p) for p in all_ground) > 500_000:
                        raise ValueError(
                            "Common ground diagnostic budget exceeded."
                        )
    if not all_ground:
        raise ValueError(
            "No common native ground points under the candidate interpretations."
        )
    native = np.concatenate(all_ground)
    output = {
        "common_aoi_ground_points": len(native),
        "decoded_native_points": count,
        "comparisons": [],
        "execution_authorized": False,
        "interpretation": "Same-survey DTM corroboration only, not independent survey accuracy.",
    }
    for record in report["rasters"]:
        with rasterio.open(record["path"]) as ds:
            if not ds.crs or ds.count != 1:
                raise ValueError(
                    "Expected single-band georeferenced terrain reference."
                )
            to_grid = Transformer.from_crs(
                4326,
                CRS.from_user_input(ds.crs),
                always_xy=True,
                allow_ballpark=False,
            )
            samples = []
            for t in transforms:
                lon, lat = t.transform(
                    native[:, 0], native[:, 1], errcheck=True
                )
                gx, gy = to_grid.transform(lon, lat, errcheck=True)
                cols, rows = (~ds.transform) * (gx, gy)
                inside = (
                    (cols >= 0)
                    & (cols < ds.width)
                    & (rows >= 0)
                    & (rows < ds.height)
                )
                values = np.full(len(native), np.nan)
                if np.any(inside):
                    locations = zip(gx[inside], gy[inside])
                    values[inside] = [
                        float(v[0]) if not np.ma.is_masked(v[0]) else np.nan
                        for v in ds.sample(locations, indexes=1, masked=True)
                    ]
                samples.append(values)
            common_valid = np.logical_and.reduce(
                [np.isfinite(x) for x in samples]
            )
            raster_report = {
                "reference": record["path"],
                "reference_epsg": record["epsg"],
                "common_valid_points": int(common_valid.sum()),
                "reference_band_units": record["band_units"],
                "candidate_residuals": [],
            }
            if np.any(common_valid):
                # Explicit hypotheses only: raw raster Z can be feet or metres.
                for candidate, values in zip(candidates, samples):
                    r = {"epsg": candidate.to_epsg(), "unit_hypotheses": []}
                    for label, scale in (
                        ("same_raw_z_units", 1.0),
                        ("native_ftUS_reference_metres", 1200.0 / 3937.0),
                        ("native_metres_reference_ftUS", 3937.0 / 1200.0),
                    ):
                        residual = (
                            native[common_valid, 2] * scale
                            - values[common_valid]
                        )
                        r["unit_hypotheses"].append(
                            {
                                "hypothesis": label,
                                "median": float(np.median(residual)),
                                "mae": float(np.mean(np.abs(residual))),
                                "rmse": float(np.sqrt(np.mean(residual**2))),
                                "p95_absolute": float(
                                    np.percentile(np.abs(residual), 95)
                                ),
                            }
                        )
                    raster_report["candidate_residuals"].append(r)
            output["comparisons"].append(raster_report)
    if not any(r["common_valid_points"] for r in output["comparisons"]):
        raise ValueError("No common valid DTM samples.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument(
        "--candidate-crs", type=int, action="append", required=True
    )
    parser.add_argument(
        "--max-download-mib", type=int, default=MAX_BYTES // 1024**2
    )
    parser.add_argument(
        "--max-expanded-mib", type=int, default=MAX_EXPANDED // 1024**2
    )
    parser.add_argument("--max-download-seconds", type=int, default=MAX_SECONDS)
    parser.add_argument(
        "--reference-archive",
        type=Path,
        help="Legitimately acquired same-survey DTM ZIP; no network download.",
    )
    parser.add_argument(
        "--reference-source",
        help="Operator-attested source, survey and acquisition provenance.",
    )
    args = parser.parse_args()
    report = acquire_reference(
        args.receipt_dir,
        args.output,
        max_bytes=args.max_download_mib * 1024**2,
        max_expanded=args.max_expanded_mib * 1024**2,
        max_seconds=args.max_download_seconds,
        reference_archive=args.reference_archive,
        reference_source=args.reference_source,
    )
    try:
        report["ground_comparison"] = compare_ground(
            args.receipt_dir, args.preview, report, args.candidate_crs
        )
        report["status"] = "reference_comparison_complete"
    except Exception as exc:
        report["status"] = "reference_comparison_failed"
        report["comparison_error"] = str(exc)
        raise
    finally:
        (args.output / "terrain-reference.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
    print(json.dumps(report, indent=2, allow_nan=False))
    print("DNR TERRAIN REFERENCE: COMPARISON COMPLETE; NOT CRS APPROVAL")


if __name__ == "__main__":
    main()
