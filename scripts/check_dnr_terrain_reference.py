"""Acquire the same-survey DNR DTM and inspect reference georeferencing.

A reference raster is corroborating evidence only. This diagnostic does not
relabel a point cloud, authorize research, or establish independent accuracy.
"""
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

from scripts.verify_dnr_native import digest

BASE = "https://lidarportal.dnr.wa.gov/"
MAX_BYTES = 256 * 1024**2
MAX_EXPANDED = 512 * 1024**2
MAX_SECONDS = 180


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def acquire_reference(root, output):
    geometry = read_json(root / "query-geometry.json")["provider_geometry"]
    receipt = read_json(root / "acquisition-summary.json")
    targets = read_json(root / "target-projects.json")
    results = read_json(root / "aoi-query.json")
    native_ids = {str(x["dataset_id"]) for x in receipt["downloads"]
                  if x["dataset_name"] == "Point Cloud" and x["status"] == "archive_received"}
    matched = [p for p in targets if native_ids.intersection(
        str(d["ID"]) for d in p["datasets"])]
    if len(matched) != 1:
        raise ValueError("Cannot uniquely associate native receipt with a survey project.")
    project = matched[0]
    ids = {str(d["ID"]) for d in project["datasets"] if d["name"] == "DTM"}
    rows = [r for r in results if str(r["dataset_id"]) in ids
            and r["dataset_name"] == "DTM" and int(r["files"]) > 0]
    if len(rows) != 1:
        raise ValueError("Expected a unique same-survey DTM dataset intersecting the AOI.")
    row = rows[0]
    dataset_id = str(row["dataset_id"])
    if not dataset_id.isascii() or not dataset_id.isdecimal():
        raise ValueError("Invalid DTM dataset ID.")
    if not 0 < int(row["bytes"]) <= MAX_BYTES:
        raise ValueError("Reference DTM exceeds transfer budget.")
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "geofathom-dnr-terrain-reference",
              "project": project["name"], "dataset_id": dataset_id,
              "acquisition_receipt_sha256": digest(root / "acquisition-summary.json"),
              "query_geometry": geometry, "execution_authorized": False,
              "crs_override_applied": False, "independent_accuracy_verified": False,
              "rasters": []}
    try:
        archive = output / "terrain-reference.zip"
        start = time.monotonic()
        size = 0
        with httpx.Client(timeout=httpx.Timeout(30., connect=10.),
                          follow_redirects=False) as client:
            request = client.build_request("GET", BASE + "download", params={
                "geojson": json.dumps(geometry, separators=(",", ":")), "ids": dataset_id})
            report["source_url"] = str(request.url)
            with client.stream("GET", request.url,
                               headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                with archive.open("xb") as stream:
                    for block in response.iter_bytes():
                        size += len(block)
                        if size > MAX_BYTES or time.monotonic() - start > MAX_SECONDS:
                            raise ValueError("Reference download budget exceeded.")
                        stream.write(block)
        report["archive_sha256"] = digest(archive)
        report["archive_bytes"] = size
        with zipfile.ZipFile(archive) as z:
            entries = [i for i in z.infolist() if not i.is_dir()]
            if not entries or len(entries) > 64 or sum(i.file_size for i in entries) > MAX_EXPANDED:
                raise ValueError("Reference archive expansion budget exceeded.")
            report["archive_members"] = [i.filename for i in entries]
            # Preserve relative paths for raster formats that use sidecar files.
            allowed = {".tif", ".tiff", ".img", ".hdr", ".adf", ".prj", ".tfw", ".aux", ".xml", ".ovr"}
            extraction = output / "rasters"
            extraction.mkdir()
            for i in entries:
                p = PurePosixPath(i.filename)
                if (p.is_absolute() or ".." in p.parts or "\\" in i.filename
                        or ":" in i.filename or i.flag_bits & 1
                        or stat.S_ISLNK(i.external_attr >> 16)):
                    raise ValueError("Unsafe reference archive member.")
                if p.suffix.lower() not in allowed:
                    continue
                destination = extraction.joinpath(*p.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
            paths = [p for p in extraction.rglob("*") if p.is_file()
                     and p.suffix.lower() in {".tif", ".tiff", ".img"}]
            paths.extend(p.parent for p in extraction.rglob("hdr.adf"))
            for path in sorted(set(paths)):
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                    with rasterio.open(path) as ds:
                        record = {"path": str(path), "driver": ds.driver,
                                  "width": ds.width, "height": ds.height,
                                  "bounds": list(ds.bounds), "resolution": list(ds.res),
                                  "crs_wkt": ds.crs.to_wkt() if ds.crs else None,
                                  "epsg": ds.crs.to_epsg() if ds.crs else None,
                                  "band_units": list(ds.units), "nodata": str(ds.nodata),
                                  "dtypes": list(ds.dtypes), "tags": ds.tags()}
                        if path.is_file():
                            record["sha256"] = digest(path)
                        report["rasters"].append(record)
        if not report["rasters"] or not all(r["crs_wkt"] for r in report["rasters"]):
            raise ValueError("No georeferenced reference terrain raster was verified.")
        report["status"] = "reference_metadata_received"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        (output / "terrain-reference.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = acquire_reference(args.receipt_dir, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    print("DNR TERRAIN REFERENCE: METADATA RECEIVED; NOT CRS APPROVAL")


if __name__ == "__main__":
    main()
