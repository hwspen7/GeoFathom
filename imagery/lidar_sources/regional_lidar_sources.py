"""Operator-reviewed regional native survey archive, separate from online catalog proof.

The administrator registers original vendor files and authoritative FGDC
ground-observation metadata. The provider association is explicitly attested
by the operator, not independently verified online. Public requests can
select only immutable registered entries, never arbitrary local paths.
"""

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
import hashlib
import json
import os
import re

from shapely.geometry import box
from shapely.ops import unary_union
from orchestration.reproducibility import canonical_hash
from .cache_integrity import plain
from .usgs_lidar_sources import observation_interval, NATIVE_LAZ_MAX_BYTES
from .research_lidar_mosaic import MAX_TILES, MAX_AGGREGATE_BYTES, MAX_NATIVE_POINTS

SCHEMA = "geofathom-regional-native-lidar-1"
MAX_ENTRIES = 32
MAX_METADATA = 2 * 1024**2
MAX_REVIEWED_METADATA = 8 * 1024**2
PROVIDERS = {
    "lidarportal.dnr.wa.gov": "washington_dnr",
    "pugetsoundlidar.ess.washington.edu": "puget_sound_lidar_consortium",
}


def root():
    from .store import imagery_dir

    return imagery_dir() / ".regional-native-lidar"


def source_provider(url):
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or u.netloc not in PROVIDERS
        or u.fragment
        or len(url) > 1024
    ):
        raise ValueError(
            "Regional survey source must identify a registered official portal."
        )
    if u.query and not (
        u.netloc == "lidarportal.dnr.wa.gov"
        and u.path == "/download"
        and re.fullmatch(r"ids=[0-9]+(?:,[0-9]+){0,3}", u.query)
    ):
        raise ValueError("Unregistered regional source query.")
    return PROVIDERS[u.netloc]


def digest(path, limit):
    if not plain(path, "file") or not 0 < path.stat().st_size <= limit:
        raise ValueError("Regional source file missing or exceeds byte budget.")
    checksum = hashlib.sha256()
    count = 0
    with path.open("rb") as src:
        while block := src.read(1024**2):
            count += len(block)
            if count > limit:
                raise ValueError("Regional source exceeds byte budget.")
            checksum.update(block)
    return count, checksum.hexdigest()


def native_header(path, *, decode=False, reconciliation=None):
    import laspy
    import numpy as np
    from pyproj import Transformer
    from .research_lidar_crs import metric_lattice

    with laspy.open(path) as reader:
        h = reader.header
        if reconciliation is not None:
            from .research_lidar_reconciliation import reconciled_header

            h = reconciled_header(h, reconciliation)
        lattice = metric_lattice(h)
        if not 0 < h.point_count <= 100_000_000 or h.point_format.id in (
            4,
            5,
            9,
            10,
        ):
            raise ValueError(
                "Unsupported regional native point format or count."
            )
        if not np.isfinite(h.mins).all() or not np.isfinite(h.maxs).all():
            raise ValueError("Invalid native regional bounds.")
        trans = Transformer.from_crs(
            lattice.source_horizontal, 4326, always_xy=True
        )
        bounds = trans.transform_bounds(
            float(h.mins[0]),
            float(h.mins[1]),
            float(h.maxs[0]),
            float(h.maxs[1]),
            densify_pts=21,
            errcheck=True,
        )
        if (
            not -180 <= bounds[0] < bounds[2] <= 180
            or not -90 <= bounds[1] < bounds[3] <= 90
        ):
            raise ValueError("Invalid regional geographic bounds.")
        if decode:
            count = 0
            for points in reader.chunk_iterator(100000):
                if not all(
                    np.isfinite(np.asarray(getattr(points, k))).all()
                    for k in ("x", "y", "z")
                ):
                    raise ValueError("Nonfinite regional native coordinates.")
                count += len(points)
            if count != h.point_count:
                raise ValueError("Incomplete regional native point cloud.")
        return {
            "points": int(h.point_count),
            "bbox": list(bounds),
            "crs_wkt": h.parse_crs().to_wkt(),
            "horizontal_epsg": lattice.source_horizontal.to_epsg(),
            "vertical_crs": lattice.source_vertical.name,
        }


def _copy(source, target, size, checksum):
    from .usgs_lidar_sources import _copy_verified

    _copy_verified(source, target, size, checksum)


def _observation_dates(raw, review, metadata_hash):
    if review is None:
        return observation_interval(raw)
    expected = {
        "metadata_sha256",
        "start",
        "end",
        "evidence_locator",
        "operator_confirmed",
    }
    if (
        not isinstance(review, dict)
        or set(review) != expected
        or review["operator_confirmed"] is not True
    ):
        raise ValueError(
            "Explicit vendor observation review required for non-FGDC metadata."
        )
    if review["metadata_sha256"] != metadata_hash or not raw.startswith(
        b"%PDF-"
    ):
        raise ValueError("Observation review does not match the vendor PDF.")
    if (
        not isinstance(review["evidence_locator"], str)
        or not 12 <= len(review["evidence_locator"].strip()) <= 2000
    ):
        raise ValueError(
            "Precise vendor acquisition date evidence locator required."
        )
    lo, hi = date.fromisoformat(review["start"]), date.fromisoformat(
        review["end"]
    )
    if lo > hi:
        raise ValueError("Invalid reviewed observation interval.")
    return lo, hi


def _tile_review(approved, index):
    if "crs_reviews" in approved:
        return approved["crs_reviews"][index]
    if "crs_review" in approved:
        return {
            "review": approved["crs_review"],
            "evidence_file": "crs-evidence",
            "evidence_bytes": approved["crs_evidence_bytes"],
            "evidence_sha256": approved["crs_evidence_sha256"],
        }
    return None


def tile_resolution(approved, index, path, entry):
    record = _tile_review(approved, index)
    if record is None:
        return None
    from .research_lidar_reconciliation import reviewed_crs, MAX_EVIDENCE_BYTES
    import laspy

    expected = (
        "crs-evidence" if "crs_review" in approved else f"crs-evidence-{index}"
    )
    if record["evidence_file"] != expected:
        raise ValueError("Invalid reviewed CRS evidence path.")
    es, eh = digest(Path(entry) / expected, MAX_EVIDENCE_BYTES)
    if (es, eh) != (record["evidence_bytes"], record["evidence_sha256"]):
        raise ValueError("Reviewed CRS evidence changed.")
    tile = approved["tiles"][index]
    if digest(Path(path), NATIVE_LAZ_MAX_BYTES) != (
        tile["bytes"],
        tile["sha256"],
    ):
        raise ValueError("Reviewed CRS original tile changed.")
    with laspy.open(path) as reader:
        return reviewed_crs(
            record["review"],
            tile["sha256"],
            eh,
            reader.header,
            approved["provider"],
        )


def register(
    metadata,
    tiles,
    source_url,
    *,
    confirm=False,
    archive=None,
    observation_review=None,
    crs_review=None,
    crs_evidence=None,
    required_bbox=None,
    requested_interval=None,
    acquisition_receipt=None,
    crs_reviews=None,
    crs_evidences=None,
):
    if confirm is not True:
        raise ValueError(
            "Explicit operator confirmation of provider/file/metadata association required."
        )
    provider = source_provider(source_url)
    if (crs_review is None) != (crs_evidence is None):
        raise ValueError(
            "Provide both CRS review and its authoritative evidence file."
        )
    if (crs_reviews is None) != (crs_evidences is None):
        raise ValueError(
            "Provide matching per-tile CRS reviews and evidence files."
        )
    if crs_reviews is not None:
        if (
            crs_review is not None
            or len(crs_reviews) != len(tiles)
            or len(crs_evidences) != len(tiles)
        ):
            raise ValueError(
                "Supply one explicit CRS review and evidence file per tile."
            )
        if any(x is None for x in crs_reviews) or any(
            x is None for x in crs_evidences
        ):
            raise ValueError("Incomplete per-tile CRS review.")
    if crs_review is not None and len(tiles) != 1:
        raise ValueError(
            "Use per-tile CRS reviews for multi-tile reconciliation."
        )
    if not 1 <= len(tiles) <= MAX_TILES:
        raise ValueError("Register one to four original survey tiles.")
    archive = Path(archive) if archive is not None else root()
    archive.mkdir(parents=True, exist_ok=True)
    if not plain(archive, "directory"):
        raise ValueError("Invalid regional archive root.")
    metadata = Path(metadata)
    msize, mhash = digest(
        metadata,
        MAX_REVIEWED_METADATA
        if observation_review is not None
        else MAX_METADATA,
    )
    raw = metadata.read_bytes()
    if hashlib.sha256(raw).hexdigest() != mhash:
        raise ValueError("Regional metadata changed.")
    lo, hi = _observation_dates(raw, observation_review, mhash)
    if (
        requested_interval is not None
        and not requested_interval[0] <= lo <= hi <= requested_interval[1]
    ):
        raise ValueError(
            "Vendor observation dates are outside the reviewed research interval."
        )
    if (hi - lo).days > 366:
        raise ValueError(
            "Regional metadata exceeds approved survey interval budget."
        )
    lock = archive / ".register-lock"
    lock.mkdir()
    try:
        with TemporaryDirectory(prefix=".pending-", dir=archive) as work:
            staged = Path(work) / "entry"
            staged.mkdir()
            rows = []
            review_records = []
            for index, source in enumerate(tiles):
                source = Path(source)
                if source.suffix.lower() not in (".las", ".laz"):
                    raise ValueError(
                        "Only original LAS/LAZ tiles may be registered."
                    )
                size, sha = digest(source, NATIVE_LAZ_MAX_BYTES)
                filename = f"tile-{index}" + source.suffix.lower()
                target = staged / filename
                _copy(source, target, size, sha)
                tile_review = (
                    crs_reviews[index]
                    if crs_reviews is not None
                    else crs_review
                )
                if tile_review is not None:
                    from .research_lidar_reconciliation import reviewed_crs, MAX_EVIDENCE_BYTES
                    import laspy

                    evidence_path = Path(
                        crs_evidences[index]
                        if crs_evidences is not None
                        else crs_evidence
                    )
                    evidence_size, evidence_hash = digest(
                        evidence_path, MAX_EVIDENCE_BYTES
                    )
                    evidence_name = (
                        f"crs-evidence-{index}"
                        if crs_reviews is not None
                        else "crs-evidence"
                    )
                    _copy(
                        evidence_path,
                        staged / evidence_name,
                        evidence_size,
                        evidence_hash,
                    )
                    with laspy.open(target) as reader:
                        resolution = reviewed_crs(
                            tile_review,
                            sha,
                            evidence_hash,
                            reader.header,
                            provider,
                        )
                    header = native_header(
                        target, decode=True, reconciliation=resolution
                    )
                    review_records.append(
                        {
                            "review": tile_review,
                            "evidence_file": evidence_name,
                            "evidence_bytes": evidence_size,
                            "evidence_sha256": evidence_hash,
                        }
                    )
                else:
                    header = native_header(target, decode=True)
                rows.append(
                    {
                        "file": filename,
                        "original_name": source.name,
                        "bytes": size,
                        "sha256": sha,
                        **header,
                    }
                )
            if len({r["sha256"] for r in rows}) != len(rows):
                raise ValueError("Duplicate regional tile bytes.")
            if len({r["crs_wkt"] for r in rows}) != 1:
                raise ValueError(
                    "Regional tiles must share a native coordinate system."
                )
            if (
                sum(r["bytes"] for r in rows) > MAX_AGGREGATE_BYTES
                or sum(r["points"] for r in rows) > MAX_NATIVE_POINTS
            ):
                raise ValueError("Aggregate regional source budget exceeded.")
            geom = unary_union([box(*r["bbox"]) for r in rows])
            if required_bbox is not None:
                from intelligence.research_discovery import _bbox

                if not geom.covers(box(*_bbox(required_bbox))):
                    raise ValueError(
                        "Native survey bounds do not cover the reviewed AOI."
                    )
            record = {
                "schema": SCHEMA,
                "collection": "regional-native-lidar",
                "quantity": "point_cloud",
                "provider": provider,
                "source_url": source_url,
                "metadata_sha256": mhash,
                "metadata_bytes": msize,
                "start_datetime": str(lo) + "T00:00:00Z",
                "end_datetime": str(hi) + "T23:59:59Z",
                "tiles": rows,
                "bbox": list(geom.bounds),
                "source_association": "explicit_operator_attestation",
                "qualification": "Operator-supplied original survey bytes and vendor metadata; not independently verified online.",
            }
            if acquisition_receipt is not None:
                if (
                    provider != "washington_dnr"
                    or acquisition_receipt.get("provider") != provider
                ):
                    raise ValueError(
                        "Unexpected regional public acquisition provenance."
                    )
                if (
                    acquisition_receipt.get("native_member_sha256")
                    != sorted(r["sha256"] for r in rows)
                    or acquisition_receipt.get("metadata_member_sha256")
                    != mhash
                ):
                    raise ValueError(
                        "DNR acquisition receipt does not bind registered bytes."
                    )
                record["public_acquisition_receipt"] = acquisition_receipt
            if observation_review is not None:
                record["observation_review"] = observation_review
                record["metadata_format"] = "operator_reviewed_vendor_pdf"
            if crs_review is not None:
                record["crs_review"] = crs_review
                record["crs_evidence_bytes"] = evidence_size
                record["crs_evidence_sha256"] = evidence_hash
                record[
                    "qualification"
                ] += " Operator-attested file-level CRS correction; original source bytes preserved."
            if crs_reviews is not None:
                record["crs_reviews"] = review_records
                record[
                    "qualification"
                ] += " Operator-attested per-tile CRS corrections; original source bytes preserved."
            record["id"] = "regional-" + canonical_hash(record)[:32]
            record["manifest_sha256"] = canonical_hash(record)
            dest = archive / record["id"]
            if dest.exists():
                raise FileExistsError("Regional survey already registered.")
            if (
                sum(
                    1
                    for p in archive.iterdir()
                    if p.name.startswith("regional-")
                )
                >= MAX_ENTRIES
            ):
                raise ValueError("Regional survey registry capacity reached.")
            (
                staged
                / (
                    "metadata.pdf"
                    if observation_review is not None
                    else "metadata.xml"
                )
            ).write_bytes(raw)
            (staged / "manifest.json").write_text(
                json.dumps(record, allow_nan=False, sort_keys=True),
                encoding="utf-8",
            )
            os.rename(staged, dest)
            return record
    finally:
        lock.rmdir()


def _record(entry):
    if not plain(entry, "directory") or not re.fullmatch(
        r"regional-[0-9a-f]{32}", entry.name
    ):
        raise ValueError("Invalid regional registry entry.")
    path = entry / "manifest.json"
    if not plain(path, "file") or not 0 < path.stat().st_size <= 256 * 1024:
        raise ValueError("Invalid regional manifest.")
    row = json.loads(path.read_text(encoding="utf-8"))
    core = {k: v for k, v in row.items() if k != "manifest_sha256"}
    if (
        row.get("schema") != SCHEMA
        or row.get("id") != entry.name
        or row.get("manifest_sha256") != canonical_hash(core)
        or row.get("provider") != source_provider(row["source_url"])
        or row.get("source_association") != "explicit_operator_attestation"
    ):
        raise ValueError("Regional manifest identity changed.")
    identity = {k: v for k, v in core.items() if k != "id"}
    if row["id"] != "regional-" + canonical_hash(identity)[:32]:
        raise ValueError("Regional manifest content changed.")
    if not 1 <= len(row["tiles"]) <= MAX_TILES:
        raise ValueError("Invalid regional tile count.")
    if "crs_reviews" in row:
        if "crs_review" in row or len(row["crs_reviews"]) != len(row["tiles"]):
            raise ValueError("Invalid regional per-tile review set.")
    for i, tile in enumerate(row["tiles"]):
        if tile["file"] not in (f"tile-{i}.las", f"tile-{i}.laz"):
            raise ValueError("Invalid regional tile path.")
    return row


def discover(bbox, start, end, *, archive=None):
    archive = Path(archive) if archive is not None else root()
    if not plain(archive, "directory"):
        return []
    target = box(*bbox)
    rows = []
    for entry in sorted(archive.glob("regional-*"))[:MAX_ENTRIES]:
        try:
            row = _record(entry)
            if (
                not start
                <= date.fromisoformat(row["start_datetime"][:10])
                <= date.fromisoformat(row["end_datetime"][:10])
                <= end
            ):
                continue
            if unary_union([box(*t["bbox"]) for t in row["tiles"]]).covers(
                target
            ):
                rows.append(row)
        except (ValueError, OSError, KeyError, TypeError):
            continue
    return rows[:3]


def acquire(approved, bbox, start, end, folder, *, archive=None):
    archive = Path(archive) if archive is not None else root()
    if approved not in discover(bbox, start, end, archive=archive):
        raise ValueError("Reviewed regional source is no longer registered.")
    entry = archive / approved["id"]
    metadata_path = entry / (
        "metadata.pdf" if "observation_review" in approved else "metadata.xml"
    )
    size, sha = digest(
        metadata_path,
        MAX_REVIEWED_METADATA
        if "observation_review" in approved
        else MAX_METADATA,
    )
    if (size, sha) != (approved["metadata_bytes"], approved["metadata_sha256"]):
        raise ValueError("Regional survey metadata changed.")
    if _observation_dates(
        metadata_path.read_bytes(), approved.get("observation_review"), sha
    ) != (
        date.fromisoformat(approved["start_datetime"][:10]),
        date.fromisoformat(approved["end_datetime"][:10]),
    ):
        raise ValueError("Regional observation dates changed.")
    paths = []
    for index, tile in enumerate(approved["tiles"]):
        source = entry / tile["file"]
        target = Path(folder) / tile["file"]
        _copy(source, target, tile["bytes"], tile["sha256"])
        resolution = tile_resolution(approved, index, target, entry)
        actual = (
            native_header(target, decode=True, reconciliation=resolution)
            if resolution is not None
            else native_header(target, decode=True)
        )
        if any(tile[k] != v for k, v in actual.items()):
            raise ValueError("Regional native point metadata changed.")
        paths.append(target)
    return paths, {
        "manifest": approved,
        "research_approval": False,
        "source_association": "explicit_operator_attestation",
        "qualification": "Registered original bytes rehashed and fully decoded; independent online source identity not attested.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--tile", type=Path, action="append", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--confirm-provider-association", action="store_true")
    parser.add_argument("--observation-review", type=Path)
    parser.add_argument("--crs-review", type=Path)
    parser.add_argument("--crs-evidence", type=Path)
    parser.add_argument("--tile-crs-review", type=Path, action="append")
    parser.add_argument("--tile-crs-evidence", type=Path, action="append")
    args = parser.parse_args()

    def review(path):
        if path is None:
            return None
        if not 0 < path.stat().st_size <= 64 * 1024:
            raise ValueError("Review document exceeds byte budget.")
        return json.loads(path.read_text(encoding="utf-8-sig"))

    print(
        json.dumps(
            register(
                args.metadata,
                args.tile,
                args.source_url,
                confirm=args.confirm_provider_association,
                observation_review=review(args.observation_review),
                crs_review=review(args.crs_review),
                crs_evidence=args.crs_evidence,
                crs_reviews=[review(p) for p in args.tile_crs_review]
                if args.tile_crs_review
                else None,
                crs_evidences=args.tile_crs_evidence,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
