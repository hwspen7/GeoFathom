"""Reviewed DNR archive acquisition into the production regional registry.

This is an administrative workflow, not an Agent tool. It never admits
unverified project labels, missing vertical CRS, or guessed CRS corrections.
"""

import argparse
from datetime import date
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import hashlib
import zipfile

from . import dnr_lidar_sources as dnr
from . import regional_lidar_sources as regional
from .research_acquisition import client
from .research_lidar_mosaic import MAX_TILES, MAX_AGGREGATE_BYTES, MAX_NATIVE_POINTS
from orchestration.reproducibility import canonical_hash
import httpx
from pyproj.exceptions import ProjError

METADATA_ARCHIVE_LIMIT = 8 * 1024**2
MAX_METADATA_PROBES = 2
COLLECTION = "washington-dnr-native"


def extract_member(archive, row, destination):
    """Copy one previously validated archive member to a controlled filename."""
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo(row["member"])
        if info.file_size != row["bytes"]:
            raise ValueError("DNR member size changed after validation.")
        checksum = hashlib.sha256()
        size = 0
        with z.open(info) as src, destination.open("xb") as dst:
            while block := src.read(1024**2):
                size += len(block)
                if size > row["bytes"]:
                    raise ValueError("DNR member exceeds reviewed size.")
                checksum.update(block)
                dst.write(block)
        if size != row["bytes"] or checksum.hexdigest() != row["sha256"]:
            raise ValueError("DNR member differs from archive receipt.")
    return destination


def register_reviewed(
    session,
    reviewed,
    *,
    metadata_id,
    point_id,
    confirm=False,
    metadata_member=None,
    observation_review=None,
    crs_review=None,
    crs_evidence=None,
    archive=None,
    crs_reviews=None,
    crs_evidences=None,
):
    if confirm is not True:
        raise ValueError(
            "Explicit operator confirmation of DNR survey association required."
        )
    start, end = date.fromisoformat(
        reviewed["requested_start"]
    ), date.fromisoformat(reviewed["requested_end"])
    selected = {str(d["dataset_id"]): d for d in reviewed["datasets"]}
    metadata_id, point_id = str(metadata_id), str(point_id)
    if (
        selected.get(metadata_id, {}).get("dataset_name") != "metadata"
        or selected.get(point_id, {}).get("dataset_name") != "point cloud"
    ):
        raise ValueError(
            "Reviewed DNR metadata and native dataset IDs required."
        )
    root = Path(archive) if archive is not None else regional.root()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dnr-import-", dir=root) as work:
        work = Path(work)
        meta_zip = work / "metadata.zip"
        native_zip = work / "native.zip"
        meta = dnr.download(
            session, reviewed, metadata_id, meta_zip, confirm=True
        )
        members = [
            r
            for r in meta["members"]
            if PurePosixPath(r["member"]).suffix.lower()
            == (".pdf" if observation_review is not None else ".xml")
        ]
        if metadata_member is not None:
            members = [r for r in members if r["member"] == metadata_member]
        if len(members) != 1:
            raise ValueError(
                "A unique authoritative FGDC XML or explicitly reviewed vendor PDF is required."
            )
        row = members[0]
        limit = (
            regional.MAX_REVIEWED_METADATA
            if observation_review is not None
            else regional.MAX_METADATA
        )
        if row["bytes"] > limit:
            raise ValueError("DNR metadata exceeds registry budget.")
        metadata = extract_member(
            meta_zip,
            row,
            work / ("vendor" + PurePosixPath(row["member"]).suffix.lower()),
        )
        lo, hi = regional._observation_dates(
            metadata.read_bytes(), observation_review, row["sha256"]
        )
        if not start <= lo <= hi <= end:
            raise ValueError(
                "DNR acquisition dates are outside the approved interval."
            )
        native = dnr.download(
            session, reviewed, point_id, native_zip, confirm=True
        )
        if (
            not 1 <= len(native["members"]) <= MAX_TILES
            or sum(x["bytes"] for x in native["members"]) > MAX_AGGREGATE_BYTES
        ):
            raise ValueError(
                "DNR native tile set exceeds regional registry limits."
            )
        paths = [
            extract_member(
                native_zip,
                x,
                work
                / (
                    "native-"
                    + str(i)
                    + PurePosixPath(x["member"]).suffix.lower()
                ),
            )
            for i, x in enumerate(native["members"])
        ]
        provenance = {
            "provider": dnr.PROVIDER,
            "reviewed_project": reviewed,
            "metadata_archive": meta,
            "native_archive": native,
            "metadata_member_sha256": row["sha256"],
            "native_member_sha256": sorted(
                x["sha256"] for x in native["members"]
            ),
            "execution_authorized": False,
        }
        return regional.register(
            metadata,
            paths,
            dnr.BASE,
            confirm=True,
            archive=root,
            observation_review=observation_review,
            crs_review=crs_review,
            crs_evidence=crs_evidence,
            required_bbox=reviewed["bbox"],
            requested_interval=(start, end),
            acquisition_receipt=provenance,
            crs_reviews=crs_reviews,
            crs_evidences=crs_evidences,
        )


def _verified_metadata(session, project, metadata_id, work):
    """Read a small official metadata archive, never native points in preview."""
    path = work / "metadata.zip"
    receipt = dnr.download(
        session,
        project,
        metadata_id,
        path,
        confirm=True,
        max_bytes=METADATA_ARCHIVE_LIMIT,
    )
    rows = [
        x
        for x in receipt["members"]
        if PurePosixPath(x["member"]).suffix.lower() == ".xml"
    ]
    if len(rows) != 1:
        raise ValueError(
            "DNR archive lacks unique machine-readable FGDC acquisition metadata; operator review required."
        )
    row = rows[0]
    if row["bytes"] > regional.MAX_METADATA:
        raise ValueError("DNR FGDC metadata exceeds byte budget.")
    xml = extract_member(path, row, work / "metadata.xml")
    start, end = regional._observation_dates(
        xml.read_bytes(), None, row["sha256"]
    )
    requested = (
        date.fromisoformat(project["requested_start"]),
        date.fromisoformat(project["requested_end"]),
    )
    if not requested[0] <= start <= end <= requested[1]:
        raise ValueError(
            "DNR ground-observation interval outside original request."
        )
    return row, start, end, receipt, xml


def _candidate(project, metadata_id, point_id, row, start, end):
    core = {
        "collection": COLLECTION,
        "provider": dnr.PROVIDER,
        "quantity": "point_cloud",
        "project_review": project,
        "metadata_id": str(metadata_id),
        "point_id": str(point_id),
        "metadata_member": row,
        "start_datetime": str(start) + "T00:00:00Z",
        "end_datetime": str(end) + "T23:59:59Z",
        "native_validation_required": True,
        "execution_authorized": False,
        "qualification": "Official FGDC acquisition dates and catalog association; actual native coverage, coordinate metadata and crop remain to be verified.",
    }
    core["id"] = "dnr-" + canonical_hash(core)[:40]
    return core


def discover_verified(session, diagnostic):
    """Convert only date-verified public metadata into download-review candidates."""
    candidates = []
    attempts = []
    projects = diagnostic.get("projects", [])
    for project in [
        p for p in projects if p.get("label_matches_requested_year")
    ][:MAX_METADATA_PROBES]:
        metadata = [
            x for x in project["datasets"] if x["dataset_name"] == "metadata"
        ]
        native = [
            x for x in project["datasets"] if x["dataset_name"] == "point cloud"
        ]
        if len(metadata) != 1 or len(native) != 1:
            attempts.append(
                {
                    "project": project["project"],
                    "status": "operator_review_required",
                    "reason": "Unique metadata and point-cloud dataset association required.",
                }
            )
            continue
        if (
            metadata[0]["estimated_bytes"] > METADATA_ARCHIVE_LIMIT
            or native[0]["estimated_bytes"] > dnr.MAX_BYTES
        ):
            attempts.append(
                {
                    "project": project["project"],
                    "status": "resource_budget_exceeded",
                }
            )
            continue
        try:
            with TemporaryDirectory(prefix="dnr-metadata-") as folder:
                row, lo, hi, _, _ = _verified_metadata(
                    session, project, metadata[0]["dataset_id"], Path(folder)
                )
                candidates.append(
                    _candidate(
                        project,
                        metadata[0]["dataset_id"],
                        native[0]["dataset_id"],
                        row,
                        lo,
                        hi,
                    )
                )
            attempts.append(
                {
                    "project": project["project"],
                    "status": "acquisition_dates_verified",
                }
            )
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            httpx.HTTPError,
            zipfile.BadZipFile,
        ) as error:
            status = getattr(error, "status", None)
            attempts.append(
                {
                    "project": project["project"],
                    "status": "provider_access_denied"
                    if status in (401, 403)
                    else "metadata_verification_failed",
                    "http_status": status,
                    "reason": str(error)[:240],
                }
            )
    return candidates, {
        "provider": dnr.PROVIDER,
        "stage": "date_metadata_verification",
        "status": "candidates_found" if candidates else "no_verified_candidate",
        "attempts": attempts,
        "execution_authorized": False,
    }


def verify_fgdc_crs(raw, wkt):
    """Conservative structured FGDC checks for supported Washington grid families.

    Unspecified units, datum realizations or projection families need review;
    never infer an EPSG from spatial overlap alone.
    """
    from xml.etree import ElementTree as ET
    from pyproj import CRS
    import math
    import re

    root = ET.fromstring(raw)

    def key(text):
        return re.sub(r"[^a-z0-9]", "", text.casefold())

    def field(path):
        rows = root.findall(path)
        if len(rows) != 1 or not (rows[0].text or "").strip():
            raise ValueError(
                "DNR FGDC coordinate metadata missing or ambiguous: " + path
            )
        return key(rows[0].text)

    h = field("./spref/horizsys/geodetic/horizdn")
    hu = field("./spref/horizsys/planar/planci/plandu")
    v = field("./spref/vertdef/altsys/altdatum")
    vu = field("./spref/vertdef/altsys/altunits")
    grid = field("./spref/horizsys/planar/gridsys/gridsysn")
    crs = CRS.from_wkt(wkt)
    horizontal = next((c for c in crs.sub_crs_list if c.is_projected), None)
    vertical = next((c for c in crs.sub_crs_list if c.is_vertical), None)
    if horizontal is None or vertical is None:
        raise ValueError(
            "DNR requires explicit embedded projected and vertical CRS."
        )
    # Only aliases that explicitly identify the realization are accepted.
    datum_aliases = {
        "nad83": "northamericandatum1983",
        "northamericandatumof1983": "northamericandatum1983",
        "northamericandatum1983": "northamericandatum1983",
        "nad83harn": "nad83highaccuracyreferencenetwork",
        "nad83highaccuracyreferencenetwork": "nad83highaccuracyreferencenetwork",
        "northamericandatum1983harn": "nad83highaccuracyreferencenetwork",
        "navd88": "northamericanverticaldatum1988",
        "northamericanverticaldatumof1988": "northamericanverticaldatum1988",
        "northamericanverticaldatum1988": "northamericanverticaldatum1988",
        "wgs84": "worldgeodeticsystem1984ensemble",
        "worldgeodeticsystem1984": "worldgeodeticsystem1984ensemble",
    }

    def datum(value):
        return datum_aliases.get(value, value)

    if datum(h) != datum(key(horizontal.datum.name)) or datum(v) != datum(
        key(vertical.datum.name)
    ):
        raise ValueError(
            "DNR FGDC datum conflicts with embedded CRS or is unsupported."
        )
    units = {
        "meter": 1.0,
        "meters": 1.0,
        "metre": 1.0,
        "metres": 1.0,
        "ussurveyfoot": 1200.0 / 3937.0,
        "ussurveyfeet": 1200.0 / 3937.0,
        "internationalfoot": 0.3048,
        "internationalfeet": 0.3048,
    }
    if hu not in units or vu not in units:
        raise ValueError("DNR FGDC linear units are ambiguous or unsupported.")
    if not all(
        math.isclose(
            a.unit_conversion_factor, units[hu], rel_tol=0, abs_tol=1e-12
        )
        for a in horizontal.axis_info
    ) or not math.isclose(
        vertical.axis_info[0].unit_conversion_factor,
        units[vu],
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "DNR FGDC coordinate units conflict with embedded CRS."
        )
    op = key(horizontal.coordinate_operation.name)
    if grid in (
        "stateplanecoordinatesystem1983",
        "stateplanecoordinatesystem",
        "spcs",
    ):
        zone = field("./spref/horizsys/planar/gridsys/spcs/spcszone")
        expected = {"4601": "washingtonnorth", "4602": "washingtonsouth"}.get(
            zone
        )
        if expected is None or expected not in op:
            raise ValueError(
                "DNR FGDC State Plane zone conflicts with embedded CRS or is unsupported."
            )
    elif grid in ("universaltransversemercator", "utm"):
        zone = field("./spref/horizsys/planar/gridsys/utm/utmzone")
        if not zone.isdecimal() or "utmzone" + zone + "n" != op:
            raise ValueError(
                "DNR FGDC UTM zone conflicts with embedded CRS or is unsupported."
            )
    else:
        raise ValueError("DNR FGDC grid family requires operator review.")
    return {
        "horizontal_epsg": horizontal.to_epsg(),
        "vertical_epsg": vertical.to_epsg(),
        "grid": grid,
        "coordinate_metadata_crosschecked": True,
    }


def acquire_verified(session, selected, bbox, start, end, folder):
    """Revalidate the exact approved candidate; download and inspect native tiles.

    This path does not accept operator CRS overrides, nor does it publish a
    persistent registry entry. An ambiguous source must be separately reviewed.
    """
    from shapely.geometry import box
    from shapely.ops import unary_union

    project = selected["project_review"]
    if (
        list(bbox) != project["bbox"]
        or str(start) != project["requested_start"]
        or str(end) != project["requested_end"]
    ):
        raise ValueError(
            "DNR candidate differs from approved AOI or acquisition interval."
        )
    datasets = {d["dataset_id"]: d["dataset_name"] for d in project["datasets"]}
    if (
        datasets.get(selected["metadata_id"]) != "metadata"
        or datasets.get(selected["point_id"]) != "point cloud"
    ):
        raise ValueError("DNR candidate has incompatible dataset roles.")
    work = Path(folder) / "dnr-acquisition"
    work.mkdir()
    row, lo, hi, meta, xml = _verified_metadata(
        session, project, selected["metadata_id"], work
    )
    if (
        _candidate(
            project, selected["metadata_id"], selected["point_id"], row, lo, hi
        )
        != selected
    ):
        raise ValueError("Reviewed DNR metadata or candidate identity changed.")
    native_zip = work / "native.zip"
    native = dnr.download(
        session, project, selected["point_id"], native_zip, confirm=True
    )
    if native["dataset_name"] != "point cloud":
        raise ValueError(
            "DNR selected source is not a native point-cloud dataset."
        )
    members = native["members"]
    if (
        not 1 <= len(members) <= MAX_TILES
        or sum(x["bytes"] for x in members) > MAX_AGGREGATE_BYTES
    ):
        raise ValueError("DNR native tile set exceeds resource budget.")
    paths = [
        extract_member(
            native_zip,
            x,
            work
            / ("native-" + str(i) + PurePosixPath(x["member"]).suffix.lower()),
        )
        for i, x in enumerate(members)
    ]
    if len({x["sha256"] for x in members}) != len(members):
        raise ValueError("Duplicate DNR native tile bytes.")
    try:
        headers = [regional.native_header(path, decode=True) for path in paths]
    except (ValueError, ProjError) as error:
        raise ValueError(
            "DNR native CRS or coordinate validation failed; authoritative file review required: "
            + str(error)[:240]
        ) from error
    if (
        len({h["crs_wkt"] for h in headers}) != 1
        or sum(h["points"] for h in headers) > MAX_NATIVE_POINTS
    ):
        raise ValueError(
            "DNR native CRS conflict or aggregate point budget exceeded."
        )
    metadata_crs = [
        verify_fgdc_crs(xml.read_bytes(), h["crs_wkt"]) for h in headers
    ]
    if not unary_union([box(*h["bbox"]) for h in headers]).covers(box(*bbox)):
        raise ValueError("DNR native bounds do not cover the approved AOI.")
    return paths, {
        "manifest": selected,
        "metadata_archive": meta,
        "native_archive": native,
        "native_headers": headers,
        "metadata_crs_crosscheck": metadata_crs,
        "source_association": "official_catalog_dataset_association",
        "research_approval": False,
        "qualification": "Date metadata, original bytes, embedded coordinate reference and native bounds verified; exact crop and scientific execution remain separate.",
    }


def read_review(path):
    if path is None:
        return None
    if not 0 < path.stat().st_size <= 512 * 1024:
        raise ValueError("Review file exceeds byte budget.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--preview",
        type=Path,
        required=True,
        help="Agent source-preview.json containing DNR provider diagnostics",
    )
    p.add_argument("--project", required=True)
    p.add_argument("--metadata-id", required=True)
    p.add_argument("--point-id", required=True)
    p.add_argument("--metadata-member")
    p.add_argument("--observation-review", type=Path)
    p.add_argument("--crs-review", type=Path)
    p.add_argument("--crs-evidence", type=Path)
    p.add_argument("--tile-crs-review", type=Path, action="append")
    p.add_argument("--tile-crs-evidence", type=Path, action="append")
    p.add_argument("--confirm-provider-association", action="store_true")
    args = p.parse_args()
    preview = read_review(args.preview)
    matches = [
        row
        for action in preview["actions"]
        if action["mode"] == "native_lidar"
        for diagnostic in action.get("provider_diagnostics", [])
        if diagnostic.get("provider") == dnr.PROVIDER
        for row in diagnostic.get("projects", [])
        if row["project"] == args.project
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one reviewed DNR project in source preview."
        )
    row = matches[0]
    identity = preview["identity"]
    if (
        row["bbox"] != preview["bbox"]
        or row["requested_start"] != identity["lidar_start"]
        or row["requested_end"] != identity["lidar_end"]
    ):
        raise ValueError(
            "DNR project review differs from original scientific request."
        )
    with client() as session:
        result = register_reviewed(
            session,
            row,
            metadata_id=args.metadata_id,
            point_id=args.point_id,
            confirm=args.confirm_provider_association,
            metadata_member=args.metadata_member,
            observation_review=read_review(args.observation_review),
            crs_review=read_review(args.crs_review),
            crs_evidence=args.crs_evidence,
            crs_reviews=[read_review(p) for p in args.tile_crs_review]
            if args.tile_crs_review
            else None,
            crs_evidences=args.tile_crs_evidence,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
