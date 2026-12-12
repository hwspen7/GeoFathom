"""Washington DNR public LiDAR catalog and bounded original archive transport.

Portal query evidence is provisional: neither a project name nor an AOI
intersection proves observation dates, native coverage, or CRS. Do not expose
these records as approved native-lidar candidates.
"""

from datetime import date
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import time
from urllib.parse import urlencode
import zipfile

import httpx

from intelligence.research_discovery import _bbox
from orchestration.reproducibility import canonical_hash
from .research_acquisition import PublicResponseError, _stream

BASE = "https://lidarportal.dnr.wa.gov/"
PROVIDER = "washington_dnr"
# Broad service region, only a dispatch hint; not a coverage assertion.
REGION = (-125.5, 45.0, -116.0, 49.5)
MAX_JSON = 8 * 1024**2
MAX_PROJECTS = 10000
MAX_DATASETS = 50000
MAX_QUERY_ROWS = 1000
MAX_MATCHES = 12
MAX_BYTES = 512 * 1024**2
MAX_MEMBERS = 64
MAX_EXPANDED = 1024**3
MAX_METADATA_EXPANDED = 32 * 1024**2


def applies(bbox):
    w, s, e, n = _bbox(bbox)
    return w < REGION[2] and e > REGION[0] and s < REGION[3] and n > REGION[1]


def query_geometry(bbox):
    w, s, e, n = _bbox(bbox)
    # Portal rounds to four decimal places. Expand the discovery rectangle
    # outward only; the actual research polygon is never changed.
    w, s = math.floor(w * 10000) / 10000, math.floor(s * 10000) / 10000
    e, n = math.ceil(e * 10000) / 10000, math.ceil(n * 10000) / 10000
    return {
        "type": "Polygon",
        "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
    }


def _id(value):
    if type(value) not in (str, int) or not re.fullmatch(
        r"[0-9]{1,12}", str(value)
    ):
        raise ValueError("Invalid DNR dataset identity.")
    return str(value)


def _integer(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,15}", value):
        return int(value)
    raise ValueError("Invalid DNR catalog count or byte estimate.")


def _json(session, endpoint, *, geometry=None):
    if endpoint not in ("project", "query"):
        raise ValueError("Unsupported DNR catalog endpoint.")
    method = "GET" if geometry is None else "POST"
    data = (
        None
        if geometry is None
        else {"geojson": json.dumps(geometry, separators=(",", ":"))}
    )
    url = BASE + endpoint
    headers = {"Accept-Encoding": "identity"}
    deadline = time.monotonic() + 30
    raw = bytearray()
    with session.stream(
        method,
        url,
        data=data,
        headers=headers,
        follow_redirects=False,
        timeout=httpx.Timeout(20.0, connect=8.0),
    ) as response:
        if response.status_code != 200:
            raise PublicResponseError(response.status_code, url)
        if (
            response.headers.get("content-encoding", "identity").lower()
            != "identity"
        ):
            raise ValueError("Unexpected encoded DNR catalog response.")
        for chunk in response.iter_raw():
            raw.extend(chunk)
            if len(raw) > MAX_JSON or time.monotonic() > deadline:
                raise ValueError(
                    "DNR catalog response exceeds resource budget."
                )
    doc = json.loads(raw)
    if not isinstance(doc, list):
        raise ValueError("Unexpected DNR catalog schema.")
    return doc, sha256(raw).hexdigest()


def catalog_rows(projects, rows, bbox, start, end):
    """Join only provider-published dataset IDs; year labels are hints."""
    if not isinstance(start, date) or not isinstance(end, date) or start > end:
        raise ValueError("Invalid requested acquisition interval.")
    if len(projects) > MAX_PROJECTS or len(rows) > MAX_QUERY_ROWS:
        raise ValueError("DNR catalog exceeds entry budget.")
    index = {}
    for p in projects:
        name = p["name"]
        datasets = p["datasets"]
        if (
            not isinstance(name, str)
            or not 0 < len(name) <= 250
            or not isinstance(datasets, list)
        ):
            raise ValueError("Invalid DNR project record.")
        for d in datasets:
            key = _id(d["ID"])
            if key in index or len(index) >= MAX_DATASETS:
                raise ValueError("Ambiguous or excessive DNR dataset IDs.")
            index[key] = (name, d["name"])
    by_project = {}
    seen = set()
    for row in rows:
        key = _id(row["dataset_id"])
        if key in seen:
            raise ValueError("Ambiguous DNR AOI result identity.")
        seen.add(key)
        if key not in index:
            continue
        project, kind = index[key]
        if not isinstance(kind, str) or not isinstance(
            row["dataset_name"], str
        ):
            raise ValueError("Invalid DNR dataset type.")
        if kind.strip().casefold() != row["dataset_name"].strip().casefold():
            raise ValueError("DNR project and AOI result types disagree.")
        kind = kind.strip().casefold()
        if kind not in ("metadata", "point cloud"):
            continue
        files, size = _integer(row["files"]), _integer(row["bytes"])
        if files <= 0 or size <= 0:
            continue
        by_project.setdefault(project, []).append(
            {
                "dataset_id": key,
                "dataset_name": kind,
                "files": files,
                "estimated_bytes": size,
            }
        )
    result = []
    for project, datasets in by_project.items():
        if not any(d["dataset_name"] == "point cloud" for d in datasets):
            continue
        years = sorted(
            set(
                int(y)
                for y in re.findall(
                    r"(?<![0-9])(?:19|20)[0-9]{2}(?![0-9])", project
                )
            )
        )
        hint = any(start.year <= y <= end.year for y in years)
        record = {
            "provider": PROVIDER,
            "project": project,
            "datasets": sorted(datasets, key=lambda d: d["dataset_id"]),
            "bbox": list(_bbox(bbox)),
            "requested_start": str(start),
            "requested_end": str(end),
            "label_years": years,
            "label_matches_requested_year": hint,
            "acquisition_dates_verified": False,
            "native_coverage_verified": False,
            "crs_verified": False,
            "execution_authorized": False,
        }
        result.append(record)
    result.sort(
        key=lambda r: (not r["label_matches_requested_year"], r["project"])
    )
    return result[:MAX_MATCHES]


def discover(session, bbox, start, end):
    if not applies(bbox):
        return {
            "provider": PROVIDER,
            "status": "outside_service_region",
            "projects": [],
            "execution_authorized": False,
        }
    try:
        projects, project_hash = _json(session, "project")
        rows, query_hash = _json(
            session, "query", geometry=query_geometry(bbox)
        )
        matches = catalog_rows(projects, rows, bbox, start, end)
        return {
            "provider": PROVIDER,
            "status": "native_archive_discovered_unverified"
            if matches
            else "no_matching_native_archive",
            "projects": matches,
            "project_response_sha256": project_hash,
            "query_response_sha256": query_hash,
            "query_geometry": query_geometry(bbox),
            "exhaustive": False,
            "execution_authorized": False,
            "qualification": "Public catalog intersection and archive estimates only. Verify actual observation dates, native coverage, CRS and vertical datum before admission.",
        }
    except (
        PublicResponseError,
        httpx.HTTPError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
    ) as exc:
        from .provider_health import classify_failure

        return {
            "provider": PROVIDER,
            **classify_failure(exc),
            "projects": [],
            "execution_authorized": False,
        }


def archive_members(path, kind):
    """Validate and hash ZIP members without extracting arbitrary paths."""
    required = (
        {".las", ".laz"}
        if kind == "point cloud"
        else {".pdf", ".xml", ".txt", ".html", ".htm"}
    )
    members = []
    with zipfile.ZipFile(path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        expansion_limit = (
            MAX_EXPANDED if kind == "point cloud" else MAX_METADATA_EXPANDED
        )
        if (
            not infos
            or len(infos) > MAX_MEMBERS
            or sum(i.file_size for i in infos) > expansion_limit
        ):
            raise ValueError("DNR archive expansion budget exceeded.")
        seen = set()
        for i in infos:
            p = PurePosixPath(i.filename)
            if (
                p.is_absolute()
                or ".." in p.parts
                or "\\" in i.filename
                or ":" in i.filename
                or i.flag_bits & 1
                or stat.S_ISLNK(i.external_attr >> 16)
                or i.filename.casefold() in seen
            ):
                raise ValueError("Unsafe or ambiguous DNR archive member.")
            seen.add(i.filename.casefold())
            if p.suffix.lower() not in required:
                continue
            h = sha256()
            count = 0
            with z.open(i) as stream:
                first = stream.read(5)
                if kind == "point cloud" and first[:4] != b"LASF":
                    raise ValueError("DNR native file lacks LAS signature.")
                if p.suffix.lower() == ".pdf" and first != b"%PDF-":
                    raise ValueError("DNR metadata lacks PDF signature.")
                h.update(first)
                count += len(first)
                while block := stream.read(1024**2):
                    count += len(block)
                    if count > i.file_size:
                        raise ValueError("DNR member exceeds declared size.")
                    h.update(block)
            if not count or count != i.file_size:
                raise ValueError("DNR member size differs from ZIP metadata.")
            members.append(
                {"member": i.filename, "bytes": count, "sha256": h.hexdigest()}
            )
    if not members:
        raise ValueError("DNR archive lacks expected native or metadata files.")
    return members


def download(
    session, reviewed, dataset_id, output, *, confirm=False, max_bytes=MAX_BYTES
):
    """Requery exact project and AOI; acquire only expressly approved archives."""
    if confirm is not True:
        raise ValueError(
            "Explicit DNR archive acquisition approval is required."
        )
    dataset_id = _id(dataset_id)
    bbox = reviewed["bbox"]
    start, end = date.fromisoformat(
        reviewed["requested_start"]
    ), date.fromisoformat(reviewed["requested_end"])
    current = discover(session, bbox, start, end)
    if reviewed not in current["projects"]:
        raise ValueError("Reviewed DNR catalog row changed or is unavailable.")
    rows = [d for d in reviewed["datasets"] if d["dataset_id"] == dataset_id]
    if len(rows) != 1:
        raise ValueError(
            "Requested DNR dataset is not in the reviewed project."
        )
    row = rows[0]
    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_BYTES:
        raise ValueError("Invalid DNR archive transfer budget.")
    if row["estimated_bytes"] > max_bytes:
        raise ValueError("DNR archive exceeds transfer budget.")
    url = (
        BASE
        + "download?"
        + urlencode(
            {
                "geojson": json.dumps(
                    query_geometry(bbox), separators=(",", ":")
                ),
                "ids": dataset_id,
            }
        )
    )
    output = Path(output)
    if output.exists():
        raise FileExistsError("DNR archive output already exists.")
    created = False
    try:
        # The production public-source client disables redirects. Do not
        # permit callers to redirect this approved origin to another host.
        if session.follow_redirects:
            raise ValueError("DNR acquisition requires redirects disabled.")
        with output.open("xb") as stream:
            created = True
            size, checksum = _stream(
                session, url, max_bytes, stream, attempt_seconds=180
            )
        members = archive_members(output, row["dataset_name"])
        return {
            "provider": PROVIDER,
            "dataset_id": dataset_id,
            "dataset_name": row["dataset_name"],
            "project": reviewed["project"],
            "source_url": url,
            "bytes": size,
            "sha256": checksum,
            "members": members,
            "reviewed_catalog_sha256": canonical_hash(reviewed),
            "execution_authorized": False,
            "native_crs_verified": False,
            "acquisition_dates_verified": False,
            "research_approval": False,
        }
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
