"""Independent USGS TNM LAZ discovery with strict observation-time evidence.

Catalog publication timestamps and filenames never establish acquisition dates.
Only allowlisted USGS data and vendor metadata origins can be accessed.
"""

from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
import time
import logging
from io import BytesIO, StringIO
import csv
from pathlib import PurePosixPath
import hashlib
import json
import re
from urllib.parse import urlencode, urlsplit, parse_qsl
from xml.etree import ElementTree as ET

from .research_acquisition import _stream, MAX_METADATA
from orchestration.reproducibility import canonical_hash

API = "https://tnmaccess.nationalmap.gov/api/v1/products"
WESM_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/metadata/WESM.csv"
WESM_MAX_BYTES = 32 * 1024**2
# Full native LAZ transfer is a distinct resource class from metadata and
# raster bands. Scientific crop/point-count limits remain independently enforced.
NATIVE_LAZ_MAX_BYTES = 1024**3
NATIVE_LAZ_DISK_RESERVE = 256 * 1024**2
NATIVE_LAZ_TOTAL_SECONDS = 1800
NATIVE_LAZ_PROGRESS_SECONDS = 10
NATIVE_LAZ_HASH_BLOCK = 1024**2
NATIVE_LAZ_ATTEMPTS = 3
NATIVE_LAZ_READ_TIMEOUT_SECONDS = 90
NATIVE_LAZ_CACHE_ENTRIES = 8
LOG = logging.getLogger(__name__)
DIRECTORY_PREFIX = "StagedProducts/Elevation/metadata/"
DATA_PREFIXES = {
    "rockyweb.usgs.gov": "/vdelivery/Datasets/Staged/Elevation/LPC/",
    "prd-tnm.s3.amazonaws.com": "/StagedProducts/Elevation/LPC/",
}
METADATA_PREFIXES = {
    "thor-f5.er.usgs.gov": "/ngtoc/metadata/waf/elevation/lidar_point_cloud/",
    "rockyweb.usgs.gov": "/vdelivery/Datasets/Staged/Elevation/",
    "prd-tnm.s3.amazonaws.com": "/StagedProducts/Elevation/",
}


def trusted_url(value, prefixes, suffix):
    if not isinstance(value, str) or len(value) > 2048:
        raise ValueError("Missing registered USGS source URL.")
    u = urlsplit(value)
    if (
        u.scheme != "https"
        or u.netloc not in prefixes
        or u.query
        or u.fragment
        or not u.path.startswith(prefixes.get(u.netloc, "!"))
        or not u.path.lower().endswith(suffix)
        or not re.fullmatch(r"/[A-Za-z0-9_./-]+", u.path)
        or any(part in ("", ".", "..") for part in u.path.split("/")[1:])
    ):
        raise ValueError("USGS source URL outside registered origin or path.")
    return value


def describe_url(value):
    """Describe rejected public URL structure without credentials or query."""
    if not isinstance(value, str):
        return "missing"
    try:
        u = urlsplit(value)
        path = (
            u.path[:350]
            if re.fullmatch(r"[A-Za-z0-9_./%-]*", u.path)
            else "[noncanonical path]"
        )
        return f"scheme={u.scheme}, host={u.hostname}, path={path}, query_present={bool(u.query)}"
    except ValueError:
        return "malformed URL"


def registered_download_aliases(item):
    # TNM publishes multiple aliases for a download. Validate each alias,
    # do not let a stale primary link mask a valid registered alternative.
    urls = item.get("urls")
    fields = [
        ("downloadLazURL", item.get("downloadLazURL")),
        ("downloadURL", item.get("downloadURL")),
        ("urls.LAZ", urls.get("LAZ") if isinstance(urls, dict) else None),
    ]
    valid = set()
    rejected = []
    for name, value in fields:
        if not value:
            continue
        try:
            valid.add(trusted_url(value, DATA_PREFIXES, ".laz"))
        except ValueError:
            rejected.append(name + ": " + describe_url(value))
    if not valid:
        raise ValueError(
            "No registered LAZ download alias: " + "; ".join(rejected)
        )
    # Equivalent mirror links must identify the same tile, never a different
    # scientific source. Prefer the registered Rockyweb origin when present.
    # Match the complete native object key relative to the registered roots;
    # matching a filename alone cannot prove equivalence across work units.
    relative = {
        urlsplit(u).path[len(DATA_PREFIXES[urlsplit(u).netloc]) :]
        for u in valid
    }
    if len(relative) != 1:
        raise ValueError("Conflicting USGS LAZ download identities.")
    return sorted(
        valid, key=lambda u: (urlsplit(u).hostname != "rockyweb.usgs.gov", u)
    )


def registered_download(item):
    return registered_download_aliases(item)[0]


def _bytes(session, url):
    buf = BytesIO()
    _stream(session, url, MAX_METADATA, buf)
    return buf.getvalue()


def _date(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{8}", value):
        raise ValueError("Missing exact vendor observation date.")
    return date(int(value[:4]), int(value[4:6]), int(value[6:]))


def observation_interval(xml):
    # No DTD/entity expansion, no guessed publication or processing dates.
    if re.search(br"<!\s*(DOCTYPE|ENTITY)", xml, re.IGNORECASE):
        raise ValueError("Unsupported vendor metadata declaration.")
    root = ET.fromstring(xml)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    time = root.find("./idinfo/timeperd")
    if (
        time is None
        or "ground condition" not in (time.findtext("current") or "").casefold()
    ):
        raise ValueError(
            "Vendor metadata does not establish ground observation time."
        )
    spans = []
    for rng in time.findall("./timeinfo/rngdates"):
        spans.append(
            (_date(rng.findtext("begdate")), _date(rng.findtext("enddate")))
        )
    for single in time.findall(".//sngdate"):
        day = _date(single.findtext("caldate"))
        spans.append((day, day))
    if not spans or any(a > b for a, b in spans):
        raise ValueError("Missing or inverted vendor observation interval.")
    return min(a for a, b in spans), max(b for a, b in spans)


def metadata_directory(value):
    """Recognize only the documented TNM public metadata directory form."""
    if not isinstance(value, str) or len(value) > 2048:
        raise ValueError("Missing registered USGS metadata directory.")
    u = urlsplit(value)
    if (
        u.scheme != "https"
        or u.netloc != "prd-tnm.s3.amazonaws.com"
        or u.path != "/index.html"
        or u.fragment
    ):
        raise ValueError("Unregistered USGS metadata directory origin.")
    pairs = parse_qsl(u.query, keep_blank_values=True, strict_parsing=True)
    if len(pairs) != 1 or pairs[0][0] != "prefix":
        raise ValueError("USGS metadata directory must have only one prefix.")
    prefix = pairs[0][1].rstrip("/")
    if not prefix.startswith(DIRECTORY_PREFIX):
        raise ValueError("USGS metadata directory outside registered prefix.")
    parts = prefix[len(DIRECTORY_PREFIX) :].split("/")
    if len(parts) != 2 or any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,220}", x) or ".." in x
        for x in parts
    ):
        raise ValueError(
            "USGS metadata directory lacks a valid project and work unit."
        )
    return tuple(parts)


def laz_work_unit(href):
    """Identify the project/work unit from an already validated LAZ path."""
    u = urlsplit(href)
    path = u.path[len(DATA_PREFIXES[u.netloc]) :].strip("/").split("/")
    if len(path) != 5 or path[0] != "Projects" or path[3].lower() != "laz":
        raise ValueError(
            "USGS LAZ path does not identify a project and work unit."
        )
    return path[1], path[2]


def load_wesm(session):
    """Fetch the official, bounded work-unit register once per discovery."""
    out = BytesIO()
    _stream(session, WESM_URL, WESM_MAX_BYTES, out)
    reader = csv.DictReader(StringIO(out.getvalue().decode("utf-8-sig")))
    required = {
        "project",
        "workunit",
        "collect_start",
        "collect_end",
        "lpc_link",
    }
    if not reader.fieldnames or not required <= {
        str(x).strip().lower() for x in reader.fieldnames
    }:
        raise ValueError(
            "WESM register lacks authoritative work-unit date fields."
        )
    rows = []
    for raw in reader:
        if len(rows) >= 100_000:
            raise ValueError("WESM register exceeds row budget.")
        if None in raw:
            raise ValueError("Malformed WESM CSV row.")
        rows.append(
            {k.strip().lower(): (v or "").strip() for k, v in raw.items()}
        )
    return rows


def _registered_lpc_directory(value, project, unit):
    if not isinstance(value, str) or not value:
        return False
    u = urlsplit(value)
    if u.scheme not in ("http", "https") or u.fragment:
        return False
    if u.netloc == "rockyweb.usgs.gov" and not u.query:
        base = DATA_PREFIXES[u.netloc] + "Projects/" + project + "/" + unit
        return u.path.rstrip("/").casefold() in {
            base.casefold(),
            (base + "/LAZ").casefold(),
        }
    if (
        u.netloc == "prd-tnm.s3.amazonaws.com"
        and not u.query
        and u.path != "/index.html"
    ):
        base = DATA_PREFIXES[u.netloc] + "Projects/" + project + "/" + unit
        return u.path.rstrip("/").casefold() in {
            base.casefold(),
            (base + "/LAZ").casefold(),
        }
    if u.netloc == "prd-tnm.s3.amazonaws.com" and u.path == "/index.html":
        try:
            pairs = parse_qsl(
                u.query, keep_blank_values=True, strict_parsing=True
            )
        except ValueError:
            return False
        base = "StagedProducts/Elevation/LPC/Projects/" + project + "/" + unit
        return (
            len(pairs) == 1
            and pairs[0][0] == "prefix"
            and pairs[0][1].rstrip("/").casefold()
            in {base.casefold(), (base + "/LAZ").casefold()}
        )
    return False


def wesm_collection_date(value):
    """Accept only complete, unambiguous year-first WESM calendar dates.

    The public CSV uses YYYY/MM/DD as well as ISO YYYY-MM-DD. Do not
    infer missing precision, reinterpret month/day order or substitute a
    publication date. Preserve the source string in the evidence receipt.
    """
    if not isinstance(value, str):
        raise ValueError("Missing WESM collection date.")
    match = re.fullmatch(
        r"([0-9]{4})([-/])([0-9]{2})\2([0-9]{2})", value.strip()
    )
    if not match:
        raise ValueError(
            "WESM collection date must be YYYY/MM/DD or YYYY-MM-DD."
        )
    try:
        return date(int(match[1]), int(match[3]), int(match[4]))
    except ValueError as error:
        raise ValueError("Invalid WESM collection calendar date.") from error


def work_unit_evidence(session, metadata, href, cache):
    project, unit = metadata_directory(metadata)
    data_project, data_unit = laz_work_unit(href)
    names_match = (project.casefold(), unit.casefold()) == (
        data_project.casefold(),
        data_unit.casefold(),
    )
    if "rows" not in cache:
        cache["rows"] = load_wesm(session)
    # A historical alias is acceptable ONLY when the same authoritative
    # WESM record explicitly binds both actual directories. Never normalize
    # arbitrary project names or infer acquisition dates from file names.
    rows = []
    data_links = []
    for row in cache["rows"]:
        if not _registered_lpc_directory(
            row.get("lpc_link"), data_project, data_unit
        ):
            continue
        data_links.append(row)
        name_match = (
            row.get("project", "").casefold(),
            row.get("workunit", "").casefold(),
        ) == (project.casefold(), unit.casefold())
        try:
            meta_pair = metadata_directory(row.get("metadata_link"))
            metadata_match = tuple(x.casefold() for x in meta_pair) == (
                project.casefold(),
                unit.casefold(),
            )
        except (ValueError, TypeError):
            metadata_match = False
        if (names_match and name_match) or metadata_match:
            rows.append(row)
    if len(rows) != 1:
        if not names_match and not rows:
            raise ValueError(
                "USGS metadata directory and LAZ work unit differ; no unique authoritative WESM alias binding. Metadata: "
                + project
                + "/"
                + unit
                + "; LAZ: "
                + data_project
                + "/"
                + data_unit
            )
        raise ValueError(
            "WESM does not uniquely bind the project, work unit and point-cloud directory. Project: "
            + project
            + "/"
            + unit
            + "; exact LPC link matches: "
            + str(len(data_links))
            + "; verified rows: "
            + str(len(rows))
        )
    row = rows[0]
    fields = (
        "project",
        "workunit",
        "project_id",
        "workunit_id",
        "collect_start",
        "collect_end",
        "lpc_link",
        "metadata_link",
        "horiz_crs",
        "vert_crs",
        "geoid",
        "ql",
        "p_method",
    )
    evidence = {k: row.get(k, "") for k in fields}
    lo, hi = wesm_collection_date(
        evidence["collect_start"]
    ), wesm_collection_date(evidence["collect_end"])
    if lo > hi:
        raise ValueError("WESM work-unit observation interval is inverted.")
    # Hash the stable, selected record rather than the daily updated national
    # table, so unrelated projects cannot invalidate the approved source.
    return (
        lo,
        hi,
        {
            "metadata_href": WESM_URL,
            "metadata_sha256": canonical_hash(evidence),
            "metadata_digest_kind": "canonical_work_unit_record_sha256",
            "metadata_directory": metadata,
            "work_unit_evidence": evidence,
            "time_semantics": "usgs_wesm_work_unit_collection_interval",
        },
    )


class ObservationOutsideInterval(ValueError):

    def __init__(self, lo, hi, bounds):
        self.lo = lo
        self.hi = hi
        self.bounds = bounds
        super().__init__(
            "Vendor observation interval not fully inside approved dates: "
            + lo.isoformat()
            + " to "
            + hi.isoformat()
        )


def manifest(
    session, item, bbox, start, end, *, wesm_cache=None, allow_partial=False
):
    from intelligence.research_discovery import _bbox

    if item.get("format", "").upper() != "LAZ":
        raise ValueError("USGS product is not a native LAZ.")
    aliases = registered_download_aliases(item)
    href = aliases[0]
    uid = PurePosixPath(urlsplit(href).path).stem
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,220}", uid)
        or ".." in uid
    ):
        raise ValueError("Invalid USGS point cloud identity.")
    metadata = item.get("vendorMetaUrl")
    b = item["boundingBox"]
    w, s, e, n = _bbox([b["minX"], b["minY"], b["maxX"], b["maxY"]])
    aw, as_, ae, an = _bbox(bbox)
    complete = w <= aw < ae <= e and s <= as_ < an <= n
    intersects = min(e, ae) > max(w, aw) and min(n, an) > max(s, as_)
    if not complete and (not allow_partial or not intersects):
        raise ValueError("USGS tile metadata does not cover the original AOI.")
    if isinstance(metadata, str) and urlsplit(metadata).path == "/index.html":
        lo, hi, proof = work_unit_evidence(
            session,
            metadata,
            href,
            wesm_cache if wesm_cache is not None else {},
        )
    else:
        try:
            metadata = trusted_url(metadata, METADATA_PREFIXES, ".xml")
        except ValueError as error:
            raise ValueError(
                "vendorMetaUrl: " + str(error) + " " + describe_url(metadata)
            ) from error
        meta_name = PurePosixPath(urlsplit(metadata).path).stem
        if meta_name not in (uid, uid + "_meta", uid + "_metadata"):
            raise ValueError(
                "Vendor metadata does not identify the selected LAZ tile."
            )
        xml = _bytes(session, metadata)
        lo, hi = observation_interval(xml)
        proof = {
            "metadata_href": metadata,
            "metadata_sha256": hashlib.sha256(xml).hexdigest(),
            "metadata_digest_kind": "vendor_xml_bytes_sha256",
            "time_semantics": "vendor_ground_condition_observation_interval",
        }
    if not start <= lo <= hi <= end:
        raise ObservationOutsideInterval(lo, hi, [w, s, e, n])
    result = {
        "schema": "geofathom-usgs-tnm-lidar-1",
        "collection": "usgs-tnm-laz",
        "item": uid,
        "role": "data",
        "href": href,
        "quantity": "point_cloud",
        **({"download_aliases": aliases} if len(aliases) > 1 else {}),
        "start_datetime": lo.isoformat() + "T00:00:00Z",
        "end_datetime": hi.isoformat() + "T23:59:59Z",
        **proof,
        "bbox": [w, s, e, n],
        "qualification": "Authoritative tile or work-unit observation interval and native bytes; independent accuracy not attested.",
    }
    return {**result, "manifest_sha256": canonical_hash(result)}


def discover(session, bbox, start, end):
    from intelligence.research_discovery import _bbox

    w, s, e, n = _bbox(bbox)
    if e - w > 3 or n - s > 3:
        raise ValueError("USGS catalog AOI exceeds spatial budget.")
    query = {
        "datasets": "Lidar Point Cloud (LPC)",
        "prodFormats": "LAZ",
        "bbox": ",".join(map(str, bbox)),
        "max": 24,
        "outputFormat": "JSON",
    }

    def page(bounds):
        params = {**query, "bbox": ",".join(map(str, bounds))}
        # TNM may return a malformed success response or ignore its requested
        # page size. Retry malformed responses only, with a strict byte cap
        # (_bytes), row cap and finite attempt count. Never bypass HTTP errors.
        for attempt in range(3):
            try:
                doc = json.loads(_bytes(session, API + "?" + urlencode(params)))
            except (json.JSONDecodeError, UnicodeDecodeError):
                reason = "invalid JSON"
            else:
                rows = doc.get("items") if isinstance(doc, dict) else None
                if isinstance(rows, list):
                    if len(rows) > 100:
                        raise ValueError(
                            f"Invalid or unbounded USGS product page: {len(rows)} rows; hard limit 100."
                        )
                    if all(isinstance(row, dict) for row in rows):
                        return rows
                    reason = "non-object product record"
                else:
                    reason = "missing items list"
            LOG.warning(
                "USGS catalog response rejected (attempt %s/3): %s",
                attempt + 1,
                reason,
            )
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        raise ValueError(
            "Invalid or unbounded USGS product page: "
            + reason
            + " after 3 attempts."
        )

    items = page(bbox)
    queries = [{"mode": "exact_aoi", "catalog_items": len(items)}]
    if not items:
        # Some service indexes suppress tiny-envelope searches. Bounded
        # neighborhood discovery is catalog retrieval only. All candidates
        # below are still verified against the ORIGINAL bbox and dates.
        for pad in (0.01, 0.05):
            bounds = [
                max(-180, w - pad),
                max(-90, s - pad),
                min(180, e + pad),
                min(90, n + pad),
            ]
            if bounds[2] - bounds[0] > 3 or bounds[3] - bounds[1] > 3:
                continue
            try:
                rows = page(bounds)
                queries.append(
                    {
                        "mode": "expanded_catalog_envelope",
                        "padding_degrees": pad,
                        "catalog_items": len(rows),
                    }
                )
                items.extend(rows)
                if rows:
                    break
            except (ValueError, OSError) as error:
                queries.append(
                    {
                        "mode": "expanded_catalog_envelope",
                        "padding_degrees": pad,
                        "status": "unavailable",
                        "reason": str(error)[:180],
                    }
                )
    candidates = {}
    coverage_tiles = {}
    alternatives = []
    rejected = []
    wesm_cache = {}
    from .research_acquisition import PublicResponseError
    import httpx

    for item in items:
        try:
            row = manifest(
                session,
                item,
                bbox,
                start,
                end,
                wesm_cache=wesm_cache,
                allow_partial=True,
            )
            row = {**row, "id": row["item"]}
            coverage_tiles[row["id"]] = {"manifest": row, "bbox": row["bbox"]}
            a, b, c, d = row["bbox"]
            if a <= w and b <= s and c >= e and d >= n:
                candidates[row["id"]] = row
            else:
                rejected.append(
                    {
                        "id": row["id"],
                        "reason": "USGS tile metadata does not cover the original AOI; eligible only for a verified same-survey union.",
                    }
                )
        except ObservationOutsideInterval as error:
            alternatives.append(
                {
                    "id": str(item.get("sourceId", "unknown"))[:100],
                    "start": error.lo.isoformat(),
                    "end": error.hi.isoformat(),
                    "bbox": error.bounds,
                    "requires_new_date_approval": True,
                }
            )
            rejected.append(
                {
                    "id": str(item.get("sourceId", "unknown"))[:100],
                    "reason": str(error),
                }
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            ET.ParseError,
            httpx.HTTPError,
            PublicResponseError,
        ) as error:
            rejected.append(
                {
                    "id": str(item.get("sourceId", "unknown"))[:100]
                    if isinstance(item, dict)
                    else None,
                    "reason": str(error)[:1800],
                }
            )
    return {
        "candidates": list(candidates.values()),
        "rejected": rejected,
        "coverage_tiles": list(coverage_tiles.values()),
        "alternative_dates": alternatives,
        "attempt": {
            "mode": "usgs_tnm_vendor_metadata",
            "catalog_items": len(items),
            "queries": queries,
            "exhaustive": False,
        },
    }


def retry_delay(error, attempt):
    """Honor server cooldowns; never shorten a valid Retry-After."""
    fallback = min(30, 5 * 2**attempt)
    raw = getattr(error, "retry_after", None)
    if not isinstance(raw, str) or len(raw) > 128:
        return fallback
    raw = raw.strip()
    if re.fullmatch(r"[0-9]{1,12}", raw):
        return max(fallback, int(raw))
    try:
        stamp = parsedate_to_datetime(raw)
        if stamp.tzinfo is None:
            return fallback
        return max(
            fallback, (stamp - datetime.now(timezone.utc)).total_seconds()
        )
    except (ValueError, TypeError, OverflowError):
        return fallback


def native_laz_budget(path):
    """Use a finite disk-backed transfer allowance with reserved free space."""
    import shutil
    from pathlib import Path

    free = shutil.disk_usage(Path(path).parent).free
    limit = min(NATIVE_LAZ_MAX_BYTES, free - NATIVE_LAZ_DISK_RESERVE)
    if limit <= 0:
        raise ValueError(
            f"Insufficient disk space for native LAZ: {free} bytes free; {NATIVE_LAZ_DISK_RESERVE} bytes reserved."
        )
    return limit


def _strong_etag(value):
    # HTTP strong validators alone permit byte concatenation across responses.
    return (
        value
        if isinstance(value, str)
        and len(value) <= 256
        and re.fullmatch(r'"[!#-~]+"', value)
        else None
    )


def _content_length(response):
    raw = response.headers.get("content-length")
    if raw is None:
        return None
    if (
        not raw.isascii()
        or not raw.isdecimal()
        or len(raw) > 12
        or int(raw) <= 0
    ):
        raise ValueError("Invalid public response Content-Length.")
    return int(raw)


def _resume_offset(output, state):
    offset = output.seek(0, 2)
    total = state.get("total")
    if not state.get("etag") or total is None or not 0 < offset < total:
        output.seek(0)
        output.truncate()
        state.clear()
        return 0
    return offset


def _native_attempt(session, href, output, limit, state, deadline):
    from .research_acquisition import PublicResponseError

    offset = _resume_offset(output, state)
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers.update({"Range": f"bytes={offset}-", "If-Range": state["etag"]})
    if time.monotonic() >= deadline:
        raise ValueError("USGS native LAZ transfer time budget exhausted.")
    import httpx

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("USGS native LAZ transfer time budget exhausted.")
    # A large native object has a separate inactivity budget from metadata.
    # Keep the shared wall-clock and byte limits in force.
    timeout = httpx.Timeout(
        min(NATIVE_LAZ_READ_TIMEOUT_SECONDS, remaining),
        connect=min(10.0, remaining),
    )
    with session.stream(
        "GET", href, headers=headers, timeout=timeout
    ) as response:
        status = response.status_code
        if status not in (200, 206):
            raise PublicResponseError(
                status, href, retry_after=response.headers.get("Retry-After")
            )
        if (
            response.headers.get("content-encoding", "identity").lower()
            != "identity"
        ):
            raise ValueError("Encoded public responses are not accepted.")
        length = _content_length(response)
        etag = _strong_etag(response.headers.get("etag"))
        if status == 206:
            # Only the requested open-ended suffix of the same representation
            # is legal. Never concatenate an unvalidated partial response.
            match = re.fullmatch(
                r"bytes ([0-9]{1,12})-([0-9]{1,12})/([0-9]{1,12})",
                response.headers.get("content-range", ""),
            )
            if not offset or not match:
                raise ValueError("Unexpected or invalid USGS partial response.")
            first, last, total = map(int, match.groups())
            if (
                first != offset
                or last != total - 1
                or total != state["total"]
                or not etag
                or etag != state["etag"]
                or (length is not None and length != last - first + 1)
            ):
                raise ValueError(
                    "USGS partial response does not match the approved transfer identity or byte range."
                )
        else:
            # A server that ignores Range may return the entire object.
            # Restart from zero, and never mix two representations.
            if offset and etag and etag != state["etag"]:
                raise ValueError(
                    "USGS source representation changed during download."
                )
            if offset and length is not None and length != state["total"]:
                raise ValueError("USGS source length changed during download.")
            output.seek(0)
            output.truncate()
            offset = 0
            total = length
            state.clear()
            state.update(etag=etag, total=total)
        if total is not None and total > limit:
            raise ValueError(
                f"Public response exceeds byte budget: declared {total} bytes; limit {limit} bytes."
            )
        count = offset
        started = time.monotonic()
        next_log = started + NATIVE_LAZ_PROGRESS_SECONDS
        LOG.info(
            "USGS LAZ transfer started: offset=%s total=%s budget=%s",
            offset,
            total,
            limit,
        )
        for block in response.iter_raw():
            now = time.monotonic()
            new_count = count + len(block)
            if new_count > limit:
                raise ValueError(
                    f"Public response exceeds byte budget: received at least {new_count} bytes; limit {limit} bytes."
                )
            if total is not None and new_count > total:
                raise ValueError(
                    "USGS response exceeds its declared representation size."
                )
            if now >= deadline:
                raise ValueError(
                    f"USGS native LAZ transfer time budget exhausted: {count} of {total or 'unknown'} bytes received."
                )
            output.write(block)
            count = new_count
            if now >= next_log:
                LOG.info(
                    "USGS LAZ transfer progress: bytes=%s total=%s MiB/s=%.3f remaining_seconds=%.1f",
                    count,
                    total,
                    (count - offset) / 1024**2 / max(now - started, 0.001),
                    deadline - now,
                )
                next_log = now + NATIVE_LAZ_PROGRESS_SECONDS
        if not count or (total is not None and count != total):
            # A cleanly terminated short response is still an interrupted
            # transfer; a later strong-validator suffix may complete it.
            import httpx

            raise httpx.ReadError("Incomplete public response.")
        if time.monotonic() >= deadline:
            raise ValueError("USGS native LAZ transfer time budget exhausted.")
        output.flush()
        LOG.info("USGS LAZ transfer complete: %s bytes", count)
        return count


def _download_bytes(session, href, path, *, max_bytes=None, deadline=None):
    """Bounded sequential transfer; resume only under a strong HTTP validator.

    All attempts share one wall-clock budget. A healthy slow transfer is not
    artificially interrupted by a shorter per-attempt deadline. Incomplete
    output is never returned, and is removed after a terminal failure.
    """
    import httpx
    from .research_acquisition import PublicResponseError
    from pathlib import Path

    path = Path(path)
    if path.exists():
        raise FileExistsError(str(path))
    limit = native_laz_budget(path)
    if max_bytes is not None:
        if (
            type(max_bytes) is not int
            or not 0 < max_bytes <= NATIVE_LAZ_MAX_BYTES
        ):
            raise ValueError("Invalid native transfer byte budget.")
        limit = min(limit, max_bytes)
    local_deadline = time.monotonic() + NATIVE_LAZ_TOTAL_SECONDS
    deadline = (
        min(local_deadline, deadline)
        if deadline is not None
        else local_deadline
    )
    history = []
    state = {}
    created = False
    try:
        with path.open("x+b") as output:
            created = True
            for attempt in range(NATIVE_LAZ_ATTEMPTS):
                try:
                    from .provider_health import record

                    started = time.monotonic()
                    count = _native_attempt(
                        session, href, output, limit, state, deadline
                    )
                    record(href, 200, time.monotonic() - started)
                    # Hash exactly the final on-disk representation, including
                    # every resumed byte; no incremental-hash reset ambiguity.
                    output.seek(0)
                    digest = hashlib.sha256()
                    hashed = 0
                    while True:
                        block = output.read(NATIVE_LAZ_HASH_BLOCK)
                        if not block:
                            break
                        hashed += len(block)
                        digest.update(block)
                    if hashed != count:
                        raise ValueError(
                            "USGS native LAZ on-disk byte count differs."
                        )
                    return count, digest.hexdigest(), history
                except (PublicResponseError, httpx.TransportError) as error:
                    record(
                        href,
                        error.status
                        if isinstance(error, PublicResponseError)
                        else 0,
                        time.monotonic() - started,
                    )
                    if isinstance(error, PublicResponseError):
                        if error.status not in (408, 429, 500, 502, 503, 504):
                            raise
                        kind = "http_" + str(error.status)
                    else:
                        kind = "transport_error"
                    # Snapshot the bytes actually present before the resume
                    # check discards an unvalidated partial representation.
                    # Received bytes and reusable bytes are distinct facts.
                    received = output.seek(0, 2)
                    offset = _resume_offset(output, state)
                    delay = retry_delay(error, attempt)
                    remaining = deadline - time.monotonic()
                    if (
                        attempt + 1 >= NATIVE_LAZ_ATTEMPTS
                        or delay + 30 > remaining
                        or delay > 120
                    ):
                        if (
                            isinstance(error, PublicResponseError)
                            and error.status == 429
                        ):
                            raise ValueError(
                                "USGS download rate limited (HTTP 429); approved retry budget exhausted or server cooldown exceeds the budget. Retry after the provider permits access."
                            ) from error
                        if isinstance(error, httpx.TransportError):
                            # Preserve the exception category for reviewed
                            # mirror fallback, but never expose signed URLs.
                            raise type(error)(
                                f"Native point-cloud transfer exhausted after {attempt+1} attempts; "
                                f"{type(error).__name__}; received {received} bytes; "
                                f"validated resume offset {offset}; origin {urlsplit(href).hostname}."
                            ) from error
                        raise
                    event = {
                        "attempt": attempt + 1,
                        "failure": kind,
                        "delay_seconds": delay,
                    }
                    # Keep the established retry receipt for zero-byte HTTP
                    # failures. Partial transfers carry additional evidence
                    # about the bytes received and the validated resume range.
                    if received:
                        event.update(
                            received_bytes=received,
                            validated_resume_bytes=offset,
                        )
                    if offset:
                        event["resume_offset"] = offset
                    history.append(event)
                    LOG.warning("USGS LAZ transfer retry: %s", event)
                    time.sleep(delay)
    except BaseException:
        if created:
            path.unlink(missing_ok=True)
        raise
    raise AssertionError("Unreachable USGS transfer retry state")


def _validate_native(path, current):
    import laspy
    import numpy as np
    from .research_lidar_crs import components, metric_lattice

    with laspy.open(path) as reader:
        h = reader.header
        crs, horizontal, vertical = components(h)
        lattice = metric_lattice(h)
        epsg, datum = horizontal.to_epsg(), vertical.name
        if not h.are_points_compressed or not 0 < h.point_count <= 100_000_000:
            raise ValueError("Unsupported native USGS point cloud header.")
        # The WESM EPSG declarations must agree with the actual LAS header.
        evidence = current.get("work_unit_evidence", {})
        for key, actual in (
            ("horiz_crs", epsg),
            ("vert_crs", vertical.to_epsg()),
        ):
            declared = evidence.get(key, "")
            if re.fullmatch(r"[0-9]+", declared) and int(declared) != actual:
                raise ValueError(
                    "Native USGS CRS conflicts with WESM " + key + "."
                )
        total = 0
        for points in reader.chunk_iterator(100_000):
            if not all(
                np.isfinite(np.asarray(getattr(points, k))).all()
                for k in ("x", "y", "z")
            ):
                raise ValueError("Nonfinite native USGS point coordinates.")
            total += len(points)
        if total != h.point_count:
            raise ValueError("Incomplete native USGS point cloud.")
    return {
        "points": total,
        "horizontal_epsg": epsg,
        "vertical_datum": datum,
        **(
            {"coordinate_normalization": lattice.evidence()}
            if lattice.changed
            else {}
        ),
    }


def native_cache_root():
    from imagery.store import imagery_dir

    return imagery_dir() / ".native-laz-cache"


def _cache_entry(root, current):
    from pathlib import Path

    key = current["manifest_sha256"]
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Invalid native cache manifest identity.")
    return Path(root) / key


def _copy_verified(source, target, expected_size, expected_hash):
    """Exclusive, disk-bounded copy and fresh hash, never trust file mtime."""
    from pathlib import Path

    source = Path(source)
    target = Path(target)
    if (
        source.is_symlink()
        or not source.is_file()
        or source.stat().st_size != expected_size
    ):
        raise ValueError("Native LAZ cache source size or type differs.")
    if type(
        expected_size
    ) is not int or not 0 < expected_size <= native_laz_budget(target):
        raise ValueError("Native LAZ cache copy exceeds disk budget.")
    if not isinstance(expected_hash, str) or not re.fullmatch(
        r"[a-f0-9]{64}", expected_hash
    ):
        raise ValueError("Invalid native LAZ cache digest.")
    created = False
    count = 0
    digest = hashlib.sha256()
    try:
        with source.open("rb") as src, target.open("xb") as dst:
            created = True
            for block in iter(lambda: src.read(NATIVE_LAZ_HASH_BLOCK), b""):
                count += len(block)
                if count > expected_size:
                    raise ValueError("Native LAZ cache source grew.")
                digest.update(block)
                dst.write(block)
        if count != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError("Native LAZ cache digest or byte count differs.")
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise


def _restore_cached(root, current, path, *, validator=None):
    entry = _cache_entry(root, current)
    if not entry.exists():
        return None
    sidecar = entry / "receipt.json"
    source = entry / "source.laz"
    if (
        entry.is_symlink()
        or not entry.is_dir()
        or sidecar.is_symlink()
        or not sidecar.is_file()
        or sidecar.stat().st_size > 1024**2
    ):
        raise ValueError("Invalid native LAZ cache entry.")
    receipt = json.loads(sidecar.read_text(encoding="utf-8"))
    if (
        not isinstance(receipt, dict)
        or any(receipt.get(k) != v for k, v in current.items())
        or receipt.get("research_approval") is not False
    ):
        raise ValueError(
            "Native LAZ cache receipt differs from the freshly verified manifest."
        )
    _copy_verified(
        source, path, receipt.get("bytes"), receipt.get("source_sha256")
    )
    try:
        native = (validator or _validate_native)(path, current)
        if native != receipt.get("native"):
            raise ValueError("Native LAZ cached point metadata differs.")
        return {
            **receipt,
            "cache": {
                "status": "verified_hit",
                "manifest_sha256": current["manifest_sha256"],
            },
        }
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _publish_cache(root, current, path, receipt):
    """Publish a complete receipt/LAZ pair atomically on the cache filesystem.

    The cache is opportunistic: full or unavailable cache storage does not
    invalidate a successful source download. Only complete entries are reused.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import os

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    entry = _cache_entry(root, current)
    from .cache_integrity import state, replace, plain

    if not plain(root, "directory"):
        return "unsafe_cache_root"
    # Serialize publication; repair only a known invalid owned entry.
    # No eviction of valid or unrecognized cache contents is permitted.
    lock = root / ".publish-lock"
    try:
        lock.mkdir()
    except FileExistsError:
        return "publication_busy"
    try:
        previous = state(
            entry,
            "source.laz",
            lambda doc: all(doc.get(k) == v for k, v in current.items())
            and doc.get("research_approval") is False,
            "source_sha256",
            NATIVE_LAZ_MAX_BYTES,
            1024**2,
        )
        if previous == "valid":
            return "already_present"
        if previous == "unsafe":
            return "unsafe_existing_entry"
        if (
            sum(
                1
                for p in root.iterdir()
                if p != entry
                and plain(p, "directory")
                and re.fullmatch(r"[a-f0-9]{64}", p.name)
            )
            >= NATIVE_LAZ_CACHE_ENTRIES
        ):
            return "capacity_reached"
        with TemporaryDirectory(prefix=".pending-", dir=root) as temp:
            staged = Path(temp) / "entry"
            staged.mkdir()
            _copy_verified(
                path,
                staged / "source.laz",
                receipt["bytes"],
                receipt["source_sha256"],
            )
            (staged / "receipt.json").write_text(
                json.dumps(receipt, allow_nan=False, sort_keys=True),
                encoding="utf-8",
            )
            return replace(
                entry, staged, Path(temp) / "previous", previous, "source.laz"
            )
    finally:
        lock.rmdir()


def download(
    session,
    selected,
    bbox,
    start,
    end,
    path,
    *,
    cache_root=None,
    allow_partial=False,
    max_bytes=None,
    deadline=None,
):
    result = discover(session, bbox, start, end)
    available = (
        result["candidates"]
        if not allow_partial
        else [r["manifest"] for r in result.get("coverage_tiles", [])]
    )
    current = next((x for x in available if x["id"] == selected["id"]), None)
    if current != selected:
        raise ValueError("USGS source manifest changed or is unavailable.")
    from pathlib import Path

    path = Path(path)
    if path.exists():
        raise FileExistsError(str(path))
    root = Path(cache_root) if cache_root is not None else native_cache_root()
    try:
        cached = _restore_cached(root, current, path)
    except (ValueError, OSError) as error:
        # Do not silently accept corrupt data, nor delete arbitrary cache
        # contents. Reacquire the exact source if the provider allows it.
        LOG.warning("USGS native LAZ cache rejected: %s", error)
        cached = None
    if cached is not None:
        if max_bytes is not None and cached["bytes"] > max_bytes:
            path.unlink(missing_ok=True)
            raise ValueError(
                "Native LAZ cache exceeds aggregate transfer byte budget."
            )
        LOG.info("USGS native LAZ verified cache hit: %s", current["id"])
        return cached
    options = {}
    if max_bytes is not None:
        options["max_bytes"] = max_bytes
    if deadline is not None:
        options["deadline"] = deadline
    transfer_href = current["href"]
    mirror_failures = []
    aliases = current.get("download_aliases", [])
    if aliases:
        # Prefer an independently cataloged object-store mirror where one
        # exists. Never invent a mirror from a hostname replacement. Each
        # transfer starts from empty bytes and shares the original deadline.
        from .research_acquisition import PublicResponseError
        import httpx

        if (
            registered_download_aliases(
                {
                    "downloadURL": current["href"],
                    "downloadLazURL": next(
                        (x for x in aliases if x != current["href"]), None
                    ),
                }
            )
            != aliases
        ):
            raise ValueError("Native download alias manifest differs.")
        choices = sorted(
            aliases,
            key=lambda url: (
                urlsplit(url).hostname != "prd-tnm.s3.amazonaws.com",
                url,
            ),
        )
        options["deadline"] = (
            min(time.monotonic() + NATIVE_LAZ_TOTAL_SECONDS, deadline)
            if deadline is not None
            else time.monotonic() + NATIVE_LAZ_TOTAL_SECONDS
        )
        for index, href in enumerate(choices):
            try:
                count, digest, retries = _download_bytes(
                    session, href, path, **options
                )
                transfer_href = href
                break
            except (PublicResponseError, httpx.TransportError) as error:
                # Rate-limiting and authorization must not be circumvented.
                # Transport/404/service failures can use the reviewed mirror.
                if isinstance(
                    error, PublicResponseError
                ) and error.status not in (404, 408, 500, 502, 503, 504):
                    raise
                mirror_failures.append(
                    {"href": href, "reason": type(error).__name__}
                )
                if index + 1 == len(choices):
                    raise
    else:
        count, digest, retries = _download_bytes(
            session, transfer_href, path, **options
        )
    try:
        native = _validate_native(path, current)
        receipt = {
            **current,
            "source_sha256": digest,
            "bytes": count,
            "native": native,
            "transfer": {
                "href": transfer_href,
                "retries": retries,
                "mirror_failures": mirror_failures,
                "max_bytes": NATIVE_LAZ_MAX_BYTES,
                "disk_reserve_bytes": NATIVE_LAZ_DISK_RESERVE,
                "total_budget_seconds": NATIVE_LAZ_TOTAL_SECONDS,
            },
            "research_approval": False,
        }
        try:
            status = _publish_cache(root, current, path, receipt)
        except (ValueError, OSError) as error:
            LOG.warning("USGS native LAZ cache publication failed: %s", error)
            status = "publication_failed"
        return {
            **receipt,
            "cache": {
                "status": status,
                "manifest_sha256": current["manifest_sha256"],
            },
        }
    except BaseException:
        path.unlink(missing_ok=True)
        raise
