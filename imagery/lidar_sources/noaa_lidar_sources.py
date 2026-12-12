"""NOAA Digital Coast independent STAC / COPC archive adapter.

Inventory names select a bounded set of published catalog links. Names are
discovery hints only. Collection and item geometry, acquisition timestamps,
asset origin, complete native decode and actual native crop remain mandatory.
NOAA may redistribute with a different projection/geoid; never claim identical
USGS bytes or native coordinate lattice across providers.
"""

from html.parser import HTMLParser
from io import BytesIO
import json
import re
from urllib.parse import urlsplit, urljoin
from pathlib import Path
import httpx
from shapely.geometry import box, shape
from orchestration.reproducibility import canonical_hash
from .research_acquisition import _stream
from .trusted_sources import instant, validate_file

HOST = "noaa-nos-coastal-lidar-pds.s3.amazonaws.com"
BASE = "https://" + HOST + "/laz/"
INDEX = BASE + "index.html"
MAX_INDEX = 8 * 1024**2
# STAC collection documents may contain many published item links. Keep
# the separate HTML, item, link-count and transfer-time limits unchanged.
MAX_COLLECTION = 32 * 1024**2
MAX_ITEMS = 32 * 1024**2


def trusted(url, pattern):
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or u.netloc != HOST
        or u.query
        or u.fragment
        or not re.fullmatch(pattern, u.path)
    ):
        raise ValueError("Unregistered NOAA archive path.")
    return url


COLLECTION = r"/laz/[A-Za-z0-9_-]+/[0-9]+/stac/collection\.json"
ITEMS = r"/laz/[A-Za-z0-9_-]+/[0-9]+/stac/[A-Za-z0-9_.-]+\.json"
ASSET = r"/laz/[A-Za-z0-9_-]+/[0-9]+/[A-Za-z0-9_.-]+\.copc\.laz"


def get(session, url, limit):
    buffer = BytesIO()
    _stream(session, url, limit, buffer, attempt_seconds=90)
    return buffer.getvalue()


class Table(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = {"text": [], "links": []}
        if tag == "a" and self.row is not None:
            href = dict(attrs).get("href")
            if href:
                self.row["links"].append(href)

    def handle_data(self, data):
        if self.row is not None:
            self.row["text"].append(data)

    def handle_endtag(self, tag):
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "lidar",
        "point",
        "cloud",
        "the",
        "of",
        "and",
        "usgs",
        "noaa",
        "county",
        "city",
        "wa",
        "ca",
    }


def collection_links(raw, titles):
    parser = Table()
    parser.feed(raw.decode("utf-8"))
    hints = [tokens(t) for t in titles if isinstance(t, str)]
    matches = []
    for row in parser.rows:
        text = " ".join(row["text"])
        words = tokens(text)
        score = max(
            (len(h & words) / len(h) for h in hints if len(h) >= 3), default=0
        )
        if score < 0.8:
            continue
        for href in row["links"]:
            url = urljoin(INDEX, href)
            try:
                trusted(url, COLLECTION)
            except ValueError:
                continue
            matches.append((score, url))
    return list(dict.fromkeys(u for _, u in sorted(matches, reverse=True)))[:4]


def collection_info(doc, url, target, start, end):
    trusted(url, COLLECTION)
    if doc.get("type") != "Collection" or not isinstance(doc.get("id"), str):
        raise ValueError("Invalid NOAA STAC collection.")
    extent = doc["extent"]
    bounds = extent["spatial"]["bbox"]
    if not any(len(b) == 4 and box(*b).covers(target) for b in bounds):
        raise ValueError("NOAA survey extent does not cover AOI.")
    intervals = extent["temporal"]["interval"]
    if not intervals or any(
        len(v) != 2
        or not start <= instant(v[0]).date() <= instant(v[1]).date() <= end
        for v in intervals
    ):
        raise ValueError(
            "NOAA collection observation dates are outside approved interval."
        )
    root = url.rsplit("/stac/", 1)[0]
    return root


def item_manifest(doc, collection, url, target, start, end):
    root = collection_info(collection, url, target, start, end)
    if (
        doc.get("type") != "Feature"
        or doc.get("collection") != collection["id"]
    ):
        raise ValueError("NOAA tile collection identity differs.")
    uid = doc.get("id")
    if not isinstance(uid, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,180}", uid
    ):
        raise ValueError("Invalid NOAA tile identity.")
    geom = shape(doc["geometry"])
    if (
        geom.geom_type not in ("Polygon", "MultiPolygon")
        or not geom.is_valid
        or not geom.covers(target)
    ):
        raise ValueError("NOAA tile footprint does not cover original AOI.")
    props = doc["properties"]
    if props.get("start_datetime") or props.get("end_datetime"):
        a, b = instant(props["start_datetime"]), instant(props["end_datetime"])
    else:
        a = b = instant(props["datetime"])
    if not start <= a.date() <= b.date() <= end or a > b:
        raise ValueError(
            "NOAA tile observation dates are outside approved interval."
        )
    paths = []
    for asset in doc["assets"].values():
        href = asset.get("href")
        if not isinstance(href, str):
            continue
        href = urljoin(url, href)
        try:
            trusted(href, ASSET)
        except ValueError:
            continue
        if href.rsplit("/", 1)[0] == root:
            paths.append(href)
    paths = sorted(set(paths))
    if len(paths) != 1:
        raise ValueError("NOAA tile lacks a unique published COPC asset.")
    count = props.get("pc:count")
    if count is not None and (
        type(count) is not int or not 0 < count <= 100_000_000
    ):
        raise ValueError("NOAA native point count exceeds budget.")
    result = {
        "schema": "geofathom-noaa-copc-1",
        "collection": "noaa-digital-coast-copc",
        "item": uid,
        "id": "noaa-"
        + canonical_hash({"collection": collection["id"], "item": uid})[:32],
        "quantity": "point_cloud",
        "role": "data",
        "href": paths[0],
        "collection_url": url,
        "collection_sha256": canonical_hash(collection),
        "item_sha256": canonical_hash(doc),
        "start_datetime": a.isoformat(),
        "end_datetime": b.isoformat(),
        "bbox": list(geom.bounds),
        "metadata": {"pc:count": count},
        "qualification": "NOAA redistribution, independently verified coordinates and actual crop required.",
    }
    return {**result, "manifest_sha256": canonical_hash(result)}


def scan_collection(
    session, url, bbox, start, end, *, hints=(), selected_item=None
):
    target = box(*bbox)
    collection = json.loads(get(session, url, MAX_COLLECTION))
    root = collection_info(collection, url, target, start, end)
    # Existing reviewed native file names are only discovery hints. A
    # matched NOAA STAC item still has to independently prove geometry,
    # acquisition dates, collection identity and its own published asset.
    suffixes = set()
    for hint in hints:
        if isinstance(hint, str):
            match = re.search(
                r"(?:_|-)([0-9]{5,12})(?:\.copc)?(?:\.laz)?$", hint
            )
            if match:
                suffixes.add(match.group(1))
    links = collection.get("links", [])
    if not isinstance(links, list) or len(links) > 50000:
        raise ValueError("Invalid NOAA collection link budget.")
    direct = []
    for link in links:
        if (
            not isinstance(link, dict)
            or link.get("rel") != "item"
            or not isinstance(link.get("href"), str)
        ):
            continue
        candidate = urljoin(url, link["href"])
        try:
            trusted(candidate, ITEMS)
        except ValueError:
            continue
        if not candidate.startswith(root + "/stac/"):
            continue
        leaf = candidate.rsplit("/", 1)[-1]
        if selected_item is not None:
            if leaf not in (
                selected_item + ".json",
                selected_item + ".copc.laz.json",
            ):
                continue
        elif not any(
            re.search(
                r"(?:_|-)" + re.escape(suffix) + r"(?:\.copc)?\.laz\.json$",
                leaf,
            )
            for suffix in suffixes
        ):
            continue
        direct.append(candidate)
        if len(direct) >= 8:
            break
    rows = []
    for candidate in direct:
        try:
            doc = json.loads(get(session, candidate, 2 * 1024**2))
            row = item_manifest(doc, collection, url, target, start, end)
            if selected_item is None or row["item"] == selected_item:
                rows.append(row)
        except (ValueError, OSError, KeyError, TypeError, httpx.HTTPError):
            continue
        if len(rows) >= 3:
            break
    if rows:
        return rows
    # The published bulk index explicitly links the aggregate STAC item file.
    # Never fabricate a collection/item URI from a survey ID.
    from html.parser import HTMLParser

    class Links(HTMLParser):

        def __init__(self):
            super().__init__()
            self.links = []

        def handle_starttag(self, tag, attrs):
            if tag == "a" and dict(attrs).get("href"):
                self.links.append(dict(attrs)["href"])

    links = Links()
    links.feed(get(session, root + "/index.html", MAX_INDEX).decode("utf-8"))
    urls = []
    for href in links.links:
        candidate = urljoin(root + "/index.html", href)
        if "item_collection" not in candidate.rsplit("/", 1)[-1]:
            continue
        try:
            trusted(candidate, ITEMS)
        except ValueError:
            continue
        if candidate.startswith(root + "/stac/"):
            urls.append(candidate)
    urls = list(dict.fromkeys(urls))
    if not urls:
        raise ValueError("No published aggregate NOAA STAC item collection.")
    items = json.loads(get(session, urls[0], MAX_ITEMS))
    if (
        items.get("type") != "FeatureCollection"
        or not isinstance(items.get("features"), list)
        or len(items["features"]) > 50000
    ):
        raise ValueError("Invalid or oversized NOAA item collection.")
    rows = []
    for item in items["features"]:
        if selected_item is not None and item.get("id") != selected_item:
            continue
        try:
            row = item_manifest(item, collection, url, target, start, end)
            rows.append(row)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if len(rows) >= 3:
            break
    return rows


def discover(session, bbox, start, end, inventory, *, hints=()):
    titles = []
    for group in inventory:
        if group.get("provider") != "noaa_interagency_elevation_inventory":
            continue
        for row in group.get("projects", []):
            year = row.get("reported_collection_year")
            # Inventory years are discovery hints, not acquisition proof.
            # Avoid searching a disjoint historical year unless a reported
            # cross-year collection interval may overlap the request.
            if (
                row.get("status") == "Complete"
                and row.get("restrictions") == "Public"
                and row.get("catalog_covers_aoi_bbox")
                and (
                    type(year) is not int or start.year - 1 <= year <= end.year
                )
            ):
                titles.append(row.get("title"))
    titles = [t for t in titles if isinstance(t, str)]
    if not titles:
        return [], {
            "provider": "noaa_digital_coast",
            "status": "no_inventory_match",
            "exhaustive": False,
        }
    rows = []
    attempts = []
    try:
        urls = collection_links(get(session, INDEX, MAX_INDEX), titles)
    except (ValueError, OSError, httpx.HTTPError) as error:
        return [], {
            "provider": "noaa_digital_coast",
            "status": "unavailable",
            "reason": type(error).__name__,
            "exhaustive": False,
        }
    for url in urls:
        try:
            found = scan_collection(session, url, bbox, start, end, hints=hints)
            rows.extend(found)
            attempts.append({"collection": url, "candidates": len(found)})
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            httpx.HTTPError,
        ) as error:
            attempts.append({"collection": url, "reason": str(error)[:160]})
    return rows[:3], {
        "provider": "noaa_digital_coast",
        "status": "candidates_found" if rows else "no_verified_candidate",
        "collections": attempts,
        "exhaustive": False,
    }


def download(session, approved, bbox, start, end, path):
    from .usgs_lidar_sources import _download_bytes, _restore_cached, _publish_cache, native_cache_root

    trusted(approved["collection_url"], COLLECTION)
    rows = scan_collection(
        session,
        approved["collection_url"],
        bbox,
        start,
        end,
        selected_item=approved["item"],
    )
    current = next((row for row in rows if row == approved), None)
    if current is None:
        raise ValueError("NOAA reviewed tile manifest changed.")
    root = native_cache_root().with_name(".native-noaa-copc-cache")
    path = Path(path)
    try:
        cached = _restore_cached(root, current, path, validator=validate_file)
    except (ValueError, OSError, KeyError, TypeError):
        cached = None
    if cached is not None:
        return cached
    count, digest, retries = _download_bytes(session, current["href"], path)
    try:
        native = validate_file(path, current)
        receipt = {
            **current,
            "bytes": count,
            "source_sha256": digest,
            "native": native,
            "research_approval": False,
            "transfer": {"href": current["href"], "retries": retries},
        }
        try:
            status = _publish_cache(root, current, path, receipt)
        except (ValueError, OSError):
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
