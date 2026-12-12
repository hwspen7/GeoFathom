"""Read public PSLC project links and published LAS tile index; no execution approval.

The caller supplies a reviewed source-preview bbox and an actual official
project page. No filenames, dates, geometry or source access are inferred.
A successful report is a catalog diagnostic, not a native point-cloud receipt.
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
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit, urljoin, unquote
import json
import re
import zipfile
import hashlib
import httpx
from shapely.geometry import box
from shapely.ops import transform, unary_union
from shapely import from_wkb
from pyproj import CRS, Transformer

HOST = "pugetsoundlidar.ess.washington.edu"
PREFIX = "/lidardata/restricted/"
PAGE_LIMIT = 4 * 1024**2
ZIP_LIMIT = 32 * 1024**2
EXPANDED_LIMIT = 128 * 1024**2


def trusted(url):
    u = urlsplit(url)
    path = unquote(u.path)
    if (
        u.scheme != "https"
        or u.netloc != HOST
        or u.query
        or u.fragment
        or not path.startswith(PREFIX)
        or "\\" in path
        or any(x in (".", "..") for x in path.split("/"))
    ):
        raise ValueError("URL is outside the registered PSLC archive.")
    return url


class Links(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.current = [href, []]

    def handle_data(self, data):
        if self.current is not None:
            self.current[1].append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.current is not None:
            self.links.append(
                (self.current[0], " ".join(self.current[1]).strip())
            )
            self.current = None


def links(raw, base):
    parser = Links()
    parser.feed(raw.decode("utf-8", errors="replace"))
    result = {}
    for href, label in parser.links:
        try:
            url = trusted(urljoin(base, href))
        except ValueError:
            continue
        result[url] = label
    return result


def get(session, url, limit):
    from imagery.research_acquisition import _stream

    buffer = BytesIO()
    _stream(session, trusted(url), limit, buffer, attempt_seconds=90)
    return buffer.getvalue()


def index_rows(raw, folder, bbox, available):
    """Use the actual index geometries, never infer coordinates from names."""
    import pyogrio.raw

    folder = Path(folder)
    root = folder / "index"
    root.mkdir()
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        if (
            len(entries) > 64
            or sum(i.file_size for i in entries) > EXPANDED_LIMIT
        ):
            raise ValueError("PSLC index archive exceeds expansion budget.")
        members = {}
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if entry.is_dir():
                continue
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in entry.filename
                or entry.flag_bits & 1
                or (entry.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe PSLC index member.")
            if path.suffix.lower() not in (
                ".shp",
                ".shx",
                ".dbf",
                ".prj",
                ".cpg",
            ):
                continue
            leaf = path.name
            if leaf.casefold() in members:
                raise ValueError("Ambiguous PSLC index member.")
            members[leaf.casefold()] = leaf
            (root / leaf).write_bytes(archive.read(entry))
    shapes = sorted(root.glob("*"))
    shapes = [x for x in shapes if x.suffix.lower() == ".shp"]
    target = box(*bbox)
    rows = []
    for path in shapes:
        stem = path.stem.casefold()
        if any(stem + ext not in members for ext in (".dbf", ".shx", ".prj")):
            continue
        meta, _, wkb, fields = pyogrio.raw.read(path, max_features=100001)
        if not meta.get("crs") or wkb is None or len(wkb) > 100000:
            raise ValueError("PSLC index lacks bounded georeferenced features.")
        trans = Transformer.from_crs(
            CRS.from_user_input(meta["crs"]), 4326, always_xy=True
        )
        for i, blob in enumerate(wkb):
            if blob is None:
                continue
            geom = from_wkb(blob)
            if (
                geom.is_empty
                or not geom.is_valid
                or geom.geom_type not in ("Polygon", "MultiPolygon")
            ):
                continue
            # Match an actual published LAZ name to an actual attribute,
            # accepting either the bare tile stem or the complete filename.
            matched = set()
            for field in fields:
                value = field[i]
                if isinstance(value, bytes):
                    value = value.decode("ascii", errors="ignore")
                if not isinstance(value, str):
                    continue
                stem = Path(value.strip().replace("\\", "/")).stem.casefold()
                if stem in available:
                    matched.add(stem)
            if len(matched) != 1:
                continue
            projected = transform(trans.transform, geom)
            if not projected.is_valid or not projected.intersects(target):
                continue
            key = next(iter(matched))
            rows.append((available[key], projected))
    if not rows:
        return [], False
    merged = {}
    for url, geom in rows:
        merged.setdefault(url, []).append(geom)
    union = {url: unary_union(geoms) for url, geoms in merged.items()}
    selected = []
    uncovered = target
    while union and len(selected) < 4 and not uncovered.is_empty:
        url = max(union, key=lambda u: uncovered.intersection(union[u]).area)
        geom = union.pop(url)
        if uncovered.intersection(geom).area <= 0:
            break
        selected.append((url, geom))
        uncovered = uncovered.difference(geom)
    return [
        {"url": u, "bbox": list(g.bounds), "covers_aoi_bbox": g.covers(target)}
        for u, g in selected
    ], unary_union([g for _, g in selected]).covers(target)


def probe(session, project_url, bbox):
    from intelligence.research_discovery import _bbox

    bbox = list(_bbox(bbox))
    page = get(session, project_url, PAGE_LIMIT)
    published = links(page, project_url)
    dirs = [
        u
        for u, label in published.items()
        if (
            re.search(r"\blas\b|\blaz\b|point cloud", label, re.I)
            or re.search(
                r"/(?:las|laz)(?:/|/index\.html?)?$", urlsplit(u).path, re.I
            )
        )
        and urlsplit(u).path.lower().endswith(("/", "index.html", "index.htm"))
    ][:6]
    direct = [u for u in published if urlsplit(u).path.lower().endswith(".laz")]
    available = {
        PurePosixPath(unquote(urlsplit(u).path)).stem.casefold(): u
        for u in direct
    }
    diagnostics = []
    for directory in dirs:
        try:
            for u in links(get(session, directory, PAGE_LIMIT), directory):
                if urlsplit(u).path.lower().endswith(".laz"):
                    key = PurePosixPath(
                        unquote(urlsplit(u).path)
                    ).stem.casefold()
                    if key in available and available[key] != u:
                        raise ValueError("Ambiguous native tile name.")
                    available[key] = u
        except (ValueError, OSError, httpx.HTTPError) as error:
            diagnostics.append(
                {"directory": directory, "reason": type(error).__name__}
            )
    if len(available) > 50000:
        raise ValueError("PSLC native tile listing exceeds budget.")
    archives = [
        u for u in published if urlsplit(u).path.lower().endswith(".zip")
    ]
    archives.sort(
        key=lambda u: (
            not bool(re.search(r"las|lidar|index|tile|shape", u, re.I)),
            u,
        )
    )
    reports = []
    selected = []
    covered = False
    for url in archives[:8]:
        try:
            raw = get(session, url, ZIP_LIMIT)
            with TemporaryDirectory(prefix="pslc-index-") as work:
                rows, full = index_rows(raw, work, bbox, available)
            reports.append(
                {
                    "index": url,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "matched_tiles": len(rows),
                    "covers_aoi_bbox": full,
                }
            )
            if full:
                selected = rows
                covered = True
                break
        except (
            ValueError,
            OSError,
            RuntimeError,
            httpx.HTTPError,
            zipfile.BadZipFile,
        ) as error:
            reports.append({"index": url, "reason": type(error).__name__})
    return {
        "schema": "geofathom-pslc-catalog-probe-1",
        "project_url": project_url,
        "project_page_sha256": hashlib.sha256(page).hexdigest(),
        "bbox": bbox,
        "published_links": [
            {"url": u, "label": label} for u, label in published.items()
        ][:100],
        "native_tile_count": len(available),
        "directory_diagnostics": diagnostics,
        "index_diagnostics": reports,
        "selected_tiles": selected,
        "covers_aoi_bbox": covered,
        "execution_authorized": False,
        "qualification": "Catalog geometry only. Actual vendor acquisition dates, file bytes, embedded CRS and native point coverage require independent verification.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-url", required=True)
    p.add_argument("--preview", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    doc = json.loads(args.preview.read_text(encoding="utf-8-sig"))
    with httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0), follow_redirects=False
    ) as session:
        result = probe(session, args.project_url, doc["bbox"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
