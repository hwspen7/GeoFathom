"""Bounded GeoJSON download cache and incremental FeatureCollection reading."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from imagery.store import file_sha256

DEFAULT_LABEL_BYTES = 2 * 1024**3
MAX_LABEL_BYTES = 4 * 1024**3
DISK_RESERVE = 256 * 1024**2


def download_labels(url, dest, *, max_bytes=DEFAULT_LABEL_BYTES):
    dest = Path(dest)
    if not 1 <= max_bytes <= MAX_LABEL_BYTES:
        raise ValueError("Invalid GeoJSON download budget.")
    with urlopen(
        Request(url, headers={"User-Agent": "GeoFathom candidate reference/2"}),
        timeout=90,
    ) as src:
        length = src.headers.get("Content-Length")
        if length is not None and int(length) > max_bytes:
            raise ValueError(
                f"Reference GeoJSON exceeds byte budget ({int(length)} > {max_bytes}): {url}"
            )
        if (
            length is not None
            and int(length) + DISK_RESERVE > shutil.disk_usage(dest.parent).free
        ):
            raise OSError(
                "Insufficient free disk space for reference download."
            )
        total = 0
        with dest.open("xb") as out:
            while chunk := src.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(
                        f"Reference GeoJSON exceeds byte budget ({max_bytes}): {url}"
                    )
                if (
                    shutil.disk_usage(dest.parent).free
                    < len(chunk) + DISK_RESERVE
                ):
                    raise OSError("Reference download disk reserve reached.")
                out.write(chunk)
        if length is not None and total != int(length):
            raise OSError("Incomplete reference download: " + url)
        if total == 0:
            raise ValueError("Empty reference download: " + url)


def cached_reference(
    url, metadata_sha, cache, dest, *, max_bytes=DEFAULT_LABEL_BYTES, fetch=None
):
    """Cache immutable local snapshots by URL and metadata identity, verifying bytes on reuse.

    Reuse does not establish that an unversioned remote asset is unchanged.
    The receipt records the exact local label bytes used for this experiment.
    """
    cache = Path(cache)
    dest = Path(dest)
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((url + "\n" + metadata_sha).encode()).hexdigest()
    entry = cache / key
    if not entry.exists():
        with TemporaryDirectory(prefix=".download-", dir=cache) as temp:
            stage = Path(temp) / "entry"
            stage.mkdir()
            raw = stage / "reference.geojson"
            if fetch is None:
                download_labels(url, raw, max_bytes=max_bytes)
            else:
                fetch(url, raw)
            size = raw.stat().st_size
            if not 0 < size <= max_bytes:
                raise ValueError("Reference file exceeds local byte budget.")
            receipt = {
                "url": url,
                "metadata_sha256": metadata_sha,
                "bytes": size,
                "sha256": file_sha256(raw),
            }
            (stage / "receipt.json").write_text(
                json.dumps(receipt, indent=2), encoding="utf-8"
            )
            stage.rename(entry)
    raw = entry / "reference.geojson"
    receipt = json.loads((entry / "receipt.json").read_text(encoding="utf-8"))
    if (
        receipt.get("url") != url
        or receipt.get("metadata_sha256") != metadata_sha
        or not 0 < raw.stat().st_size <= max_bytes
        or receipt.get("bytes") != raw.stat().st_size
        or receipt.get("sha256") != file_sha256(raw)
    ):
        raise ValueError(
            "Cached reference integrity or byte budget failed: " + str(entry)
        )
    # Preserve the original file in each result package without duplicating
    # large files on filesystems that support hard links.
    try:
        os.link(raw, dest)
    except OSError:
        if (
            raw.stat().st_size + DISK_RESERVE
            > shutil.disk_usage(dest.parent).free
        ):
            raise OSError(
                "Insufficient free disk space to copy cached reference."
            )
        shutil.copyfile(raw, dest)
    return receipt


def feature_collection_header(path):
    """Validate the top-level schema and CRS, regardless of member order."""
    import ijson

    kind = None
    feature_arrays = 0
    crs_declared = False
    crs_name = None
    with Path(path).open("rb") as stream:
        for prefix, event, value in ijson.parse(stream, use_float=True):
            if prefix == "type" and event == "string":
                kind = value
            elif prefix == "features" and event == "start_array":
                feature_arrays += 1
            elif prefix == "crs" and event != "end_map":
                if event in (
                    "start_map",
                    "string",
                    "start_array",
                    "number",
                    "boolean",
                ):
                    crs_declared = True
            elif prefix == "crs.properties.name" and event == "string":
                crs_name = value
    if kind != "FeatureCollection" or feature_arrays != 1:
        raise ValueError(
            "Expected a single GeoJSON FeatureCollection feature array."
        )
    if crs_declared and not crs_name:
        raise ValueError("Unsupported explicit reference CRS.")
    return crs_name or "OGC:CRS84"


def feature_records(path):
    import ijson

    with Path(path).open("rb") as stream:
        yield from ijson.items(stream, "features.item", use_float=True)
