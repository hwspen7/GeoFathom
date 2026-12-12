"""Bounded result transport for scientific evidence in parent-owned scratch."""

from hashlib import sha256
import json
from pathlib import Path

LEGACY_BYTES = 5_000_000
RESEARCH_BYTES = 32_000_000
LARGE_KINDS = frozenset(
    {
        "research_terrain",
        "research_optical",
        "research_raster",
        "research_lidar",
    }
)
NAME = "verified-research-result.json"


def result_limit(kind):
    return RESEARCH_BYTES if kind in LARGE_KINDS else LEGACY_BYTES


def encode(kind, result, scratch):
    # Keep the existing small JSON envelope and legacy per-kind limits.
    payload = json.dumps(result, allow_nan=False).encode("utf-8")
    if len(payload) > result_limit(kind):
        raise ValueError(
            "GIS job output exceeded "
            + str(result_limit(kind) // 1_000_000)
            + " MB; narrow the query."
        )
    if len(payload) <= LEGACY_BYTES:
        return b'{"status":"ok","result":' + payload + b'}'
    path = Path(scratch) / NAME
    with path.open("xb") as f:
        f.write(payload)
    return json.dumps(
        {
            "status": "file",
            "bytes": len(payload),
            "sha256": sha256(payload).hexdigest(),
        }
    ).encode("utf-8")


def decode_file(message, scratch):
    if scratch is None or set(message) != {"status", "bytes", "sha256"}:
        raise RuntimeError("Invalid research result file envelope.")
    size = message["bytes"]
    digest = message["sha256"]
    if (
        type(size) is not int
        or not LEGACY_BYTES < size <= RESEARCH_BYTES
        or (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        )
    ):
        raise RuntimeError("Invalid research result file identity.")
    path = Path(scratch) / NAME
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise RuntimeError("Research result file size or identity mismatch.")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise RuntimeError("Research result file checksum mismatch.")
    return json.loads(data)
