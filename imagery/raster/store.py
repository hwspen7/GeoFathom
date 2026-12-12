"""Local, bounded GeoTIFF library, with opaque IDs and no remote URL fetch."""

import hashlib
import errno
import json
import os
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid4

from .raster import RasterError, metadata

_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=128)
def _fingerprint_file(path: str, size: int, modified_ns: int) -> str:
    """Streaming checksum cached only for an unchanged source-file identity."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    stat = path.stat()
    return _fingerprint_file(
        str(path.resolve()), stat.st_size, stat.st_mtime_ns
    )


def imagery_dir() -> Path:
    return Path(
        os.getenv("GEOFATHOM_IMAGERY_DIR") or _ROOT / "data" / "imagery"
    ).expanduser()


def image_file(identifier: str) -> Path:
    try:
        uid = str(UUID(identifier))
        if uid != identifier:
            raise ValueError("Non-canonical identifier.")
    except (ValueError, TypeError) as error:
        raise RasterError("Invalid imagery ID.") from error
    from storage.snapshots import image_override

    path = image_override(uid) or imagery_dir() / f"{uid}.tif"
    if not path.is_file():
        raise FileNotFoundError("Image not found.")
    return path


def describe(identifier: str) -> dict:
    path = image_file(identifier)
    result = metadata(path)
    sidecar = path.with_suffix(".json")
    extra = (
        json.loads(sidecar.read_text(encoding="utf-8"))
        if sidecar.exists()
        else {}
    )
    return {
        **result,
        **(
            {"provenance": extra["provenance"]}
            if extra.get("provenance")
            else {}
        ),
        "id": identifier,
        "name": extra.get("name", identifier),
        "sha256": extra.get("sha256") or file_sha256(path),
        "preview_url": f"/imagery/{identifier}/preview",
    }


def catalog_limits():
    count = int(os.getenv("GEOFATHOM_IMAGERY_MAX_FILES", "2048"))
    gib = int(os.getenv("GEOFATHOM_IMAGERY_MAX_GIB", "128"))
    if not 1 <= count <= 20000 or not 1 <= gib <= 2048:
        raise RasterError("Invalid imagery catalog resource limits.")
    return count, gib * 1024**3


def cached_acquisition(approved):
    """Reuse only an exact receipt and a freshly verified file hash."""
    root = imagery_dir()
    for sidecar in sorted(root.glob("*.json")):
        try:
            if str(UUID(sidecar.stem)) != sidecar.stem:
                continue
            if sidecar.stat().st_size > 1024**2:
                continue
            entry = json.loads(sidecar.read_text(encoding="utf-8"))
            receipt = json.loads(entry.get("provenance") or "null")
            if not isinstance(receipt, dict) or any(
                receipt.get(k) != v for k, v in approved.items()
            ):
                continue
            path = root / (sidecar.stem + ".tif")
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != receipt.get("bytes")
            ):
                continue
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != receipt.get(
                "source_sha256"
            ) or h.hexdigest() != entry.get("sha256"):
                continue
            return describe(sidecar.stem), receipt
        except (OSError, ValueError, TypeError, RasterError):
            continue
    return None


def list_images() -> dict:
    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    images = []
    limit, _ = catalog_limits()
    for path in sorted(root.glob("*.tif"))[:limit]:
        try:
            images.append(describe(path.stem))
        except (
            RasterError,
            FileNotFoundError,
            ValueError,
            json.JSONDecodeError,
        ):
            continue
    return {"images": images, "count": len(images)}


def store_upload(
    temp_path: Path, filename: str, provenance: str | None = None
) -> dict:
    """Validate metadata before moving the uploaded file into the managed library."""
    metadata(temp_path)
    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    import shutil

    maximum, byte_cap = catalog_limits()
    entries = list(root.glob("*.tif"))
    size = temp_path.stat().st_size
    if len(entries) >= maximum:
        raise RasterError(f"Imagery catalog file limit reached ({maximum}).")
    if sum(f.stat().st_size for f in entries) + size > byte_cap:
        raise RasterError("Imagery catalog byte budget exceeded.")
    if shutil.disk_usage(root).free < 32 * 1024**2:
        raise RasterError("Insufficient imagery catalog free space.")
    identifier = str(uuid4())
    final = root / f"{identifier}.tif"
    checksum = file_sha256(temp_path)
    try:
        os.replace(temp_path, final)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        # Upload spools and managed imagery may live on different volumes.
        # Copy privately, verify exact bytes, then publish on the target volume.
        from storage.snapshots import copy_verified

        staged = root / ('.ingest-' + identifier + '.tif')
        try:
            if copy_verified(temp_path, staged) != checksum:
                raise RasterError(
                    'Upload source changed during cross-volume capture.'
                )
            os.link(staged, final)
            try:
                temp_path.unlink()
            except BaseException:
                final.unlink(missing_ok=True)
                raise
        finally:
            staged.unlink(missing_ok=True)
    sidecar = final.with_suffix(".json")
    try:
        sidecar.write_text(
            json.dumps(
                {
                    "name": Path(filename).name[:160],
                    "sha256": checksum,
                    "provenance": provenance,
                }
            ),
            encoding="utf-8",
        )
    except Exception:
        final.unlink(missing_ok=True)
        raise
    return describe(identifier)
