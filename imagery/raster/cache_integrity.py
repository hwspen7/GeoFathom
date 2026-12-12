"""Safe replacement of an invalid, application-owned cache entry.

Only a known two-file entry with an independently failed byte/receipt
identity can be replaced. The valid new entry is staged before the old
directory is moved. Never follow symlinks or delete unrecognized contents.
Callers serialize publication with their existing exclusive directory lock.
"""

from pathlib import Path
import hashlib
import json
import os
import stat


def plain(path, kind):
    try:
        info = Path(path).lstat()
    except FileNotFoundError:
        return False
    if getattr(info, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
    ):
        return False
    return (
        stat.S_ISDIR(info.st_mode)
        if kind == "directory"
        else stat.S_ISREG(info.st_mode)
    )


def state(entry, filename, identity, hash_key, max_bytes, receipt_limit):
    if not entry.exists() and not entry.is_symlink():
        return "absent"
    if not plain(entry, "directory"):
        return "unsafe"
    children = {p.name for p in entry.iterdir()}
    if not children <= {filename, "receipt.json"}:
        return "unsafe"
    for child in entry.iterdir():
        if not plain(child, "file"):
            return "unsafe"
    if children != {filename, "receipt.json"}:
        return "invalid"
    data = entry / filename
    side = entry / "receipt.json"
    try:
        size = data.stat().st_size
        if not 0 < size <= max_bytes or side.stat().st_size > receipt_limit:
            return "invalid"
        doc = json.loads(side.read_text(encoding="utf-8"))
        if (
            not isinstance(doc, dict)
            or not identity(doc)
            or doc.get("bytes") != size
        ):
            return "invalid"
        digest = hashlib.sha256()
        count = 0
        with data.open("rb") as stream:
            while block := stream.read(1024**2):
                count += len(block)
                if count > size:
                    return "invalid"
                digest.update(block)
        return (
            "valid"
            if count == size and digest.hexdigest() == doc.get(hash_key)
            else "invalid"
        )
    except (ValueError, TypeError, KeyError):
        return "invalid"


def replace(entry, staged, backup, previous, filename):
    """Publish from the same filesystem; roll back if rename fails."""
    if previous == "absent":
        os.rename(staged, entry)
        return "stored"
    if previous != "invalid":
        raise ValueError("Only an invalid owned cache entry may be replaced.")
    os.rename(entry, backup)
    try:
        os.rename(staged, entry)
    except BaseException:
        os.rename(backup, entry)
        raise
    # The backup contains only the two checked regular files. Do not use
    # recursive deletion on an unknown path.
    for name in (filename, "receipt.json"):
        (backup / name).unlink(missing_ok=True)
    backup.rmdir()
    return "repaired"
