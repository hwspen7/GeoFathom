"""Regenerate a publication from verified, exported scientific evidence.

Does not call a model, download source data, modify an approved run, or replace
its archived publication. SHA-256 checks detect corruption but are not a digital
signature or evidence of independent scientific accuracy.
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
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile

from intelligence.research_reporting import evidence_bundle
from intelligence.research_publication import _validate
from orchestration.reproducibility import canonical_hash

LIMIT = 48_100_000


def republish(data):
    if len(data) > LIMIT:
        raise ValueError("Input publication exceeds bounded size.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if (
            len(names) != len(set(names))
            or sum(x.file_size for x in archive.infolist()) > LIMIT
        ):
            raise ValueError(
                "Invalid publication archive budget or duplicate members."
            )
        if any(
            not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", n)
            or any(p in (".", "..") for p in n.split("/"))
            for n in names
        ):
            raise ValueError("Unsafe publication member.")
        manifest = json.loads(archive.read("manifest.json"))
        if not isinstance(manifest, dict) or set(manifest) != set(names) - {
            "manifest.json"
        }:
            raise ValueError("Input member manifest mismatch.")
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Input member checksum mismatch: " + name)
        document = json.loads(archive.read("report.json"))
        if not document["complete"] or document["status"] != "completed":
            raise ValueError(
                "Only completed scientific reports can be republished."
            )
        if (
            canonical_hash(
                {k: v for k, v in document.items() if k != "report_sha256"}
            )
            != document["report_sha256"]
        ):
            raise ValueError("Input report identity mismatch.")
        evidence = {}
        for section in document["sections"]:
            if section["status"] != "completed":
                continue
            step = section["step"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", step) or step in evidence:
                raise ValueError("Invalid or duplicate source step.")
            result = json.loads(archive.read("evidence/" + step + ".json"))
            if (
                section["verification"] != "contract_and_input_identity_checked"
                or canonical_hash(result) != section["output_sha256"]
            ):
                raise ValueError(
                    "Unverified or changed scientific result: " + step
                )
            evidence[step] = result
        if {n for n in names if n.startswith("evidence/")} != {
            "evidence/" + s + ".json" for s in evidence
        }:
            raise ValueError("Input scientific evidence scope mismatch.")
    updated = evidence_bundle(document, evidence)
    receipts = _validate(updated, document)
    from intelligence.research_figure_style import PROFILE

    if not any(r["status"] == "rendered" for r in receipts) or any(
        r["status"] == "rendered"
        and r.get("render_quality", {}).get("profile") != PROFILE
        for r in receipts
    ):
        raise ValueError(
            "New publication did not use the current rendering profile."
        )
    return updated, document, receipts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        p.error(
            "Choose a new output path; existing publications are immutable."
        )
    if args.input.stat().st_size > LIMIT:
        raise ValueError("Input archive exceeds bounded size.")
    updated, document, receipts = republish(args.input.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        # Exclusive hard link publishes the completed file without replacing an existing path.
        os.link(temporary, args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print("Original report SHA-256:", document["report_sha256"])
    print("Figures:", sum(r["status"] == "rendered" for r in receipts))
    print("New archive SHA-256:", hashlib.sha256(updated).hexdigest())
    print("SCIENTIFIC REPUBLICATION: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
