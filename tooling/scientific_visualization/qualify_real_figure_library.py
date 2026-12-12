"""Qualify every figure against verified real-science campaign publications.

No new scientific values are generated or substituted. Each product must
render from a completed source tool's hash-verified original evidence.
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
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from hashlib import sha256

from intelligence.research_figure_catalog import REGISTRY
from intelligence.research_figure_library import render_supplement
from tooling.research_atlas_export import load_collection
from tooling.atlas_render_runtime import atomic, digest_file
from orchestration.reproducibility import canonical_hash


def verified_prior(output, archives, max_bytes):
    """Retain prior passes only after revalidating source and artifact identities."""
    previous = json.loads((output / "coverage.json").read_bytes())
    if previous.get(
        "schema"
    ) != "geofathom-real-figure-qualification-1" or previous.get(
        "registered"
    ) != len(
        REGISTRY
    ):
        raise ValueError("Prior figure qualification registry differs")
    rows = previous["coverage"]
    coverage = {r["kind"]: r for r in rows}
    if len(rows) != len(coverage) or set(coverage) != set(REGISTRY):
        raise ValueError("Prior figure coverage is incomplete or duplicated")
    identities = set()
    for archive in archives:
        digest = digest_file(archive)
        for _, report, _ in load_collection(archive):
            for section in report["sections"]:
                identities.add(
                    (
                        digest,
                        report["run_id"],
                        section["step"],
                        section["tool"],
                        section["output_sha256"],
                        report["report_sha256"],
                        report["plan_sha256"],
                    )
                )
        if digest_file(archive) != digest:
            raise ValueError("Prior source collection changed")
    written = 0
    for kind, row in coverage.items():
        tool = REGISTRY[kind][0]
        if row["tool"] != tool or row["status"] not in (
            "PASS",
            "FAILED_OR_BLOCKED",
            "NOT_EXECUTED",
        ):
            raise ValueError("Invalid prior figure identity: " + kind)
        if row["status"] != "PASS":
            continue
        name = kind + ".zip"
        if row["archive"] != name:
            raise ValueError("Prior figure archive name differs")
        path = output / name
        if (
            path.stat().st_size > 36_000_000
            or digest_file(path) != row["archive_sha256"]
        ):
            raise ValueError("Prior figure archive checksum differs: " + kind)
        written += path.stat().st_size
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            names = [i.filename for i in infos]
            if (
                len(names) != len(set(names))
                or sum(i.file_size for i in infos) > 36_000_000
            ):
                raise ValueError("Invalid prior figure archive: " + kind)
            receipt = json.loads(z.read("receipt.json"))
            manifest = json.loads(z.read("manifest.json"))
            if set(names) != set(manifest) | {"manifest.json"} or any(
                sha256(z.read(n)).hexdigest() != h for n, h in manifest.items()
            ):
                raise ValueError(
                    "Prior figure member checksum differs: " + kind
                )
            if previous.get("export_profile") == "four-formats":
                from intelligence.research_figure_transparency import validate

                validate(
                    z.read(receipt["transparent_png"]),
                    z.read(receipt["transparent_svg"]),
                    receipt["render_quality"],
                )
            identity = (
                row["source_archive_sha256"],
                receipt["run_id"],
                receipt["source_step"],
                tool,
                receipt["source_output_sha256"],
                receipt["parent_report_sha256"],
                receipt["parent_plan_sha256"],
            )
            if (
                identity not in identities
                or receipt["kind"] != kind
                or receipt["status"] != "rendered"
                or receipt["run_id"] != row["source_run_id"]
                or receipt["source_step"] != row["source_step"]
                or receipt["source_output_sha256"]
                != row["source_output_sha256"]
                or receipt["parent_report_sha256"]
                != row["source_report_sha256"]
                or not z.read(receipt["png"]).startswith(b"\x89PNG\r\n\x1a\n")
                or b"<svg" not in z.read(receipt["svg"])
            ):
                raise ValueError(
                    "Prior figure source or format mismatch: " + kind
                )
    if written > max_bytes:
        raise ValueError("Existing verified figures exceed output budget")
    return coverage, written


def qualify(
    campaign, output, max_bytes, *, additional_campaigns=(), resume=False
):
    archives = sorted(
        {
            p.resolve()
            for c in (campaign, *additional_campaigns)
            for p in c.glob("*/research.zip")
        }
    )
    if not archives:
        raise ValueError("No verified geographic campaign collections found")
    if resume:
        if (
            json.loads((output / "coverage.json").read_bytes()).get(
                "export_profile"
            )
            != "four-formats"
        ):
            raise ValueError(
                "Prior qualification lacks four-format evidence; choose a new output directory"
            )
        coverage, written = verified_prior(output, archives, max_bytes)
    else:
        if output.exists():
            raise ValueError("Qualification output must be a new directory")
        output.mkdir(parents=True)
        coverage = {
            k: {
                "kind": k,
                "tool": tool,
                "status": "NOT_EXECUTED",
                "attempts": [],
            }
            for k, (tool, _) in REGISTRY.items()
        }
        written = 0
    by_tool = defaultdict(list)
    for kind, (tool, _) in REGISTRY.items():
        by_tool[tool].append(kind)
    archive_errors = []

    def checkpoint():
        passed = sum(row["status"] == "PASS" for row in coverage.values())
        result = {
            "schema": "geofathom-real-figure-qualification-1",
            "registered": len(coverage),
            "verified": passed,
            "complete": passed == len(coverage) and not archive_errors,
            "export_profile": "four-formats",
            "archive_errors": archive_errors,
            "output_bytes": written,
            "scope": "Every figure independently rendered from verified real scientific results; no independent field accuracy claim.",
            "coverage": list(coverage.values()),
        }
        atomic(
            output / "coverage.json",
            json.dumps(result, indent=2, allow_nan=False).encode(),
        )
        return result

    for archive in archives:
        try:
            archive_digest = digest_file(archive)
            for label, report, evidence in load_collection(archive):
                for section in report["sections"]:
                    step, tool = section["step"], section["tool"]
                    if section["status"] != "completed":
                        continue
                    verified = {
                        "step": step,
                        "tool": tool,
                        "result": evidence[step],
                        "output_sha256": section["output_sha256"],
                    }
                    for kind in by_tool[tool]:
                        row = coverage[kind]
                        if row["status"] == "PASS":
                            continue
                        identity = {
                            "source_archive_sha256": archive_digest,
                            "source_run_id": report["run_id"],
                            "source_step": step,
                            "source_output_sha256": section["output_sha256"],
                            "source_report_sha256": report["report_sha256"],
                        }
                        try:
                            data, receipt = render_supplement(
                                report, verified, kind, "zip"
                            )
                            if (
                                not receipt.get("render_quality", {})
                                .get("transparency", {})
                                .get("png_clear_pixels")
                            ):
                                raise ValueError(
                                    "Missing transparent export evidence"
                                )
                            if (
                                receipt["source_output_sha256"]
                                != section["output_sha256"]
                            ):
                                raise ValueError(
                                    "Rendered source identity changed"
                                )
                            if written + len(data) > max_bytes:
                                raise RuntimeError(
                                    "Figure output byte budget exceeded"
                                )
                            name = kind + ".zip"
                            atomic(output / name, data)
                            written += len(data)
                            row.update(
                                status="PASS",
                                archive=name,
                                archive_sha256=sha256(data).hexdigest(),
                                **identity,
                            )
                            row["attempts"].append(
                                {**identity, "status": "PASS"}
                            )
                        except Exception as error:
                            row["status"] = "FAILED_OR_BLOCKED"
                            row["attempts"].append(
                                {
                                    **identity,
                                    "status": "FAILED_OR_BLOCKED",
                                    "detail": str(error)[:1000],
                                }
                            )
                    result = checkpoint()
                    print(
                        tool,
                        ":",
                        result["verified"],
                        "/",
                        result["registered"],
                        flush=True,
                    )
            if digest_file(archive) != archive_digest:
                raise ValueError("Source collection changed during rendering")
        except Exception as error:
            archive_errors.append(
                {"archive": str(archive), "detail": str(error)[:1000]}
            )
            checkpoint()
    result = checkpoint()
    print(
        "REAL FIGURE QUALIFICATION:",
        result["verified"],
        "/",
        result["registered"],
        "PASS" if result["complete"] else "INCOMPLETE",
        flush=True,
    )
    return 0 if result["complete"] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-output-gib", type=float, default=8.0)
    p.add_argument(
        "--additional-campaign", type=Path, action="append", default=[]
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Revalidate all prior passes, then render only missing kinds",
    )
    a = p.parse_args()
    if not 0.25 <= a.max_output_gib <= 32:
        p.error("Output budget must be 0.25 to 32 GiB")
    return qualify(
        a.campaign,
        a.output,
        int(a.max_output_gib * 1024**3),
        additional_campaigns=a.additional_campaign,
        resume=a.resume,
    )


if __name__ == "__main__":
    raise SystemExit(main())
