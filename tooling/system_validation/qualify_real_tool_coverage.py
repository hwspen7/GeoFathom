"""Audit immutable archived tool evidence against the current scientific registry."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

from tooling.atlas_render_runtime import atomic, digest_file
from tooling.research_atlas_export import load_collection
from intelligence.research_plan import TOOLS

STATUSES = {"PASS", "PARTIAL", "FAILED_OR_BLOCKED", "NOT_EXECUTED"}


def reconcile(document, sections, registry):
    """Never promote missing historical coverage or unmatched positive evidence."""
    if (
        not isinstance(document, dict)
        or document.get("schema") != "geofathom-scientific-collection-1"
    ):
        raise ValueError("Unsupported scientific collection coverage schema")
    historical = document.get("coverage")
    if not isinstance(historical, list):
        raise ValueError("Coverage array missing")
    records = {}
    for row in historical:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("tool"), str)
            or row.get("status") not in STATUSES
        ):
            raise ValueError("Invalid historical coverage record")
        tool = row["tool"]
        if tool in records:
            raise ValueError("Duplicate historical coverage tool: " + tool)
        records[tool] = row
    evidence = Counter(s[0] for s in sections)
    identities = Counter(sections)
    if any(n != 1 for n in identities.values()):
        raise ValueError("Duplicate verified section identity")
    rows = []
    for tool in sorted(registry):
        old = records.get(tool)
        count = evidence[tool]
        status = old["status"] if old else "NOT_EXECUTED"
        detail = (
            old.get("detail", "")
            if old
            else "Missing from historical coverage registry"
        )
        if old and not detail and status in ("FAILED_OR_BLOCKED", "PARTIAL"):
            detail = "; ".join(
                str(a.get("detail", ""))
                for a in old.get("runs", [])
                if isinstance(a, dict)
                and a.get("status") != "PASS"
                and a.get("detail")
            )[:2000]
        if status == "PASS":
            attempts = old.get("runs")
            if attempts is not None:
                if not isinstance(attempts, list) or any(
                    not isinstance(a, dict) for a in attempts
                ):
                    raise ValueError("Invalid historical attempt list")
                claimed = Counter(
                    (tool, a.get("label"), a.get("step"))
                    for a in attempts
                    if a.get("status") == "PASS" and a.get("tool") == tool
                )
                matched = bool(claimed) and claimed == Counter(
                    {k: n for k, n in identities.items() if k[0] == tool}
                )
                matched = (
                    matched
                    and len(attempts) == sum(claimed.values())
                    and old.get("passed_variants")
                    == old.get("attempted_variants")
                    == len(attempts)
                )
            else:
                # Historical minimal records cannot attest all attempted variants.
                matched = False
            if not matched or not count:
                status = "EVIDENCE_MISSING"
                detail = (
                    "Historical PASS does not match verified attempt identities"
                )
            else:
                detail = "Verified archived scientific execution and matching attempt identities"
        rows.append(
            dict(
                tool=tool,
                status=status,
                verified_sections=count,
                detail=detail,
                historical_coverage=old,
            )
        )
    remaining = [r for r in rows if r["status"] != "PASS"]
    return dict(
        audit_passed=True,
        complete=not remaining,
        registered_tools=len(registry),
        historical_registered_tools=len(records),
        verified_tools=len(rows) - len(remaining),
        remaining_tools=len(remaining),
        status_counts=dict(Counter(r["status"] for r in rows)),
        new_registry_tools=sorted(set(registry) - set(records)),
        obsolete_registry_tools=sorted(set(records) - set(registry)),
        unregistered_evidence_tools=sorted(set(evidence) - set(registry)),
        remaining=remaining,
        coverage=rows,
    )


def audit(archive):
    archive = Path(archive)
    before = digest_file(archive)
    sections = []
    runs = 0
    run_ids = set()
    for label, report, evidence in load_collection(archive):
        key = (report["project_id"], report["run_id"])
        if key in run_ids:
            raise ValueError("Duplicate source run")
        run_ids.add(key)
        runs += 1
        sections.extend(
            (s["tool"], label, s["step"]) for s in report["sections"]
        )
    with zipfile.ZipFile(archive) as z:
        document = json.loads(z.read("coverage.json"))
    if document.get("runs") != runs:
        raise ValueError("Coverage run count differs from verified archive")
    if digest_file(archive) != before:
        raise ValueError("Source archive changed during audit")
    return {
        **reconcile(document, sections, TOOLS),
        "verified_runs": runs,
        "archive_sha256": before,
        "schema": "geofathom-real-tool-coverage-1",
        "scope": "Historical archived execution evidence only; not current-build re-execution or independent field accuracy.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Return success for a valid audit even when tool coverage is incomplete",
    )
    a = p.parse_args()
    try:
        report = audit(a.input)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as e:
        report = {
            "schema": "geofathom-real-tool-coverage-1",
            "audit_passed": False,
            "complete": False,
            "error": str(e),
        }
        atomic(a.output, json.dumps(report, indent=2, allow_nan=False).encode())
        print(json.dumps(report, indent=2), flush=True)
        return 1
    atomic(a.output, json.dumps(report, indent=2, allow_nan=False).encode())
    for r in report["coverage"]:
        print(f'{r["tool"]:40} {r["status"]}')
    print(
        "REAL TOOL COVERAGE:",
        report["verified_tools"],
        "/",
        report["registered_tools"],
    )
    print("REAL TOOL COVERAGE AUDIT: PASS")
    print(
        "FULL REAL TOOL QUALIFICATION:",
        "PASS" if report["complete"] else "INCOMPLETE",
    )
    return 0 if report["complete"] or a.audit_only else 2


if __name__ == "__main__":
    sys.exit(main())
