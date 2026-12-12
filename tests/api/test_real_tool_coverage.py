"""Historical coverage schema and fail-closed archive identity regressions."""

import json
import zipfile
from hashlib import sha256
import pytest
from tooling.qualify_real_tool_coverage import reconcile, audit
from orchestration.reproducibility import canonical_hash
from intelligence.research_plan import TOOLS


def positive(tool, label="run", step="result"):
    return dict(
        tool=tool,
        status="PASS",
        passed_variants=1,
        attempted_variants=1,
        runs=[dict(tool=tool, label=label, step=step, status="PASS")],
    )


def document(rows, runs=1):
    return dict(
        schema="geofathom-scientific-collection-1", coverage=rows, runs=runs
    )


def test_historical_registry_expansion_and_missing_evidence():
    d = document(
        [positive("a"), positive("b"), dict(tool="old", status="NOT_EXECUTED")]
    )
    r = reconcile(d, [("a", "run", "result")], {"a", "b", "new"})
    assert r["verified_tools"] == 1 and not r["complete"]
    assert r["new_registry_tools"] == ["new"] and r[
        "obsolete_registry_tools"
    ] == ["old"]
    assert [x["status"] for x in r["coverage"]] == [
        "PASS",
        "EVIDENCE_MISSING",
        "NOT_EXECUTED",
    ]


def test_wrong_attempt_identity_and_partial_never_promoted():
    r = reconcile(
        document([positive("a"), dict(tool="b", status="PARTIAL")]),
        [("a", "other", "result"), ("b", "run", "result")],
        {"a", "b"},
    )
    assert r["verified_tools"] == 0
    assert r["status_counts"] == {"EVIDENCE_MISSING": 1, "PARTIAL": 1}


@pytest.mark.parametrize(
    "d",
    [
        [],
        {},
        document([positive("a"), positive("a")]),
        document([dict(tool="a", status="UNKNOWN")]),
    ],
)
def test_invalid_schema_rejected(d):
    with pytest.raises(ValueError):
        reconcile(d, [], {"a"})


def make_archive(path, tamper=False):
    tool = next(iter(TOOLS))
    result = {"value": 1}
    report = dict(
        project_id="p",
        run_id="r",
        complete=True,
        status="completed",
        sections=[
            dict(
                step="result",
                tool=tool,
                status="completed",
                verification="contract_and_input_identity_checked",
                evidence={"execution_receipt": {"verified": True}},
                output_sha256=canonical_hash(result),
            )
        ],
    )
    report["report_sha256"] = canonical_hash(report)
    prefix = "results/run/"
    members = {
        "report.json": json.dumps(report).encode(),
        "evidence/result.json": json.dumps(result).encode(),
    }
    members["manifest.json"] = json.dumps(
        {k: sha256(v).hexdigest() for k, v in members.items()}
    ).encode()
    files = {prefix + k: v for k, v in members.items()}
    files["coverage.json"] = json.dumps(document([positive(tool)])).encode()
    manifest = {k: sha256(v).hexdigest() for k, v in files.items()}
    if tamper:
        files["coverage.json"] = b"{}"
    with zipfile.ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr("manifest.json", json.dumps(manifest))
    return tool


def test_actual_archive_audit_and_registry_growth(tmp_path):
    path = tmp_path / "research.zip"
    tool = make_archive(path)
    result = audit(path)
    assert (
        result["audit_passed"]
        and not result["complete"]
        and result["verified_tools"] == 1
    )
    assert (
        result["registered_tools"] == len(TOOLS)
        and result["verified_runs"] == 1
    )
    assert (
        next(r for r in result["coverage"] if r["tool"] == tool)["status"]
        == "PASS"
    )


def test_tampered_archive_is_rejected(tmp_path):
    path = tmp_path / "research.zip"
    make_archive(path, True)
    with pytest.raises(ValueError, match="checksum"):
        audit(path)
