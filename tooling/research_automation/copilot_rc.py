"""Fail-closed release-candidate qualification for the local GeoFathom operator.

Checks exact-commit GitHub Actions, a same-commit Windows host report,
a separately authored intent case set, preregistered real-region execution,
and actual installed ONNX CUDA inference. Never publishes or merges.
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
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = (
    "Checks",
    "Building extraction",
    "Research agent scientific acceptance",
)
MIN_SOAK = 300
MIN_RUNS = 100
INTENT_THRESHOLDS = {
    "recommended": 0.95,
    "unsupported": 0.98,
    "clarification": 0.95,
}
# Required scientific coverage of the external manifest, not a promise that
# any fixed collection of regions can validate every registered algorithm.
DOMAINS = {
    "terrain": {"terrain_summary", "terrain_morphology", "terrain_multiscale"},
    "hydrology": {"hydrology_flow", "hydrology_network", "hydrology_hand"},
    "optical": {"optical_profile", "optical_change", "sar_coherence"},
    "landscape": {
        "landscape_metrics",
        "landcover_transition",
        "landcover_classification",
    },
    "spatiotemporal": {
        "raster_trend",
        "raster_forecast",
        "raster_spatial_stat",
    },
    "lidar": {"lidar_quality", "lidar_geometry", "lidar_stream_radius"},
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def command(args, *, capture=False, env=None, timeout=None):
    result = subprocess.run(
        [str(x) for x in args],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=capture,
        env=env,
        timeout=timeout,
    )
    return result.stdout.strip() if capture else None


def revision():
    commit = command(["git", "rev-parse", "HEAD"], capture=True)
    require(
        not command(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            capture=True,
        ),
        "Use a clean checkout.",
    )
    return commit


def exact_ci(rows, commit):
    result = {}
    for name in WORKFLOWS:
        matching = [
            r
            for r in rows
            if r.get("headSha") == commit
            and r.get("workflowName") == name
            and r.get("event") in ("push", "workflow_dispatch")
        ]
        require(matching, "Missing same-commit workflow: " + name)
        latest = max(matching, key=lambda r: r["databaseId"])
        require(
            latest.get("status") == "completed"
            and latest.get("conclusion") == "success",
            "Latest same-commit workflow not successful: " + name,
        )
        result[name] = {"id": latest["databaseId"], "url": latest.get("url")}
    return result


def host_check(folder, commit):
    report = read(folder / "acceptance.json")
    require(
        report.get("git_commit") == commit
        and report.get("tracked_tree_dirty") is False,
        "Host report must use this clean commit.",
    )
    require(
        report.get("passed") is True
        and report.get("scope") == "backend-hardware-and-web",
        "Full local host acceptance not passed.",
    )
    require(
        "4070 Ti SUPER" in report.get("gpu", ""),
        "Target RTX GPU not qualified.",
    )
    require(
        report.get("local_coverage_gates", {}).get("passed") is True,
        "Local coverage targets not met.",
    )
    for stage in (
        "CPU native and soak",
        "CUDA native and soak",
        "Strict synthetic ONNX GPU inference",
        "All Python tests with live PostGIS",
        "Web build, unit and browser E2E",
    ):
        require(
            stage in report.get("stages", []), "Missing host stage: " + stage
        )
    evidence = {"acceptance.json": sha(folder / "acceptance.json")}
    for device in ("cpu", "cuda"):
        path = folder / (device + "-soak.json")
        soak = read(path)
        require(
            soak.get("device") == device
            and soak.get("passed") is True
            and number(soak.get("seconds"))
            and soak["seconds"] >= MIN_SOAK,
            "Insufficient " + device + " soak evidence.",
        )
        require(
            number(soak.get("pixels_per_second"))
            and soak["pixels_per_second"] >= 1_000_000,
            "Invalid " + device + " throughput.",
        )
        checkpoints = report.get("native_checkpoints", {}).get(device, {})
        from tooling.host_acceptance import stage_files

        require(
            set(checkpoints) == set(stage_files(device)),
            "Missing native checkpoint files.",
        )
        for name, digest in checkpoints.items():
            require(
                sha(folder / name) == digest, "Changed host checkpoint: " + name
            )
            evidence[name] = digest
    return evidence


def manifest_check(cases):
    from tooling.research_live_acceptance import validate_manifest

    validate_manifest(cases)
    positive = [c for c in cases if not c.get("expect_abstention")]
    require(
        len({c["cohort"] for c in positive}) >= 3,
        "Require at least three operator-attested geographic cohorts.",
    )
    tools = {s["tool"] for c in positive for s in c["expected_steps"]}
    missing = [k for k, v in DOMAINS.items() if not tools & v]
    require(not missing, "Missing real-region domains: " + ", ".join(missing))


def intent_check(cases):
    from tooling.copilot_intent_benchmark import validate_cases, DEFAULT_CASES
    from intelligence.research_copilot import TASKS

    validate_cases(cases)
    bundled = {c["question"].strip().casefold() for c in read(DEFAULT_CASES)}
    require(
        not any(c["question"].strip().casefold() in bundled for c in cases),
        "Use a separately authored case set, not the bundled examples.",
    )
    require(
        len({c["question"].strip().casefold() for c in cases}) == len(cases),
        "Duplicate intent questions.",
    )
    for status, minimum in (
        ("recommended", 100),
        ("unsupported", 50),
        ("clarification", 50),
    ):
        rows = [c for c in cases if c["expected_status"] == status]
        require(len(rows) >= minimum, "Insufficient intent cases: " + status)
        require(
            all(c.get("language") == "en" for c in rows),
            "Require English-language cases: " + status,
        )
    for task in TASKS:
        require(
            sum(c.get("expected_task") == task for c in cases) >= 3,
            "Require at least three English cases for task: " + task,
        )


def gpu_check(report, model):
    require(
        report.get("model_id") == model
        and "4070 Ti SUPER" in report.get("gpu", ""),
        "GPU or model identity mismatch.",
    )
    require(
        type(report.get("runs")) is int and report["runs"] >= MIN_RUNS,
        "Insufficient actual GPU inference iterations.",
    )
    for k in (
        "median_latency_ms",
        "p95_latency_ms",
        "throughput_tiles_per_second",
        "gpu_total_mb",
        "gpu_peak_observed_mb",
    ):
        require(
            number(report.get(k)) and report[k] > 0,
            "Invalid GPU evidence: " + k,
        )
    require(
        report["p95_latency_ms"] >= report["median_latency_ms"]
        and report["gpu_peak_observed_mb"] <= report["gpu_total_mb"],
        "Inconsistent GPU measurements.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-report", required=True, type=Path)
    parser.add_argument("--intent-cases", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--project-id", required=True, type=UUID)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--onnx-model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute-approved-benchmarks", action="store_true")
    args = parser.parse_args()
    url = urlsplit(args.url)
    if (
        url.scheme != "http"
        or url.hostname not in ("127.0.0.1", "localhost", "::1")
        or url.username
        or url.password
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        parser.error("Use a dedicated local HTTP service.")
    if not args.execute_approved_benchmarks or not os.getenv(
        "GEOFATHOM_MODEL_ADMIN_TOKEN"
    ):
        parser.error(
            "Explicit benchmark authorization and operator token required."
        )
    out = args.output.resolve()
    # Never overwrite a previous qualification or its evidence.
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "geofathom-copilot-rc-1",
        "passed": False,
        "stages": {},
        "qualification": "Operator-run engineering and preregistered evaluation. Cohort independence and reference quality require external review; this is not a signed certification.",
    }
    try:
        commit = revision()
        report["git_commit"] = commit
        cases = read(args.intent_cases)
        manifest = read(args.manifest)
        intent_check(cases)
        manifest_check(manifest)
        # Copy exact inputs so later edits cannot change the approved benchmark.
        intent_file = out / "intent-cases.json"
        manifest_file = out / "manifest.json"
        for path, data in ((intent_file, cases), (manifest_file, manifest)):
            path.write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2),
                encoding="utf-8",
            )
        report["inputs"] = {
            p.name: sha(p) for p in (intent_file, manifest_file)
        }
        raw = command(
            [
                "gh",
                "run",
                "list",
                "--repo",
                "hwspen7/GeoFathom",
                "--commit",
                commit,
                "--limit",
                "100",
                "--json",
                "workflowName,headSha,status,conclusion,databaseId,url,event",
            ],
            capture=True,
            timeout=120,
        )
        report["stages"]["ci"] = exact_ci(json.loads(raw), commit)
        report["stages"]["host"] = host_check(
            args.host_report.resolve(), commit
        )
        from intelligence.research_plan import research_software

        local = research_software()
        report["software"] = local
        from orchestration.reproducibility import canonical_hash

        intent_output = out / "intent-result.json"
        command(
            [
                sys.executable,
                "-m",
                "tooling.copilot_intent_benchmark",
                "--url",
                args.url,
                "--project-id",
                str(args.project_id),
                "--model-id",
                args.model_id,
                "--cases",
                intent_file,
                "--repeat",
                "1",
                "--output",
                intent_output,
            ],
            timeout=43200,
        )
        intent = read(intent_output)
        require(
            intent.get("passed") is True
            and intent.get("software") == local
            and intent.get("case_sha256") == canonical_hash(cases),
            "Intent benchmark identity or result mismatch.",
        )
        require(
            len(intent["results"]) == len(cases), "Incomplete intent benchmark."
        )
        for status, threshold in INTENT_THRESHOLDS.items():
            subset = [
                r for r in intent["results"] if r["expected_status"] == status
            ]
            require(
                len(subset)
                == sum(c["expected_status"] == status for c in cases)
                and sum(r["passed"] is True for r in subset) / len(subset)
                >= threshold,
                "Intent threshold not met: " + status,
            )
        report["stages"]["intent"] = {
            "sha256": sha(intent_output),
            "summary": intent["summary"],
        }
        live_output = out / "real-region-result.json"
        command(
            [
                sys.executable,
                "-m",
                "tooling.research_live_acceptance",
                "--url",
                args.url,
                "--model-id",
                args.model_id,
                "--manifest",
                manifest_file,
                "--output",
                live_output,
                "--execute-approved-manifest",
            ],
            timeout=43200,
        )
        live = read(live_output)
        require(
            live.get("software") == local
            and live.get("manifest_sha256") == canonical_hash(manifest),
            "Real-region software or manifest mismatch.",
        )
        require(
            live.get("cases") == live.get("passed") == len(manifest)
            and len(live["results"]) == len(manifest)
            and all(r.get("passed") is True for r in live["results"]),
            "Real-region qualification incomplete.",
        )
        report["stages"]["real_regions"] = {
            "sha256": sha(live_output),
            "cases": len(manifest),
        }
        gpu_output = out / "gpu-inference.json"
        env = {
            **os.environ,
            "GEOFATHOM_VISION_DEVICE": "cuda",
            "GEOFATHOM_GPU_EXPECTED_NAME": "4070 Ti SUPER",
        }
        command(
            [
                sys.executable,
                "benchmarks/gpu_acceptance.py",
                "--model",
                args.onnx_model,
                "--runs",
                str(MIN_RUNS),
                "--output",
                gpu_output,
            ],
            env=env,
            timeout=3600,
        )
        gpu = read(gpu_output)
        gpu_check(gpu, args.onnx_model)
        report["stages"]["actual_gpu_model"] = {
            "sha256": sha(gpu_output),
            "gpu": gpu["gpu"],
            "runs": gpu["runs"],
            "p95_latency_ms": gpu["p95_latency_ms"],
        }
        require(
            revision() == commit and research_software() == local,
            "Source or environment changed during qualification.",
        )
        report["passed"] = True
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        report["failure_type"] = type(error).__name__
        # Do not leak provider credentials or command-line environment.
        if isinstance(error, ValueError):
            report["reason"] = str(error)[:300]
    finally:
        (out / "release-candidate.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        print("Release candidate evidence:", out / "release-candidate.json")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
