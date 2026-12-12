"""Fail-closed cross-domain figure acceptance from real scientific kernel outputs.

Numerical fixtures are not independent geographic accuracy validation. The
collector is opt-in, runs only in the test process, and never alters a sealed
production plan. It qualifies every registered renderer separately from
the normal approved illustrated-publication lifecycle tests.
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
import os
from pathlib import Path
import subprocess
import sys

_ENV = "GEOFATHOM_FIGURE_QUALIFICATION_PATH"


def collect_verified_run(project, run):
    path = os.environ.get(_ENV)
    native_path = os.environ.get("GEOFATHOM_NATIVE_FIGURE_QUALIFICATION_PATH")
    if not path and not native_path:
        return
    if native_path:
        collect_native_run(project, run, Path(native_path))
    if not path:
        return
    from intelligence import research_executor as engine
    from intelligence.research_figure_catalog import DEFAULTS, LEGACY_REGISTRY
    from intelligence.research_figures import render
    from orchestration.reproducibility import canonical_hash

    target = Path(path)
    previous = (
        {
            r["kind"]
            for r in (
                json.loads(line)
                for line in target.read_text(encoding="utf-8").splitlines()
            )
        }
        if target.exists()
        else set()
    )
    document = engine.report(project, run)
    if not document["complete"]:
        return
    specs = []
    for section in document["sections"]:
        if section["status"] != "completed":
            continue
        for kind in DEFAULTS[section["tool"]]:
            if kind in LEGACY_REGISTRY and kind not in previous:
                specs.append({"kind": kind, "source_step": section["step"]})
                previous.add(kind)
    if not specs:
        return
    evidence = engine.bundle_evidence(project, document)
    # Scope to the renderer under test; the original report and run are not mutated.
    view = {
        **document,
        "plan": {
            **document["plan"],
            "figure_policy": "selected",
            "figures": specs,
        },
    }
    before = canonical_hash(evidence)
    files, receipts = render(view, evidence, transparent_variants=True)
    assert (
        canonical_hash(evidence) == before
    ), "Figure rendering mutated scientific evidence"
    assert len(receipts) == len(specs)
    for receipt in receipts:
        assert receipt["status"] == "rendered"
        assert (
            canonical_hash(evidence[receipt["source_step"]])
            == receipt["source_output_sha256"]
        )
        png, svg = files[receipt["png"]], files[receipt["svg"]]
        assert png.startswith(b"\x89PNG\r\n\x1a\n") and b"<svg" in svg
        from PIL import Image
        import io

        with Image.open(io.BytesIO(png)) as image:
            image.verify()
        from intelligence.research_figure_style import PROFILE, validate_artifacts

        quality = validate_artifacts(png, svg)
        assert receipt["render_quality"]["profile"] == PROFILE
        assert all(
            receipt["render_quality"][key] == value
            for key, value in quality.items()
        )
        row = {
            "kind": receipt["kind"],
            "source_step": receipt["source_step"],
            "run_id": run,
            "render_quality": receipt["render_quality"],
            "source_output_sha256": receipt["source_output_sha256"],
            "png_sha256": hashlib.sha256(png).hexdigest(),
            "svg_sha256": hashlib.sha256(svg).hexdigest(),
            "transparent_png_sha256": hashlib.sha256(
                files[receipt["transparent_png"]]
            ).hexdigest(),
            "transparent_svg_sha256": hashlib.sha256(
                files[receipt["transparent_svg"]]
            ).hexdigest(),
            "fixture": "actual_kernel_numerical_fixture",
        }
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def collect_native_run(project, run, target):
    from intelligence import research_executor as engine
    from intelligence.research_native_catalog import BY_TOOL
    from intelligence.research_figures import render
    from intelligence.research_atlas import SpatialSupportError
    from orchestration.reproducibility import canonical_hash

    previous = (
        {
            r["kind"]
            for r in (
                json.loads(line)
                for line in target.read_text(encoding="utf-8").splitlines()
            )
        }
        if target.exists()
        else set()
    )
    document = engine.report(project, run)
    if not document["complete"]:
        return
    evidence = None
    for section in document["sections"]:
        if section["status"] != "completed":
            continue
        for kind in BY_TOOL.get(section["tool"], ()):
            if kind in previous:
                continue
            if evidence is None:
                evidence = engine.bundle_evidence(project, document)
            view = {
                **document,
                "plan": {
                    **document["plan"],
                    "figure_policy": "selected",
                    "figures": [{"kind": kind, "source_step": section["step"]}],
                },
            }
            before = canonical_hash(evidence)
            try:
                files, receipts = render(
                    view, evidence, transparent_variants=True
                )
            except SpatialSupportError:
                continue
            if len(receipts) != 1 or canonical_hash(evidence) != before:
                raise ValueError("Native figure receipt or evidence mismatch")
            r = receipts[0]
            if (
                r["status"] != "rendered"
                or r["source_output_sha256"] != section["output_sha256"]
            ):
                raise ValueError("Native figure source mismatch")
            row = {
                "kind": kind,
                "source_tool": section["tool"],
                "source_output_sha256": r["source_output_sha256"],
                "png_sha256": hashlib.sha256(files[r["png"]]).hexdigest(),
                "svg_sha256": hashlib.sha256(files[r["svg"]]).hexdigest(),
                "transparent_png_sha256": hashlib.sha256(
                    files[r["transparent_png"]]
                ).hexdigest(),
                "transparent_svg_sha256": hashlib.sha256(
                    files[r["transparent_svg"]]
                ).hexdigest(),
                "render_quality": r["render_quality"],
            }
            with target.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(row, allow_nan=False, sort_keys=True) + "\n"
                )
            previous.add(kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="build/research-figure-qualification.json"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Gate coverage collected by a successful CI pytest run.",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Qualify module-native figures from actual kernel runs",
    )
    args = parser.parse_args()
    from intelligence.research_figure_catalog import LEGACY_REGISTRY as REGISTRY

    if args.native:
        from intelligence.research_native_catalog import NATIVE as REGISTRY
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    coverage = output.with_suffix(".jsonl")
    if args.verify_only:
        rc = 0
    else:
        coverage.unlink(missing_ok=True)
        env = {
            **os.environ,
            (
                "GEOFATHOM_NATIVE_FIGURE_QUALIFICATION_PATH"
                if args.native
                else _ENV
            ): str(coverage),
        }
        rc = subprocess.call(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/research/test_research_agent.py",
                "tests/visualization/test_research_figure_style.py",
            ],
            env=env,
        )
    rows = (
        [
            json.loads(line)
            for line in coverage.read_text(encoding="utf-8").splitlines()
        ]
        if coverage.exists()
        else []
    )
    seen = {row["kind"] for row in rows}
    missing = sorted(set(REGISTRY) - seen)
    from intelligence.research_figure_style import PROFILE

    stale = sorted(
        {
            row["kind"]
            for row in rows
            if row.get("render_quality", {}).get("profile") != PROFILE
        }
    )
    passed = rc == 0 and not missing and not stale and seen <= set(REGISTRY)
    output.write_text(
        json.dumps(
            {
                "passed": passed,
                "pytest_exit_code": rc,
                "registered_figures": len(REGISTRY),
                "qualified_figures": len(seen),
                "missing": missing,
                "stale_renderers": stale,
                "render_profile": PROFILE,
                "evidence": rows,
                "scope": (
                    "Module-native figures on actual kernel fixtures; no independent geographic or live LLM accuracy."
                    if args.native
                    else "Original 82 default scientific figures on actual kernel fixtures; not independent geographic or live LLM accuracy."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Figure qualification: {len(seen)}/{len(REGISTRY)}; missing={missing}; passed={passed}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
