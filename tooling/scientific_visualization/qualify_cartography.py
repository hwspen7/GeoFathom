"""Run the scientific cartography gate using checked repository entry points."""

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
import os
from pathlib import Path
import subprocess
import sys

from intelligence.research_plan import TOOLS
from intelligence.research_figure_catalog import REGISTRY, LEGACY_REGISTRY
from intelligence.research_atlas_catalog import ATLAS, PUBLICATION
from intelligence.research_native_catalog import NATIVE
from tooling.atlas_render_runtime import atomic, digest_file

TESTS = (
    "test_research_agent",
    "test_research_figure_style",
    "test_research_atlas",
    "test_research_atlas_local",
    "test_research_dense_contours",
    "test_research_native_figures",
    "test_research_spatial_publication",
    "test_research_spatial_extensions",
    "test_atlas_render_runtime",
    "test_research_atlas_export_budget",
    "test_research_professional_maps",
    "test_research_atlas_collection",
    "test_research_atlas_advanced_scene",
    "test_real_tool_coverage",
    "test_research_real_protocols",
    "test_research_campaign_inputs",
    "test_research_public_sources",
    "test_spectral_complex_regions",
    "test_tiled_raster",
    "test_cartography_qualification",
)
NATIVE_TESTS = (
    "test_directional_pair_reduction_matches_reference[cpp]",
    "test_native_district_quantiles_and_support",
    "test_actual_scalar_color_pipeline[cpp]",
    "test_production_native_map_png_svg_and_receipt",
)


def validate_registry():
    groups = (set(LEGACY_REGISTRY), set(ATLAS), set(NATIVE))
    actual = (
        len(TOOLS),
        len(REGISTRY),
        *(len(g) for g in groups),
        len(PUBLICATION),
    )
    if (
        actual != (56, 968, 82, 774, 112, 274)
        or set.union(*groups) != set(REGISTRY)
        or sum(map(len, groups)) != len(REGISTRY)
    ):
        raise ValueError(
            "Scientific figure registry differs from the approved 968-recipe contract"
        )
    return dict(
        tools=len(TOOLS),
        figures=len(REGISTRY),
        legacy=len(groups[0]),
        atlas=len(groups[1]),
        native=len(groups[2]),
        publication=len(PUBLICATION),
    )


def validate_reports(legacy, native, atlas):
    for report, registry, count in (
        (legacy, LEGACY_REGISTRY, "qualified_figures"),
        (native, NATIVE, "qualified_figures"),
        (atlas, ATLAS, "qualified_recipes"),
    ):
        seen = {r["kind"] for r in report["evidence"]}
        if (
            not report["passed"]
            or report[count] != len(registry)
            or seen != set(registry)
        ):
            raise ValueError(
                "Incomplete or inconsistent scientific figure qualification"
            )
    return len(REGISTRY)


def validate_geographic(report):
    composition = report.get("composition", {})
    if (
        report["failed"]
        or report["budget_exhausted"]
        or report["unique_rendered"] <= 0
        or composition.get("failed")
        or composition.get("rendered", 0) <= 0
    ):
        raise ValueError("Geographic atlas rendering or composition failed")
    return {
        "unique_rendered": report["unique_rendered"],
        "composition_rendered": composition["rendered"],
        "missing_with_source_tool": report["missing_with_source_tool"],
        "missing_without_source_tool": report["missing_without_source_tool"],
        "complete_registry_coverage": report["complete_registry_coverage"],
        "elapsed_seconds": report["elapsed_seconds"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Verified scientific collection ZIP",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native-library", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--require-full-real-coverage", action="store_true")
    a = p.parse_args()
    if not 1 <= a.workers <= 8:
        p.error("Workers must be between 1 and 8")
    if not a.input.is_file() or not a.native_library.is_file():
        p.error("Source archive or native library does not exist")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "GEOFATHOM_NATIVE_LIBRARY": str(a.native_library.resolve()),
        "GEOFATHOM_REQUIRE_NATIVE": "1",
        "GEOFATHOM_ATLAS_NUMERIC_BACKEND": "cpp",
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.pop("GEOFATHOM_FIGURE_QUALIFICATION_PATH", None)
    env.pop("GEOFATHOM_NATIVE_FIGURE_QUALIFICATION_PATH", None)
    report = {
        "schema": "geofathom-cartography-qualification-1",
        "passed": False,
        "full_real_tool_qualification": False,
        "stages": [],
        "archive_sha256": digest_file(a.input),
        "native_library_sha256": digest_file(a.native_library),
    }

    def save():
        atomic(
            out / "qualification.json",
            json.dumps(report, indent=2, allow_nan=False).encode(),
        )

    def run(name, args, extra=None):
        print("\n===== " + name + " =====", flush=True)
        rc = subprocess.call(
            [sys.executable, *map(str, args)],
            cwd=root,
            env={**env, **(extra or {})},
        )
        report["stages"].append({"stage": name, "exit_code": rc})
        save()
        if rc:
            raise RuntimeError(name + " failed with exit code " + str(rc))

    def read(name):
        return json.loads((out / name).read_text(encoding="utf-8"))

    try:
        report["registry"] = validate_registry()
        run("LANGUAGE AUDIT", ["-m", "tooling.audit_english"])
        run(
            "SCIENTIFIC REGRESSION",
            [
                "-m",
                "pytest",
                "-q",
                "--junitxml=" + str(out / "regression.xml"),
                *["tests/" + t + ".py" for t in TESTS],
                *[
                    "tests/visualization/test_figure_native.py::" + t
                    for t in NATIVE_TESTS
                ],
            ],
            {
                "GEOFATHOM_FIGURE_QUALIFICATION_PATH": str(
                    out / "legacy.jsonl"
                ),
                "GEOFATHOM_NATIVE_FIGURE_QUALIFICATION_PATH": str(
                    out / "native.jsonl"
                ),
            },
        )
        run(
            "LEGACY FIGURES",
            [
                "-m",
                "tooling.qualify_research_figures",
                "--verify-only",
                "--output",
                out / "legacy.json",
            ],
        )
        run(
            "MODULE NATIVE FIGURES",
            [
                "-m",
                "tooling.qualify_research_figures",
                "--native",
                "--verify-only",
                "--output",
                out / "native.json",
            ],
        )
        run(
            "SCIENTIFIC ATLAS",
            [
                "-u",
                "-m",
                "tooling.qualify_scientific_atlas",
                "--output",
                out / "atlas.json",
            ],
        )
        report["qualified_figures"] = validate_reports(
            read("legacy.json"), read("native.json"), read("atlas.json")
        )
        print("FULL 968 FIGURE QUALIFICATION: PASS", flush=True)
        save()
        args = [
            "-u",
            "-m",
            "tooling.research_atlas_export",
            "--input",
            a.input.resolve(),
            "--output",
            out / "geographic-atlas",
            "--profile",
            "all",
            "--unique-recipes",
            "--workers",
            a.workers,
            "--numeric-backend",
            "cpp",
            "--max-output-gib",
            "8",
        ]
        if a.cache_dir:
            args.extend(
                ["--cache-dir", a.cache_dir.resolve(), "--cache-gib", "16"]
            )
        run("REAL GEOGRAPHIC ATLAS", args)
        report["geographic"] = validate_geographic(
            read("geographic-atlas/summary.json")
        )
        print("REAL GEOGRAPHIC ATLAS: PASS", flush=True)
        save()
        run(
            "REAL TOOL COVERAGE",
            [
                "-m",
                "tooling.qualify_real_tool_coverage",
                "--input",
                a.input.resolve(),
                "--output",
                out / "real-tool-coverage.json",
                "--audit-only",
            ],
        )
        coverage = read("real-tool-coverage.json")
        report["verified_tools"] = coverage["verified_tools"]
        report["full_real_tool_qualification"] = coverage["complete"]
        report["passed"] = (
            not a.require_full_real_coverage or coverage["complete"]
        )
        report["require_full_real_coverage"] = a.require_full_real_coverage
        save()
        print(
            "CARTOGRAPHY QUALIFICATION:",
            "PASS" if report["passed"] else "INCOMPLETE",
            flush=True,
        )
        return 0 if report["passed"] else 2
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        report["error"] = str(e)
        save()
        print(str(e), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
