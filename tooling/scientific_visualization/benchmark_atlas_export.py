"""Measure actual archive export modes without claiming theoretical speedup."""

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
from pathlib import Path
from time import perf_counter

from orchestration.reproducibility import canonical_hash
from tooling.atlas_render_runtime import digest_file
from tooling.research_atlas_export import export, load_collection, SUPPLEMENTAL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--kind", action="append")
    args = p.parse_args()
    if not 2 <= args.workers <= 8:
        p.error("Request 2–8 CPU workers")
    if args.kind and not set(args.kind) <= set(SUPPLEMENTAL):
        p.error("Unknown supplemental recipe")
    # By default select diverse registered recipes on actual available tools.
    available = set()
    for _, doc, _ in load_collection(args.input):
        available.update(s["tool"] for s in doc["sections"])
    kinds = args.kind or []
    if not kinds:
        preferred = (
            "spatial_elevation_district_mean",
            "spatial_elevation_directional_variation",
            "spatial_elevation_orthogonal_transects",
            "spatial_optical_index_neighbor_density",
            "spatial_optical_change_discontinuity_edges",
            "spatial_hand_median_regions",
            "spatial_contributing_area_variance_scale",
            "native_aoi_geometry",
            "native_terrain_hypsometry",
            "native_flow_log_map",
            "native_optical_change_sign",
        )
        kinds = [
            k
            for k in preferred
            if k in SUPPLEMENTAL and SUPPLEMENTAL[k][0] in available
        ]
    if not kinds:
        raise RuntimeError("No supported benchmark recipe selection")
    args.output.mkdir(parents=True, exist_ok=False)
    options = dict(
        profile="all", kinds=kinds, composition=False, unique_recipes=True
    )
    measurements = {}

    def run(name, folder, **kw):
        started = perf_counter()
        status = export(args.input, folder, **options, **kw)
        wall = perf_counter() - started
        summary = json.loads(
            (folder / "summary.json").read_text(encoding="utf-8")
        )
        receipts = json.loads(
            (folder / "receipts.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (folder / "manifest.json").read_text(encoding="utf-8")
        )
        actual = {
            x.relative_to(folder).as_posix()
            for x in folder.rglob("*")
            if x.is_file()
        }
        if actual != set(manifest) | {"manifest.json"} or any(
            digest_file(folder / k) != v for k, v in manifest.items()
        ):
            raise RuntimeError("Benchmark export manifest mismatch")
        if status or not receipts:
            raise RuntimeError("Benchmark export failed: " + name)
        digest = canonical_hash(receipts)
        measurements[name] = {
            "wall_seconds": wall,
            "export_seconds": summary["elapsed_seconds"],
            "workers": summary["workers"],
            "rendered": summary["rendered"],
            "submitted_render_jobs": summary["submitted_render_jobs"],
            "cache_hits": summary["cache_hits"],
            "resumed_figures": summary["resumed_figures"],
            "receipt_sha256": digest,
        }
        return digest

    serial = run("serial", args.output / "serial", workers=1)
    parallel = run(
        "parallel",
        args.output / "parallel",
        workers=args.workers,
        cache_dir=args.output / "cache",
    )
    cached = run(
        "cached",
        args.output / "cached",
        workers=args.workers,
        cache_dir=args.output / "cache",
    )
    resumed = run(
        "resumed",
        args.output / "parallel",
        workers=args.workers,
        cache_dir=args.output / "cache",
        resume=True,
    )
    if len({serial, parallel, cached, resumed}) != 1:
        raise RuntimeError(
            "Scientific receipt parity differs across execution modes"
        )
    if (
        measurements["cached"]["submitted_render_jobs"]
        or measurements["resumed"]["submitted_render_jobs"]
    ):
        raise RuntimeError(
            "Cache or resume unexpectedly rerendered completed recipes"
        )
    summary = {
        "passed": True,
        "selected_kinds": kinds,
        "measurements": measurements,
        "parallel_speedup": measurements["serial"]["wall_seconds"]
        / measurements["parallel"]["wall_seconds"],
        "cache_speedup": measurements["parallel"]["wall_seconds"]
        / measurements["cached"]["wall_seconds"],
        "resume_speedup": measurements["parallel"]["wall_seconds"]
        / measurements["resumed"]["wall_seconds"],
        "scope": "Measured wall time includes verified archive input, rendering or reuse, and publication writes. CPU only; unsupported recipe coverage is not inferred.",
    }
    (args.output / "benchmark.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
