"""Full 419-chip urban refinement using existing sealed neural predictions."""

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
import sys
from tempfile import TemporaryDirectory
import time
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, load_dataset
from geospatial_vision.building_study_cache import read_sealed, sealed
from tooling.building_scale_pilot import inputs
from tooling.building_object_refinement import counts, summarize, write_json, code_hash as prior_hash
from geospatial_vision.building_external import vector_consensus
from geospatial_vision.building_instances import separate_components
from geospatial_vision.building_object_fusion import object_fusion, conservative_completion
from geospatial_vision.building_urban_fusion import selective_geometry, recover_coverage
from geospatial_vision.building_urban_metrics import urban_score
from geospatial_vision.building_identity_risk import identity_examples, FEATURES
from geospatial_vision.building_object_risk import structural_calibration

NAMES = (
    "fast",
    "current",
    "completed_native",
    "selective_strict",
    "selective_balanced",
    "selective_graph",
    "coverage_only",
    "urban_balanced",
    "urban_graph",
)
CORE_KEYS = ("complete50", "complete75", "visible50", "visible75")


def code_hash():
    # Bind the actual algorithm and transitive evaluation dependencies,
    # not an unversioned user-editable configuration.
    files = sorted(
        set(
            [
                Path(__file__),
                ROOT
                / "tooling/building_extraction/building_object_refinement.py",
                ROOT / "tooling/building_extraction/building_scale_pilot.py",
                ROOT / "tooling/building_extraction/building_urban_audit.py",
                *list((ROOT / "vision").glob("building*.py")),
            ]
        )
    )
    return canonical_sha(
        {
            str(p.relative_to(ROOT)).replace("\\", "/"): file_sha256(p)
            for p in files
        }
    )


def core_metrics(ids, truth, eligible, gsd):
    return {
        key: urban_score(
            ids, truth, eligible, gsd, threshold=t, complete_only=complete
        )
        for key, t, complete in (
            ("complete50", 0.5, True),
            ("complete75", 0.75, True),
            ("visible50", 0.5, False),
            ("visible75", 0.75, False),
        )
    }


def ratio(a, b):
    return a / b if b else None


def summarize_urban(rows):
    result = summarize(rows)
    core = {}
    for key in CORE_KEYS:
        items = [r["urban"][key] for r in rows]
        known = [r for r in items if r["known_gsd"]]
        n, m, k = (
            sum(r[c] for r in known) for c in ("core_tp", "core_fp", "core_fn")
        )
        bins = {}
        for name in sorted({n for r in items for n in r["sizes"]}):
            total, matched = (
                sum(r["sizes"].get(name, {}).get(c, 0) for r in items)
                for c in ("reference", "matched")
            )
            bins[name] = {
                "reference": total,
                "matched": matched,
                "recall": ratio(matched, total),
            }
        core[key] = {
            "tp": n,
            "fp": m,
            "fn": k,
            "reference": n + k,
            "known_gsd_samples": len(known),
            "f1": ratio(2 * n, 2 * n + m + k),
            "recall": ratio(n, n + k),
            "sizes": bins,
            **{
                c: sum(r[c] for r in items)
                for c in (
                    "excluded_reference",
                    "ignored_predictions",
                    "courtyard_reference",
                    "courtyard_preserved",
                    "topology_reference",
                    "topology_matched_preserved",
                    "one_to_many",
                    "many_to_one",
                    "many_to_many",
                )
            },
        }
    result["urban"] = core
    return result


def macro(regions):
    def average(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    return {
        **{
            key: average([r[key]["f1"] for r in regions.values()])
            for key in ("pixel", "all50", "all75", "complete75")
        },
        **{
            "urban_"
            + key: average(
                [
                    r["urban"][key]["f1"]
                    for r in regions.values()
                    if r["urban"][key]["reference"] > 0
                ]
            )
            for key in CORE_KEYS
        },
        "urban_complete75_regions": sum(
            r["urban"]["complete75"]["reference"] > 0 for r in regions.values()
        ),
    }


def compare(candidate, baseline):
    """Development screening, not a formal independent holdout gate."""
    a, b = candidate["all"], baseline["all"]
    am, bm = candidate["macro"], baseline["macro"]

    def delta(x, y):
        return x - y if x is not None and y is not None else None

    delta_macro = {
        k: delta(am[k], bm[k]) for k in am if k != "urban_complete75_regions"
    }
    region_delta = {
        g: delta(r["all75"]["f1"], baseline["regions"][g]["all75"]["f1"])
        for g, r in candidate["regions"].items()
    }
    d = delta_macro["urban_complete75"]
    checks = {
        "core_complete75_gain_ge_1pp": d is not None and d >= 0.01,
        "region_macro_pixel_loss_le_1pp": delta_macro["pixel"] >= -0.01,
        "region_macro_all50_loss_le_1pp": delta_macro["all50"] >= -0.01,
        "region_macro_all75_noninferior": delta_macro["all75"] >= -0.01,
        "worst_region_all75_loss_le_5pp": all(
            x is not None and x >= -0.05 for x in region_delta.values()
        ),
        "background_fp_rate_increase_le_0_1pp": a[
            "background_false_positive_rate"
        ]
        <= b["background_false_positive_rate"] + 0.001,
    }
    return {
        "delta_macro": delta_macro,
        "region_all75_delta": region_delta,
        "checks": checks,
        "development_screen_passed": all(checks.values()),
        "qualified": False,
    }


def run(a):
    ds, models, readers = inputs(a)
    old = read_sealed(a.previous / "plan.json")
    prior = read_sealed(a.previous / "report.json")
    if (
        old["dataset_fingerprint"] != ds["fingerprint"]
        or old["bundles"] != models
        or old["mode"] != "validate"
        or old["code_sha256"] != prior_hash()
        or prior["plan_sha256"] != old["sha256"]
        or prior["test_evaluated"] is not False
    ):
        raise ValueError("Previous validation identity differs.")
    rows = [r for r in ds["samples"] if r["split"] == "validation"]
    if [r["sample_id"] for r in old["samples"]] != [r["id"] for r in rows]:
        raise ValueError("Previous sample coverage differs.")
    identity = sealed(
        {
            "schema": "geofathom-urban-development-1",
            "dataset_fingerprint": ds["fingerprint"],
            "previous_report": prior["sha256"],
            "bundles": models,
            "code_sha256": code_hash(),
            "sample_ids": [r["id"] for r in rows],
            "policies": list(NAMES),
            "core_area_m2": 30,
            "test_evaluated": False,
            "qualification": "validation_only",
        }
    )
    a.output.mkdir(parents=True, exist_ok=True)
    plan = a.output / "plan.json"
    if plan.exists():
        if read_sealed(plan) != identity:
            raise ValueError(
                "Urban study identity changed; choose a fresh output."
            )
    else:
        write_json(plan, identity)
    if (a.output / "report.json").exists():
        raise ValueError("Completed urban report already exists.")
    work = a.output / "samples"
    work.mkdir(exist_ok=True)
    all_rows = {n: [] for n in NAMES}
    risk = {n: [] for n in ("current", "urban_balanced", "urban_graph")}
    for index, row in enumerate(rows):
        key = row["id"]
        item = old["samples"][index]
        path = work / f"{index:04d}.json"
        if path.exists():
            saved = read_sealed(path)
            if (
                saved["plan_sha256"] != identity["sha256"]
                or saved["sample_id"] != key
                or set(saved["records"]) != set(NAMES)
            ):
                raise ValueError("Urban work receipt mismatch.")
        else:
            uni = readers["unibuild"][key][0]
            pix = readers["pix2poly"][key][1]
            sam = readers["sampolybuild"][key][1]
            v = uni["valid"]
            p = uni["probability"]
            gsd = (item["gsd_x_m"], item["gsd_y_m"])
            with rasterio.open(row["paths"]["labels"]) as src:
                eligible = v & (src.read_masks(1) > 0)
            with rasterio.open(row["paths"]["instances"]) as src:
                truth = src.read(1)
            candidates = {}
            diagnostics = {}

            def add(name, fn, base=0.0):
                start = time.monotonic()
                value = fn()
                if isinstance(value, tuple):
                    ids, d = value
                    diagnostics[name] = d
                else:
                    ids = value
                candidates[name] = (ids, base + time.monotonic() - start)
                return ids

            fast = add(
                "fast",
                lambda: separate_components(
                    v & (p >= 0.5),
                    np.maximum(p, 0),
                    seed_distance=6,
                    graph=True,
                ).astype(np.int32),
            )
            base = add("current", lambda: vector_consensus(sam, pix, uni))
            start = time.monotonic()
            native, _ = object_fusion(sam, pix, fast, uni, gsd)
            native_time = time.monotonic() - start + candidates["fast"][1]
            add(
                "completed_native",
                lambda: conservative_completion(native, uni, gsd),
                native_time,
            )
            for mode, name in (
                ("strict", "selective_strict"),
                ("balanced", "selective_balanced"),
                ("split", "selective_graph"),
            ):
                add(
                    name,
                    lambda mode=mode: selective_geometry(
                        base, pix, fast, uni, gsd, mode=mode
                    ),
                    candidates["current"][1] + candidates["fast"][1],
                )
            add(
                "coverage_only",
                lambda: recover_coverage(base, fast, uni, gsd),
                candidates["current"][1] + candidates["fast"][1],
            )
            for name, source in (
                ("urban_balanced", "selective_balanced"),
                ("urban_graph", "selective_graph"),
            ):
                add(
                    name,
                    lambda source=source: recover_coverage(
                        candidates[source][0], fast, uni, gsd
                    ),
                    candidates[source][1],
                )
            records = {
                n: {
                    "sample_id": key,
                    "region": row["region"],
                    "group": row["group"],
                    "metrics": counts(ids, truth, eligible, gsd),
                    "urban": core_metrics(ids, truth, eligible, gsd),
                    "postprocess_seconds": elapsed,
                }
                for n, (ids, elapsed) in candidates.items()
            }
            # Verify the controls against the previous per-sample receipts.
            receipt = read_sealed(a.previous / "samples" / f"{index:04d}.json")
            if (
                receipt["sha256"]
                != prior["sample_receipts"][f"{index:04d}.json"]
                or receipt["sample_id"] != key
                or receipt["plan_sha256"] != old["sha256"]
            ):
                raise ValueError("Previous evaluation receipt changed.")
            for n in ("fast", "current", "completed_native"):
                if (
                    records[n]["metrics"]
                    != receipt["measurements"][n]["metrics"]
                ):
                    raise ValueError(
                        "Urban control metric differs: " + key + " / " + n
                    )
            examples = {}
            for n in risk:
                ex = identity_examples(
                    candidates[n][0],
                    truth,
                    p,
                    v,
                    eligible,
                    gsd,
                    (pix, sam, *([np.zeros_like(pix)] * 3)),
                )
                examples[n] = [
                    {
                        **e,
                        "features": e["features"][:8],
                        "split": "validation",
                        "group": row["region"],
                    }
                    for e in ex
                ]
            saved = sealed(
                {
                    "plan_sha256": identity["sha256"],
                    "sample_id": key,
                    "records": records,
                    "risk": examples,
                    "diagnostics": diagnostics,
                }
            )
            with TemporaryDirectory(prefix=".urban-", dir=work) as temp:
                stage = Path(temp) / "receipt.json"
                write_json(stage, saved)
                stage.replace(path)
        for n, r in saved["records"].items():
            all_rows[n].append(r)
        for n, ex in saved["risk"].items():
            risk[n].extend(ex)
        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            print(f"Urban validation {index+1}/{len(rows)}: {key}", flush=True)
    result = {}
    for n, rr in all_rows.items():
        regions = {
            g: summarize_urban([r for r in rr if r["region"] == g])
            for g in sorted({r["region"] for r in rr})
        }
        result[n] = {
            "all": summarize_urban(rr),
            "regions": regions,
            "macro": macro(regions),
        }
    baseline = result["current"]
    screens = {
        n: compare(r, baseline)
        for n, r in result.items()
        if n not in ("fast", "current", "completed_native")
    }
    calibration = {
        n: {
            k: structural_calibration(ex, k, feature_names=FEATURES[:8])
            for k in ("correct", "correct75")
        }
        for n, ex in risk.items()
    }
    report = sealed(
        {
            "plan_sha256": identity["sha256"],
            "qualification": "validation_only",
            "test_evaluated": False,
            "model_promoted": False,
            "candidates": result,
            "screens": screens,
            "risk": calibration,
            "sample_receipts": {
                p.name: read_sealed(p)["sha256"]
                for p in sorted(work.glob("*.json"))
            },
            "limitations": [
                "Core area scores apply to known-GSD objects only; Chicago remains in all-scale scores.",
                "Complete reference means no observed crop/unknown contact, not certified full building.",
                "Area bins use visible raster area; the complete-object subset is primary.",
                "Core F1 counts unmatched predictions >=30m2, matches to smaller valid references are not false positives.",
                "Development gates are not independent qualification; no neural inference or test scoring.",
            ],
        }
    )
    write_json(a.output / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(a.output / "report.json"),
                "samples": len(rows),
                "candidates": {
                    n: {
                        "pixel": r["all"]["pixel"]["f1"],
                        "all50": r["all"]["all50"]["f1"],
                        "all75": r["all"]["all75"]["f1"],
                        "core_complete75": r["all"]["urban"]["complete75"][
                            "f1"
                        ],
                        "region_macro_core_complete75": r["macro"][
                            "urban_complete75"
                        ],
                    }
                    for n, r in result.items()
                },
                "development_screens": screens,
                "qualification": "validation_only",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/building-multiregion-development/dataset.json",
    )
    p.add_argument(
        "--results",
        type=Path,
        default=ROOT / "data/building-multiregion-results",
    )
    p.add_argument("--previous", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    a.previous = a.previous or a.results / "object-refinement-validate"
    a.output = a.output or a.results / "urban-study"
    for key in ("dataset", "results", "previous", "output"):
        setattr(a, key, getattr(a, key).resolve())
    run(a)
