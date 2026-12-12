"""Freeze and score fixed operating modes on a complete held-out split.

Use a new dataset with reviewed provenance for a prospective independence
study. Existing INRIA test chips are diagnostic only. Never rank or tune here.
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
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geospatial_vision.building_dataset import load_dataset, canonical_sha
from geospatial_vision.building_holdout import seal, read_protocol, check_model, check_development_isolation
from geospatial_vision.building_disagreement import instance_disagreement
from geospatial_vision.building_study import _identity, balanced_validation_score
from geospatial_vision.building_qualification import paired_gate
from geospatial_vision.building_prediction import predict_image
from geospatial_vision.building_ensemble_study import ensemble_fields
from tooling.building_external_study import read_bundle, evaluate, public_aggregate


def freeze(
    dataset_path, validation_dataset_path, baseline, bundles, output, audit=None
):
    dataset = load_dataset(dataset_path)
    validation = load_dataset(validation_dataset_path)
    manifests = {}
    for path in bundles:
        name, m, reader = read_bundle(path, validation, lazy=True)
        reader.verify_all()
        if name in manifests:
            raise ValueError("Duplicate external validation model.")
        manifests[name] = m
    check_development_isolation(dataset, validation)
    plan = seal(dataset, [_identity(m) for m in baseline], manifests, audit)
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
    print(
        json.dumps(
            {
                "protocol": str(output),
                "sha256": plan["sha256"],
                "source_audit": plan["source_audit"]["status"],
            },
            indent=2,
        )
    )
    return plan


def score(dataset_path, protocol_path, bundles, output, device):
    dataset = load_dataset(dataset_path)
    plan = read_protocol(protocol_path, dataset)
    output = Path(output)
    if output.exists():
        raise ValueError("Holdout report is immutable; choose a new directory.")
    models = [m["id"] for m in plan["baseline_models"]]
    if [_identity(m) for m in models] != plan["baseline_models"]:
        raise ValueError("Baseline changed after protocol freeze.")
    import rasterio

    pixels = 0
    for row in dataset["samples"]:
        if row["split"] == "test":
            with rasterio.open(row["paths"]["image"]) as src:
                pixels = max(pixels, src.width * src.height)
    if pixels * 24 > 768 * 1024**2:
        raise ValueError(
            "Single holdout sample exceeds retained prediction grid allowance."
        )
    fields = {}
    receipts = {}
    for path in bundles:
        name, m, data = read_bundle(
            path,
            dataset,
            split="test",
            protocol_sha256=plan["sha256"],
            lazy=True,
        )
        check_model(plan, m["model"], m["settings"])
        if name in fields:
            raise ValueError("Duplicate holdout model.")
        fields[name] = data
        receipts[name] = m["sha256"]
    if set(fields) != set(plan["models"]):
        raise ValueError(
            "Complete holdout predictions required for every frozen model."
        )
    rows = [r for r in dataset["samples"] if r["split"] == "test"]
    records = {mode: [] for mode in plan["modes"]}
    for row in rows:
        base = ensemble_fields(
            *[
                predict_image(
                    row["paths"]["image"],
                    m,
                    device=device,
                    augmentation="flips",
                )
                for m in models
            ],
            0.5,
        )
        external = {n: values[row["id"]] for n, values in fields.items()}
        if any(
            not np.array_equal(base["valid"], value[0]["valid"])
            for value in external.values()
        ):
            raise ValueError("Holdout validity mismatch.")
        for mode, recipe in plan["modes"].items():
            metrics, ids, prediction_fields, diag = evaluate(
                recipe, base, external, row
            )
            partition = None
            if "instances" in row["paths"]:
                with (
                    rasterio.open(row["paths"]["instances"]) as ref_ds,
                    rasterio.open(row["paths"]["labels"]) as label_ds,
                ):
                    truth = ref_ds.read(1)
                    valid = prediction_fields["valid"] & (
                        label_ds.read_masks(1) > 0
                    )
                partition = instance_disagreement(
                    np.where(valid, truth, 0), np.where(valid, ids, 0), valid
                )
            records[mode].append(
                {
                    "sample_id": row["id"],
                    "region": row["region"],
                    "group": row["group"],
                    "metrics": metrics,
                    "diagnostics": diag,
                    "reference_partition_disagreement": partition,
                }
            )
    results = {}
    for mode, recipe in plan["modes"].items():
        rec = records[mode]
        results[mode] = {
            "recipe": recipe,
            "aggregate": public_aggregate(rec, recipe),
            "balanced": balanced_validation_score(rec),
            "regions": {
                r: public_aggregate(
                    [x for x in rec if x["region"] == r], recipe
                )
                for r in sorted({x["region"] for x in rec})
            },
            "paired_gate": None
            if mode == "baseline"
            else paired_gate(records["baseline"], rec),
        }
    if (
        read_protocol(protocol_path, dataset) != plan
        or [_identity(m) for m in models] != plan["baseline_models"]
        or load_dataset(dataset_path, verify_pixels=False)["fingerprint"]
        != dataset["fingerprint"]
    ):
        raise ValueError("Frozen inputs changed during evaluation.")
    for path in bundles:
        n, m, _ = read_bundle(
            path, dataset, split="test", protocol_sha256=plan["sha256"]
        )
        if receipts[n] != m["sha256"]:
            raise ValueError("Holdout receipts changed.")
    # Compare the new recipes with the actual strong native baseline, not
    # merely the legacy ONNX ensemble. All comparisons are predeclared.
    direct = {}
    for candidate, reference in (
        ("research", "precision"),
        ("shape_candidate", "precision"),
        ("shape_candidate", "research"),
        ("legacy_consensus", "precision"),
    ):
        if candidate in records and reference in records:
            direct[candidate + "_vs_" + reference] = paired_gate(
                records[reference], records[candidate]
            )
    report = {
        "protocol_sha256": plan["sha256"],
        "direct_paired_comparisons": direct,
        "dataset_fingerprint": dataset["fingerprint"],
        "source_audit": plan["source_audit"],
        "test_evaluated": True,
        "test_used_for_selection": False,
        "qualification": "fixed_holdout_diagnostic",
        "external_receipts": receipts,
        "device": device,
        "results": results,
        "records": records,
        "note": "No automatic winner, promotion, or pretraining-independence claim. A paired gate is conditional on the supplied holdout.",
    }
    report["sha256"] = canonical_sha(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".holdout-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        with (stage / "metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "mode",
                    "region",
                    "pixel_f1",
                    "pixel_iou",
                    "object50",
                    "object75",
                    "instance_boundary_f1",
                ]
            )
            for mode, r in results.items():
                for region, a in [
                    ("all", r["aggregate"]),
                    *r["regions"].items(),
                ]:
                    writer.writerow(
                        [
                            mode,
                            region,
                            a["classes"][1]["f1"],
                            a["classes"][1]["iou"],
                            a["objects_50"]["f1"],
                            a["objects_75"]["f1"],
                            a["instance_boundary_f1"],
                        ]
                    )
        stage.replace(output)
    print(
        json.dumps(
            {
                "qualification": report["qualification"],
                "source_audit": report["source_audit"]["status"],
                "results": {
                    n: {
                        "balanced": r["balanced"],
                        "gate": r["paired_gate"]["status"]
                        if r["paired_gate"]
                        else None,
                    }
                    for n, r in results.items()
                },
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("freeze", "score"):
        q = sub.add_parser(action)
        q.add_argument("--dataset", type=Path, required=True)
        q.add_argument("--bundles", type=Path, nargs=3, required=True)
        q.add_argument("--output", type=Path, required=True)
        if action == "freeze":
            q.add_argument("--validation-dataset", type=Path, required=True)
            q.add_argument("--baseline", nargs=2, required=True)
            q.add_argument("--source-audit", type=Path)
        else:
            q.add_argument("--protocol", type=Path, required=True)
            q.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.action == "freeze":
        freeze(
            a.dataset,
            a.validation_dataset,
            a.baseline,
            a.bundles,
            a.output,
            json.loads(a.source_audit.read_text(encoding="utf-8"))
            if a.source_audit
            else None,
        )
    else:
        score(a.dataset, a.protocol, a.bundles, a.output, a.device)
