"""Validation-only experiment: fixed baseline, fragment repair and hybrid views."""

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

import numpy as np
import rasterio
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geospatial_vision.building_dataset import load_dataset
from geospatial_vision.building_ensemble_study import ensemble_fields
from geospatial_vision.building_prediction import predict_image
from geospatial_vision.building_refinement import (
    merge_fragments,
    overlap_diagnostics,
    hybrid_fields,
    joint_ridge,
    refine_mask,
    grouped_temperature_nll,
    spatial_view_fusion,
)
from geospatial_vision.building_study import score_fields, aggregate, _identity
from geospatial_vision.building_calibration import TemperatureFit, TEMPERATURES
from geospatial_vision.building_instance_quality import instance_records, ranked_metrics, crossfit_object_quality
from geospatial_vision.building_reliability import fuse_reliability


def run(dataset_path, models, output, device):
    if output.exists():
        raise ValueError("Preserve the existing experiment output.")
    dataset = load_dataset(dataset_path)
    identities = [_identity(m) for m in models]
    rows = [r for r in dataset["samples"] if r["split"] == "validation"]
    records = {}
    calibration = {}
    group_fits = {}

    def collect(
        name,
        fields,
        row,
        reference,
        mode="adaptive",
        repair=False,
        threshold=0.35,
        mask=None,
    ):
        metrics, ids = score_fields(
            fields, row, threshold, mode, 6, mask_override=mask
        )
        if repair:
            ids = merge_fragments(
                ids,
                np.maximum(fields["probability"], 0),
                fields.get("boundary"),
            )
            metrics, _ = score_fields(
                fields,
                row,
                threshold,
                mode,
                6,
                instance_override=ids,
                mask_override=mask,
            )
        records.setdefault(name, []).append(
            {
                "sample_id": row["id"],
                "region": row["region"],
                "group": row["group"],
                "metrics": metrics,
                "overlap": overlap_diagnostics(ids, reference),
                "instance_quality": instance_records(
                    ids, reference, fields["probability"]
                )
                if name.endswith(("_graph", "_adaptive"))
                else None,
            }
        )

    for index, row in enumerate(rows):
        print(f"Validation {index+1}/{len(rows)}: {row['id']}", flush=True)
        fields = {}
        views = {}
        for augmentation in ("flips", "multiscale"):
            a, b = [
                predict_image(
                    row["paths"]["image"],
                    m,
                    device=device,
                    augmentation=augmentation,
                )
                for m in models
            ]
            views[augmentation] = (a, b)
            fields[augmentation] = ensemble_fields(a, b, 0.5, "fixed")
        fields["hybrid"] = hybrid_fields(fields["flips"], fields["multiscale"])
        fields["spatial"] = spatial_view_fusion(
            views["flips"][0],
            views["multiscale"][0],
            views["flips"][1],
            views["multiscale"][1],
        )
        a, b = [
            hybrid_fields(x, y)
            for x, y in zip(views["flips"], views["multiscale"])
        ]
        da, db = [
            np.abs(x["probability"] - y["probability"])
            for x, y in zip(views["flips"], views["multiscale"])
        ]
        fields["reliability"] = {
            **a,
            "probability": fuse_reliability(
                a["probability"], b["probability"], da, db, a["valid"]
            ),
        }
        with rasterio.open(row["paths"]["labels"]) as src:
            truth = src.read(1, masked=True)
        valid = fields["flips"]["valid"] & ~np.ma.getmaskarray(truth)
        if row["paths"].get("instances"):
            with rasterio.open(row["paths"]["instances"]) as src:
                reference = np.where(valid, src.read(1), 0)
        else:
            reference = ndi.label(valid & (truth.data == 1))[0]
        for name, f in fields.items():
            fit = calibration.setdefault(name, TemperatureFit())
            fit.update(f["probability"][valid], truth.data[valid])
            group = group_fits.setdefault(name, {}).setdefault(
                row["group"], TemperatureFit()
            )
            group.update(f["probability"][valid], truth.data[valid])
            collect(name + "_adaptive", f, row, reference)
            collect(name + "_graph", f, row, reference, mode="graph")
            collect(name + "_repair", f, row, reference, repair=True)
            guided = {
                **f,
                "boundary": joint_ridge(
                    f["probability"],
                    f.get("boundary"),
                    f.get("distance"),
                    valid,
                ),
            }
            collect(name + "_joint_ridge", guided, row, reference)
            collect(name + "_joint_repair", guided, row, reference, repair=True)
            mask = refine_mask(f["probability"], valid, 0.35, f.get("boundary"))
            collect(
                name + "_contour",
                guided,
                row,
                reference,
                repair=True,
                mask=mask,
            )
        collect(
            "flips_connected", fields["flips"], row, reference, mode="connected"
        )
        collect(
            "flips_watershed", fields["flips"], row, reference, mode="watershed"
        )
        oracle = {
            "valid": fields["flips"]["valid"],
            "probability": (truth.data == 1).astype(np.float32),
        }
        collect(
            "oracle_mask_connected",
            oracle,
            row,
            reference,
            mode="connected",
            threshold=0.5,
        )
    if [_identity(m) for m in models] != identities or load_dataset(
        dataset_path, verify_pixels=False
    )["fingerprint"] != dataset["fingerprint"]:
        raise ValueError("Experiment inputs changed.")
    report = {
        "dataset_fingerprint": dataset["fingerprint"],
        "models": identities,
        "device": device,
        "test_used": False,
        "parameters": {
            "weight": 0.5,
            "threshold": 0.35,
            "seed_distance": 6,
            "hybrid_scale_weight": 0.35,
            "fragment_fraction": 0.25,
            "ridge_limit": 0.35,
            "spatial_window_pixels": 9,
            "spatial_secondary_weight_range": [1 / 3, 2 / 3],
        },
        "calibration_validation_fit": {
            k: v.result() for k, v in calibration.items()
        },
        "calibration_group_crossfit": {
            k: grouped_temperature_nll(v, TEMPERATURES)
            for k, v in group_fits.items()
        },
        "results": {
            k: {
                "aggregate": aggregate(v),
                "records": v,
                "ranked_instance_metrics": ranked_metrics(
                    [r["instance_quality"] for r in v]
                )
                if v[0]["instance_quality"] is not None
                else None,
                "object_quality_calibration": crossfit_object_quality(
                    [(r["group"], r["instance_quality"]) for r in v]
                )
                if v[0]["instance_quality"] is not None
                else None,
            }
            for k, v in records.items()
        },
        "note": "Exploratory validation only; oracle is not deployable. Overlap counts are diagnostic, not causal or mutually exclusive. Calibration fit is not independently verified.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for k, v in report["results"].items():
        a = v["aggregate"]
        print(
            f"{k:24} pixel={a['classes'][1]['f1']:.5f} object50={a['objects_50']['f1']:.5f} object75={a['objects_75']['f1']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--models", nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.dataset, args.models, args.output, args.device)
