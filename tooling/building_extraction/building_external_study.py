"""Compare pretrained external predictions on the original validation chips.

No test selection or external model execution occurs here. A real model receipt
is required for every validation image; partial smoke runs cannot be ranked.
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
from pathlib import Path
import sys
import importlib.metadata as metadata
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.features import shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import load_dataset, canonical_sha
from geospatial_vision.building_external import (
    CATALOG,
    read_prediction,
    polygon_fields,
    supported_instances,
    vector_consensus,
    corroborated_additions,
)
from geospatial_vision.building_prediction import predict_image
from geospatial_vision.building_ensemble_study import ensemble_fields
from geospatial_vision.building_study import aggregate, balanced_validation_score, score_fields, _identity
from geospatial_vision.building_router import image_features, crossfit_router, structure_features, guarded_router
from geospatial_vision.building_shape_consensus import refined_corroboration
from geospatial_vision.building_object_risk import object_examples, calibrate, structural_examples, structural_calibration
from tooling.building_advanced_study import BASELINE, code_identity, select
from geospatial_vision.building_study_cache import open_workspace, save_sample, load_sample


def read_bundle(
    path, dataset, *, split="validation", protocol_sha256=None, lazy=False
):
    if split not in ("validation", "test") or (split == "test") != (
        protocol_sha256 is not None
    ):
        raise ValueError("Test bundles require the frozen protocol hash.")
    root = Path(path).resolve()
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    name = m.get("model", {}).get("name")
    if (
        name not in CATALOG
        or m.get("sha256")
        != canonical_sha({k: v for k, v in m.items() if k != "sha256"})
        or m.get("dataset_fingerprint") != dataset["fingerprint"]
        or m.get("test_evaluated") is not False
        or m["model"].get("revision") != CATALOG[name]["revision"]
        or m.get("settings", {}).get("split") != split
        or m["settings"].get("holdout_protocol_sha256") != protocol_sha256
        or m["settings"].get("checkpoint_loading") != "weights_only"
    ):
        raise ValueError("Invalid external validation receipt.")
    rows = [r for r in dataset["samples"] if r["split"] == split]
    entries = m.get("samples", [])
    if len(entries) != len(rows) or len({r["id"] for r in entries}) != len(
        rows
    ):
        raise ValueError(
            "Incomplete external validation coverage; smoke runs are not rankable."
        )
    by_id = {e["id"]: e for e in entries}
    if set(by_id) != {r["id"] for r in rows}:
        raise ValueError("External prediction IDs differ from dataset.")
    indexed = {}
    for i, r in enumerate(rows):
        e = by_id[r["id"]]
        expected = f"sample-{i:06d}"
        if e["folder"] != expected:
            raise ValueError("Unexpected prediction folder.")
        indexed[r["id"]] = (r, e, expected)
    reader = BundleReader(root, name, m, indexed)
    return name, m, reader if lazy else {key: reader[key] for key in indexed}


class BundleReader:
    """Load and authenticate exactly one prediction grid on demand."""

    def __init__(self, root, name, manifest, indexed):
        self.root = root
        self.name = name
        self.manifest = manifest
        self.indexed = indexed

    def __getitem__(self, key):
        row, entry, folder = self.indexed[key]
        field, ids, receipt = read_prediction(
            self.root / folder, row["paths"]["image"], self.name
        )
        if (
            receipt["sha256"] != entry["prediction_sha256"]
            or receipt["model"] != self.manifest["model"]
            or receipt["settings"] != self.manifest["settings"]
        ):
            raise ValueError(
                "External prediction receipt differs from its bundle."
            )
        return field, ids, receipt

    def verify_all(self):
        for key in self.indexed:
            self[key]


def recipes(names):
    result = [{"name": "baseline", "kind": "semantic", **BASELINE}]
    if "unibuild" in names:
        for weight in (0.0, 0.25, 0.5, 0.75):
            for threshold in (0.30, 0.35, 0.50, 0.65):
                for mode in ("adaptive", "graph"):
                    result.append(
                        {
                            "name": "unibuild",
                            "kind": "semantic",
                            "baseline_weight": weight,
                            "probability_threshold": threshold,
                            "instance_mode": mode,
                            "seed_distance": 6,
                        }
                    )
    vectors = [n for n in ("sampolybuild", "pix2poly") if n in names]
    for name in vectors:
        result.append(
            {"name": name, "kind": "native_instances", "support": None}
        )
        for semantic in (
            ("baseline", "unibuild") if "unibuild" in names else ("baseline",)
        ):
            for support in (0.35, 0.50, 0.65):
                result.append(
                    {
                        "name": name,
                        "kind": "supported_instances",
                        "semantic": semantic,
                        "support": support,
                    }
                )
    if len(vectors) == 2:
        for primary, secondary in (vectors, vectors[::-1]):
            for semantic in (
                ("baseline", "unibuild")
                if "unibuild" in names
                else ("baseline",)
            ):
                result.append(
                    {
                        "name": "consensus",
                        "kind": "consensus",
                        "primary": primary,
                        "secondary": secondary,
                        "semantic": semantic,
                        "agreement": 0.5,
                        "support": 0.5,
                    }
                )
    if set(("unibuild", "pix2poly", "sampolybuild")) <= set(names):
        result.append(
            {
                "name": "corroborated",
                "kind": "corroborated_additive",
                "primary": "pix2poly",
                "secondary": "sampolybuild",
                "semantic": "unibuild",
                "agreement": 0.6,
                "support": 0.7,
            }
        )
        result.append(
            {
                "name": "refined_corroboration",
                "kind": "refined_corroboration",
                "primary": "pix2poly",
                "secondary": "sampolybuild",
                "semantic": "unibuild",
                "agreement": 0.6,
                "support": 0.7,
            }
        )
    return result


def evaluate(recipe, base, external, row):
    kind = recipe["kind"]
    diag = None
    if kind == "semantic":
        if recipe["name"] == "baseline":
            fields = base
        else:
            uni = external["unibuild"][0]
            fields = ensemble_fields(uni, base, recipe["baseline_weight"])
        metrics, ids = score_fields(
            fields,
            row,
            recipe["probability_threshold"],
            recipe["instance_mode"],
            recipe["seed_distance"],
        )
    else:
        name = recipe["name"]
        if kind == "native_instances":
            ids = external[name][1]
            diag = external[name][2]["diagnostics"]
        else:
            semantic = (
                base
                if recipe["semantic"] == "baseline"
                else external["unibuild"][0]
            )
            if kind == "supported_instances":
                ids = supported_instances(
                    external[name][1], semantic, threshold=recipe["support"]
                )
            elif kind in ("corroborated_additive", "refined_corroboration"):
                from geospatial_vision.building_instances import separate_components

                valid = semantic["valid"]
                p = semantic["probability"]
                fast = separate_components(
                    valid & (p >= 0.5),
                    np.maximum(p, 0),
                    seed_distance=6,
                    graph=True,
                ).astype(np.int32)
                combine = (
                    refined_corroboration
                    if kind == "refined_corroboration"
                    else corroborated_additions
                )
                ids, diag = combine(
                    external[recipe["primary"]][1],
                    fast,
                    external[recipe["secondary"]][1],
                    semantic,
                    agreement=recipe["agreement"],
                    support=recipe["support"],
                )
            else:
                ids, diag = vector_consensus(
                    external[recipe["primary"]][1],
                    external[recipe["secondary"]][1],
                    semantic,
                    agreement=recipe["agreement"],
                    support=recipe["support"],
                )
        fields = polygon_fields(ids, base["valid"])
        metrics, ids = score_fields(fields, row, 0.5, instance_override=ids)
    if kind != "semantic":
        metrics["probability_calibration"] = (
            "not_applicable_binary_instance_support"
        )
    return metrics, ids, fields, diag


def export_native(path, row, ids, fields, recipe):
    """Native raster IDs and vector features; pixel-only CRS remains unspecified."""
    path.mkdir(parents=True, exist_ok=False)
    with rasterio.open(row["paths"]["image"]) as src:
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
    profile.update(
        driver="GTiff", count=1, dtype="int32", nodata=None, compress="deflate"
    )
    with rasterio.open(path / "instances.tif", "w", **profile) as dst:
        dst.write(ids.astype(np.int32), 1)
    profile.update(dtype="uint8", nodata=255)
    with rasterio.open(path / "mask.tif", "w", **profile) as dst:
        dst.write(np.where(fields["valid"], ids > 0, 255).astype(np.uint8), 1)
    if recipe["kind"] == "semantic":
        profile.update(dtype="float32", nodata=-1)
        with rasterio.open(path / "probability.tif", "w", **profile) as dst:
            dst.write(
                np.where(fields["valid"], fields["probability"], -1).astype(
                    np.float32
                ),
                1,
            )
    features = [
        {
            "type": "Feature",
            "properties": {"instance_id": int(v)},
            "geometry": g,
        }
        for g, v in shapes(
            ids.astype(np.int32), mask=ids > 0, transform=transform
        )
    ]
    # GeoJSON RFC7946 expects longitude/latitude. Keep native coordinates in a
    # clearly marked custom feature bundle rather than claiming WGS84.
    (path / "footprints.json").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": features,
                "coordinate_space": "native_crs" if crs else "pixel_grid",
                "crs_wkt": crs.to_wkt() if crs else None,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def public_aggregate(records, recipe):
    result = aggregate(records)
    if recipe["kind"] != "semantic":
        result.update(
            {
                "brier_score": None,
                "ece": None,
                "ece_aggregation": None,
                "probability_calibration": "not_applicable_binary_instance_support",
            }
        )
    return result


def stratified_metrics(records, recipe):
    def table(key):
        result = {}
        for name in sorted({r[key] for r in records}):
            rows = [r for r in records if r[key] == name]
            a = public_aggregate(rows, recipe)
            result[name] = {
                "samples": len(rows),
                "valid_pixels": a["valid_pixels"],
                "pixel_f1": a["classes"][1]["f1"],
                "pixel_iou": a["classes"][1]["iou"],
                "object50": a["objects_50"]["f1"],
                "object75": a["objects_75"]["f1"],
                "instance_boundary_f1": a["instance_boundary_f1"],
            }
        return result

    regions, groups = table("region"), table("group")
    keys = (
        "pixel_f1",
        "pixel_iou",
        "object50",
        "object75",
        "instance_boundary_f1",
    )

    def macro(data):
        return {k: float(np.mean([r[k] for r in data.values()])) for k in keys}

    return {
        "regions": regions,
        "groups": groups,
        "region_macro": macro(regions),
        "group_macro": macro(groups),
        "scope": "Equal weight per region or supplied source group; independence not established.",
    }


def run(dataset_path, baseline, bundles, output, device, *, resume=False):
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a fresh comparison output.")
    if (
        len(baseline) != 2
        or baseline[0] == baseline[1]
        or not 1 <= len(bundles) <= 3
    ):
        raise ValueError(
            "Choose two baseline models and one to three external bundles."
        )
    dataset = load_dataset(dataset_path)
    rows = [r for r in dataset["samples"] if r["split"] == "validation"]
    # Bound one sample, not the total validation corpus.
    largest = 0
    for row in rows:
        with rasterio.open(row["paths"]["image"]) as src:
            largest = max(largest, src.width * src.height)
    if largest * (48 + 12 * len(bundles)) > 768 * 1024**2:
        raise ValueError(
            "Single-sample external comparison exceeds retained-grid allowance."
        )
    ids = [_identity(m) for m in baseline]
    upstream = {}
    fields = {}
    for bundle in bundles:
        name, manifest, results = read_bundle(bundle, dataset, lazy=True)
        if name in upstream:
            raise ValueError("Duplicate external candidate.")
        upstream[name] = manifest
        fields[name] = results
    grid = recipes(upstream)
    records = [[] for _ in grid]
    risk_rows = []
    structural_rows = []
    risk_limit = 250_000
    risk_overflow = False
    code = canonical_sha(
        {
            "core": code_identity(),
            "study": file_sha256(Path(__file__)),
            "router": file_sha256(
                (
                    Path(__file__).resolve().parents[2]
                    / "geospatial_vision/integration/building_router.py"
                )
            ),
            "object_risk": file_sha256(
                (
                    Path(__file__).resolve().parents[2]
                    / "geospatial_vision/evaluation/building_object_risk.py"
                )
            ),
            "shape_consensus": file_sha256(
                (
                    Path(__file__).resolve().parents[2]
                    / "geospatial_vision/reconstruction/building_shape_consensus.py"
                )
            ),
        }
    )
    runtime = {}
    for package in (
        "numpy",
        "scipy",
        "shapely",
        "rasterio",
        "onnxruntime",
        "onnxruntime-gpu",
        "scikit-learn",
    ):
        try:
            runtime[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    output.parent.mkdir(parents=True, exist_ok=True)
    workspace, work_sha = open_workspace(
        output.with_name(output.name + ".work"),
        {
            "dataset_fingerprint": dataset["fingerprint"],
            "baseline_models": ids,
            "external_receipts": {n: m["sha256"] for n, m in upstream.items()},
            "device": device,
            "runtime": runtime,
            "code_sha256": code,
            "recipes": grid,
            "risk_limit": risk_limit,
        },
        resume,
    )
    with TemporaryDirectory(
        prefix=".external-study-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for i, row in enumerate(rows):
            print(f"validation {i+1}/{len(rows)} {row['id']}", flush=True)
            external = {
                name: results[row["id"]] for name, results in fields.items()
            }
            if (workspace / f"sample-{i:06d}").exists():
                receipt = load_sample(workspace, i, work_sha, row, len(grid))
                print("  verified completed sample", flush=True)
            else:
                base = ensemble_fields(
                    *[
                        predict_image(
                            row["paths"]["image"],
                            m,
                            device=device,
                            augmentation="flips",
                        )
                        for m in baseline
                    ],
                    0.5,
                )
                if any(
                    not np.array_equal(base["valid"], x[0]["valid"])
                    for x in external.values()
                ):
                    raise ValueError(
                        "Candidate and baseline source validity differ."
                    )
                sample_records = []
                sample_risk = []
                sample_structural = []
                for j, r in enumerate(grid):
                    metrics, instance, field, diag = evaluate(
                        r, base, external, row
                    )
                    if (
                        r.get("name") == "unibuild"
                        and r.get("baseline_weight") == 0.0
                        and r.get("probability_threshold") == 0.5
                        and r.get("instance_mode") == "graph"
                        and "instances" in row["paths"]
                    ):
                        with (
                            rasterio.open(row["paths"]["instances"]) as ref,
                            rasterio.open(row["paths"]["labels"]) as labels,
                        ):
                            truth = ref.read(1)
                            valid = field["valid"] & (labels.read_masks(1) > 0)
                        sample_risk.extend(
                            {**e, "group": row["group"], "split": row["split"]}
                            for e in object_examples(
                                instance, truth, field["probability"], valid
                            )
                        )
                        if (
                            "pix2poly" in external
                            and "sampolybuild" in external
                        ):
                            sample_structural.extend(
                                {
                                    **e,
                                    "group": row["group"],
                                    "split": row["split"],
                                }
                                for e in structural_examples(
                                    instance,
                                    truth,
                                    field["probability"],
                                    valid,
                                    external["pix2poly"][1],
                                    external["sampolybuild"][1],
                                )
                            )
                    sample_records.append(
                        {
                            "sample_id": row["id"],
                            "region": row["region"],
                            "group": row["group"],
                            "metrics": metrics,
                            "external_diagnostics": diag,
                        }
                    )
                receipt = save_sample(
                    workspace,
                    i,
                    work_sha,
                    row,
                    base,
                    sample_records,
                    sample_risk,
                    sample_structural,
                )
                del base, instance, field
            for j, record in enumerate(receipt["records"]):
                records[j].append(record)
            if (
                not risk_overflow
                and max(
                    len(risk_rows) + len(receipt["risk"]),
                    len(structural_rows) + len(receipt["structural"]),
                )
                <= risk_limit
            ):
                risk_rows.extend(receipt["risk"])
                structural_rows.extend(receipt["structural"])
            else:
                risk_overflow = True
                risk_rows.clear()
                structural_rows.clear()
            del external, receipt
        router = {
            "evaluated": False,
            "reason": "Both fixed Fast and Precision candidates are required.",
            "qualified": False,
        }
        guarded = {
            "evaluated": False,
            "qualified": False,
            "reason": "Missing fixed candidates.",
        }
        fast_recipe = {
            "name": "unibuild",
            "kind": "semantic",
            "baseline_weight": 0.0,
            "probability_threshold": 0.5,
            "instance_mode": "graph",
            "seed_distance": 6,
        }
        precision_recipe = {
            "name": "pix2poly",
            "kind": "native_instances",
            "support": None,
        }
        if fast_recipe in grid and precision_recipe in grid:
            fast_records = records[grid.index(fast_recipe)]
            precision_records = records[grid.index(precision_recipe)]
            evidence = []
            for row, a, b in zip(rows, fast_records, precision_records):
                with rasterio.open(row["paths"]["image"]) as ds:
                    rgb = ds.read([1, 2, 3], masked=True)
                valid = ~np.ma.getmaskarray(rgb).any(0)
                evidence.append(
                    {
                        "sample_id": row["id"],
                        "group": row["group"],
                        "region": row["region"],
                        "split": row["split"],
                        "features": image_features(
                            np.moveaxis(rgb.data, 0, -1), valid
                        ),
                        "structure_features": structure_features(
                            np.moveaxis(rgb.data, 0, -1), valid
                        ),
                        "fast_score": balanced_validation_score([a])[
                            "balanced_f1"
                        ],
                        "precision_score": balanced_validation_score([b])[
                            "balanced_f1"
                        ],
                    }
                )
            router = crossfit_router(evidence)
            guarded = guarded_router(evidence)
        winner = select(records, grid, 0)
        folds = []
        crossfit = []
        for group in sorted({r["group"] for r in rows}):
            if len({r["group"] for r in rows}) < 2:
                break
            j = select(records, grid, 0, excluded_group=group)
            folds.append({"group": group, "recipe": grid[j]})
            crossfit.extend(r for r in records[j] if r["group"] == group)
        for i, row in enumerate(rows):
            _, base = load_sample(
                workspace, i, work_sha, row, len(grid), arrays=True
            )
            external = {n: reader[row["id"]] for n, reader in fields.items()}
            _, instance, field, _ = evaluate(grid[winner], base, external, row)
            # Export the evaluation support, including reference unknown masks.
            with rasterio.open(row["paths"]["labels"]) as label_ds:
                valid = field["valid"] & (label_ds.read_masks(1) > 0)
            field = {**field, "valid": valid}
            export_native(
                stage / "selected" / f"sample-{i:06d}",
                row,
                instance,
                field,
                grid[winner],
            )
            del base, external, instance, field
        if (
            [_identity(m) for m in baseline] != ids
            or load_dataset(dataset_path, verify_pixels=False)["fingerprint"]
            != dataset["fingerprint"]
            or canonical_sha(
                {
                    "core": code_identity(),
                    "study": file_sha256(Path(__file__)),
                    "router": file_sha256(
                        (
                            Path(__file__).resolve().parents[2]
                            / "geospatial_vision/integration/building_router.py"
                        )
                    ),
                    "object_risk": file_sha256(
                        (
                            Path(__file__).resolve().parents[2]
                            / "geospatial_vision/evaluation/building_object_risk.py"
                        )
                    ),
                    "shape_consensus": file_sha256(
                        (
                            Path(__file__).resolve().parents[2]
                            / "geospatial_vision/reconstruction/building_shape_consensus.py"
                        )
                    ),
                }
            )
            != code
        ):
            raise ValueError(
                "Baseline, code or dataset changed during comparison."
            )
        # Receipt hashes bind the exact imported model settings/weights and predictions.
        for bundle in bundles:
            name, manifest, reader = read_bundle(bundle, dataset, lazy=True)
            reader.verify_all()
            if manifest != upstream[name]:
                raise ValueError(
                    "External prediction bundle changed during comparison."
                )
        plan = {
            "dataset_fingerprint": dataset["fingerprint"],
            "baseline_models": ids,
            "external_receipts": {n: m["sha256"] for n, m in upstream.items()},
            "device": device,
            "code_sha256": code,
            "grid": grid,
            "candidate": grid[winner],
            "test_used_for_selection": False,
            "workspace_sha256": work_sha,
            "runtime": runtime,
        }
        plan["sha256"] = canonical_sha(plan)
        report = {
            "selection": plan,
            "qualification": "validation_only",
            "test_evaluated": False,
            "validation": [
                {
                    "recipe": r,
                    "aggregate": public_aggregate(v, r),
                    "balanced": balanced_validation_score(v),
                    "stratified": stratified_metrics(v, r),
                }
                for r, v in zip(grid, records)
            ],
            "baseline_records": records[0],
            "candidate_records": records[winner],
            "adaptive_router": router,
            "object_risk_calibration": (
                {
                    "evaluated": False,
                    "reason": "Object evidence budget exceeded; no partial fit.",
                }
                if risk_overflow
                else calibrate(risk_rows)
            ),
            "guarded_router": guarded,
            "structural_object_risk": {
                "iou50": (
                    {
                        "evaluated": False,
                        "reason": "Object evidence budget exceeded.",
                    }
                    if risk_overflow
                    else structural_calibration(structural_rows)
                ),
                "iou75": (
                    {
                        "evaluated": False,
                        "reason": "Object evidence budget exceeded.",
                    }
                    if risk_overflow
                    else structural_calibration(structural_rows, "correct75")
                ),
            },
            "crossfit": {
                "folds": folds,
                "aggregate": public_aggregate(crossfit, {"kind": "mixed"})
                if crossfit
                else None,
            },
            "execution": {
                "mode": "disk_backed_per_sample",
                "largest_sample_pixels": largest,
                "workspace_sha256": work_sha,
                "object_risk_budget": risk_limit,
                "object_risk_overflow": risk_overflow,
                "selected_exports": "evaluation support only; reference unknown pixels excluded",
            },
            "note": "Upstream training overlap remains unverified. Validation ranking is not independent generalization. Binary vector support is not probability calibration. No automatic promotion or holdout run.",
        }
        for name, obj in (("selection.json", plan), ("report.json", report)):
            (stage / name).write_text(
                json.dumps(obj, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        stage.replace(output)
    print(
        json.dumps(
            {
                "candidate": plan["candidate"],
                "qualification": report["qualification"],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--baseline", nargs=2, required=True)
    p.add_argument("--bundles", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume only an exactly matching per-sample workspace.",
    )
    a = p.parse_args()
    run(a.dataset, a.baseline, a.bundles, a.output, a.device, resume=a.resume)
