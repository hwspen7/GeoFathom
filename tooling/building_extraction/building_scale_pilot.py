"""Reproducible scale and fusion pilot. Existing full validation remains immutable."""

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
import hashlib
import json
from pathlib import Path
import subprocess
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
from tooling.building_multiregion import reference_identity, find_weights, conda_command
from tooling.building_external_study import read_bundle
from tooling.building_urban_audit import inspect
from geospatial_vision.building_scale_adaptive import scale_shape, infer_at_scale, fuse_scales, guided_partition
from geospatial_vision.building_identity_metrics import identity_score, reference_integrity
from geospatial_vision.building_external import vector_consensus, polygon_fields, supported_instances, upstream_identity
from geospatial_vision.building_study import score_fields, aggregate, balanced_validation_score
from geospatial_vision.building_instances import separate_components

SCALES = {"native_graph": None, "gsd15": 0.15, "gsd30": 0.30}
FILES = (
    "tooling/building_extraction/building_scale_pilot.py",
    "geospatial_vision/inference/building_scale_adaptive.py",
    "geospatial_vision/evaluation/building_identity_metrics.py",
    "geospatial_vision/reconstruction/building_stream_instances.py",
    "geospatial_vision/inference/building_stream.py",
    "geospatial_vision/models/building_external.py",
    "tooling/building_extraction/building_external_predict.py",
    "geospatial_vision/reconstruction/building_pix2poly.py",
    "geospatial_vision/pipelines/building_study.py",
    "geospatial_vision/evaluation/building_object_risk.py",
    "geospatial_vision/evaluation/building_identity_risk.py",
    "geospatial_vision/integration/building_router.py",
    "tooling/building_extraction/building_urban_audit.py",
)


def code_hash():
    return canonical_sha({p: file_sha256(ROOT / p) for p in FILES})


def select_rows(items):
    """Predeclared max four per region: 3 positive, one no-reference if available."""
    chosen = []
    for region in sorted({r["region"] for r in items}):
        rows = [r for r in items if r["region"] == region]

        def rank(r):
            return hashlib.sha256(("731:" + r["sample_id"]).encode()).digest()

        positive = sorted(
            (r for r in rows if r["foreground_pixels"] > 0), key=rank
        )
        background = sorted(
            (r for r in rows if not r["foreground_pixels"]), key=rank
        )
        # Cover a moderate/sparse and dense case when present.
        pick = []
        for category in ("dense", "moderate", "sparse", "trace"):
            if len(pick) >= 2:
                break
            match = next(
                (r for r in positive if r["stratum"] == category), None
            )
            if match:
                pick.append(match)
        for r in positive:
            if len(pick) >= 3:
                break
            if r not in pick:
                pick.append(r)
        if background:
            pick.append(background[0])
        for r in positive + background:
            if len(pick) >= 4:
                break
            if r not in pick:
                pick.append(r)
        chosen.extend(pick)
    return chosen


def inputs(a):
    dataset = load_dataset(a.dataset)
    if dataset["definition"]["provenance"].get("development_only") is not True:
        raise ValueError("Scale pilot is development only.")
    models = {}
    readers = {}
    for name in ("unibuild", "pix2poly", "sampolybuild"):
        actual, m, reader = read_bundle(a.results / name, dataset, lazy=True)
        if actual != name:
            raise ValueError("Wrong reference prediction model.")
        models[name] = m["sha256"]
        readers[name] = reader
    return dataset, models, readers


def plan(a, dataset, models):
    items = [
        inspect(r) for r in dataset["samples"] if r["split"] == "validation"
    ]
    selected = select_rows(items)
    identity, settings = reference_identity(a.study, "pix2poly")
    plan = sealed(
        {
            "schema": "geofathom-building-scale-pilot-1",
            "dataset_fingerprint": dataset["fingerprint"],
            "original_bundles": models,
            "pix_model": identity,
            "pix_variant": settings.get("pix_variant") or "inria",
            "encoder_cache": bool(settings.get("encoder_cache")),
            "code_sha256": code_hash(),
            "scales": SCALES,
            "selection": "deterministic density strata by region; no prediction-based selection",
            "samples": selected,
            "qualification": "validation_only",
            "test_evaluated": False,
        }
    )
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / "plan.json"
    if path.exists():
        if read_sealed(path) != plan:
            raise ValueError("Pilot plan changed; choose a fresh --output.")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2, allow_nan=False)
    return plan


def load_grid(path, plan_sha, row, name, shape, valid):
    receipt = read_sealed(path / "receipt.json")
    if (
        receipt["plan_sha256"] != plan_sha
        or receipt["sample_id"] != row["id"]
        or receipt["scale"] != name
        or receipt["image_sha256"] != row["image_sha256"]
        or file_sha256(path / "instances.npy") != receipt["instances_sha256"]
    ):
        raise ValueError("Pilot prediction identity or bytes differ.")
    ids = np.load(path / "instances.npy", allow_pickle=False)
    if (
        ids.shape != shape
        or ids.dtype != np.int32
        or np.any(ids < 0)
        or np.any((ids > 0) & ~valid)
    ):
        raise ValueError("Pilot native instance grid is invalid.")
    return ids, receipt["diagnostics"]


def infer(a):
    import os
    import torch
    from tooling.building_external_predict import pix2poly_loader, safe_load

    p = read_sealed(a.output / "plan.json")
    if p["code_sha256"] != code_hash() or p["scales"] != SCALES:
        raise ValueError("Pilot code or scales changed.")
    dataset = load_dataset(a.dataset)
    if p["dataset_fingerprint"] != dataset["fingerprint"]:
        raise ValueError("Pilot dataset changed.")
    rows = {
        r["id"]: r for r in dataset["samples"] if r["split"] == "validation"
    }
    root = (a.data / "upstream/Pix2Poly").resolve()
    checkpoint = find_weights(a.data, p["pix_model"]["checkpoint_sha256"])
    if (
        upstream_identity("pix2poly", root, checkpoint, authorized=a.authorized)
        != p["pix_model"]
    ):
        raise ValueError("Pilot model identity changed.")
    if not torch.cuda.is_available():
        raise ValueError("Pilot requires CUDA.")
    safe_load(torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    old = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    sys.dont_write_bytecode = True
    try:
        predict = None
        for i, item in enumerate(p["samples"]):
            row = rows[item["sample_id"]]
            with rasterio.open(row["paths"]["image"]) as src:
                rgb = src.read([1, 2, 3], masked=True)
            valid = ~np.ma.getmaskarray(rgb).any(0)
            image = np.moveaxis(rgb.filled(0), 0, -1)
            gsd = (item["gsd_x_m"], item["gsd_y_m"])
            for j, (name, target) in enumerate(SCALES.items()):
                path = a.output / "predictions" / f"{i:03d}-{name}"
                if path.exists():
                    load_grid(path, p["sha256"], row, name, valid.shape, valid)
                    continue
                print(
                    f"Scale {i+1}/{len(p['samples'])} {name}: {row['id']}",
                    flush=True,
                )
                if predict is None:
                    torch.manual_seed(731)
                    np.random.seed(731)
                    predict = pix2poly_loader(
                        checkpoint, "cuda", p["pix_variant"], p["encoder_cache"]
                    )
                torch.manual_seed(731 + i * 10 + j)
                np.random.seed(731 + i * 10 + j)
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(
                    prefix=".scale-", dir=path.parent
                ) as temp:
                    stage = Path(temp) / "result"
                    stage.mkdir()
                    start = time.monotonic()
                    ids, diag = infer_at_scale(
                        image, valid, gsd, target, predict, temp
                    )
                    diag["seconds"] = time.monotonic() - start
                    np.save(stage / "instances.npy", ids, allow_pickle=False)
                    r = sealed(
                        {
                            "plan_sha256": p["sha256"],
                            "sample_id": row["id"],
                            "scale": name,
                            "image_sha256": row["image_sha256"],
                            "instances_sha256": file_sha256(
                                stage / "instances.npy"
                            ),
                            "diagnostics": diag,
                        }
                    )
                    (stage / "receipt.json").write_text(
                        json.dumps(r, allow_nan=False), encoding="utf-8"
                    )
                    stage.replace(path)
    finally:
        os.chdir(old)
        sys.path.remove(str(root))


def summarize(records):
    a = aggregate(records)
    positive = [r for r in records if r["metrics"]["classes"][1]["support"]]
    b = balanced_validation_score(positive) if positive else None
    background = [
        r for r in records if not r["metrics"]["classes"][1]["support"]
    ]
    bg = aggregate(background) if background else None
    result = {
        "legacy_pixel_f1": a["classes"][1]["f1"],
        "legacy_object50": a["objects_50"]["f1"],
        "legacy_object75": a["objects_75"]["f1"],
        "legacy_instance_boundary": a["instance_boundary_f1"],
        "positive_region_balanced": b,
        "background_samples": len(background),
        "background_false_positive_rate": bg["classes"][0]["support"]
        and bg["confusion_matrix"][0][1] / bg["classes"][0]["support"]
        if bg
        else None,
        "identity": {},
    }
    for key in ("all50", "all75", "complete50", "complete75"):
        entries = [r["identity"][key] for r in records]
        tp, fp, fn = (sum(e[k] for e in entries) for k in ("tp", "fp", "fn"))
        size = {}
        for s in ("small", "medium", "large"):
            n = sum(e["size_breakdown"][s]["reference_count"] for e in entries)
            m = sum(
                e["size_breakdown"][s]["matched_reference"] for e in entries
            )
            size[s] = {
                "reference_count": n,
                "matched_reference": m,
                "recall": m / n if n else None,
            }
        result["identity"][key] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "size_breakdown": size,
        }
    return result


def evaluate(a, dataset, models, readers, p):
    if p["original_bundles"] != models or p["code_sha256"] != code_hash():
        raise ValueError("Pilot evaluation inputs changed.")
    lookup = {
        r["id"]: r for r in dataset["samples"] if r["split"] == "validation"
    }
    records = {}
    audit = []
    risk = {}
    route = []
    from geospatial_vision.building_object_risk import structural_calibration
    from geospatial_vision.building_identity_risk import identity_examples, FEATURES
    from geospatial_vision.building_router import structure_features

    for i, item in enumerate(p["samples"]):
        row = lookup[item["sample_id"]]
        key = row["id"]
        uni = readers["unibuild"][key][0]
        pix = readers["pix2poly"][key][1]
        sam = readers["sampolybuild"][key][1]
        v = uni["valid"]
        prob = uni["probability"]
        fast = separate_components(
            v & (prob >= 0.5), np.maximum(prob, 0), seed_distance=6, graph=True
        ).astype(np.int32)
        native, scale15, scale30 = (
            load_grid(
                a.output / "predictions" / f"{i:03d}-{name}",
                p["sha256"],
                row,
                name,
                v.shape,
                v,
            )[0]
            for name in SCALES
        )
        multi, _ = fuse_scales(scale15, scale30, uni)
        multi, _ = fuse_scales(multi, native, uni)
        multi, _ = fuse_scales(multi, pix, uni)
        current, _ = vector_consensus(sam, pix, uni, agreement=0.5, support=0.5)
        sam_multi, _ = vector_consensus(
            sam, multi, uni, agreement=0.5, support=0.5
        )
        pix_multi, _ = vector_consensus(
            multi, sam, uni, agreement=0.5, support=0.5
        )
        # Compare both directed fusion policies. Neither uses reference labels.
        separated, _ = guided_partition(sam_multi, multi, uni)
        guided, _ = guided_partition(fast, sam_multi, uni)
        supplemented, _ = fuse_scales(separated, fast, uni, support=0.75)
        candidates = {
            "fast": fast,
            "pix_original": pix,
            "sam_original": sam,
            "current_consensus": current,
            "native_graph": native,
            "gsd15": scale15,
            "gsd30": scale30,
            "multi_scale": multi,
            "sam_multiscale_consensus": sam_multi,
            "pix_multiscale_consensus": pix_multi,
            "guided_consensus": separated,
            "guided_fast": guided,
            "guided_supplemented": supplemented,
        }
        with rasterio.open(row["paths"]["labels"]) as src:
            eligible = v & (src.read_masks(1) > 0)
            truth_sem = src.read(1) == 1
        with rasterio.open(row["paths"]["instances"]) as src:
            truth = src.read(1)
        audit.append(
            {
                "sample_id": key,
                "region": row["region"],
                **reference_integrity(truth, eligible),
            }
        )
        row_scores = {}
        for name, ids in candidates.items():
            fields = (
                uni
                if name in ("fast", "guided_fast")
                else polygon_fields(ids, v)
            )
            m, _ = score_fields(fields, row, 0.5, instance_override=ids)
            scores = {
                k: identity_score(
                    ids,
                    truth,
                    eligible,
                    t,
                    minimum_pixels=9,
                    complete_only=complete,
                )
                for k, t, complete in (
                    ("all50", 0.5, False),
                    ("all75", 0.75, False),
                    ("complete50", 0.5, True),
                    ("complete75", 0.75, True),
                )
            }
            records.setdefault(name, []).append(
                {
                    "sample_id": key,
                    "region": row["region"],
                    "group": row["group"],
                    "metrics": m,
                    "identity": scores,
                }
            )
            # For empty-reference chips use actual background error instead
            # of assigning perfect no-building predictions a zero F1.
            pixel = m["classes"][1]["f1"]
            obj = scores["all50"]["f1"] or 0.0
            if m["classes"][1]["support"]:
                row_scores[name] = (
                    2 * pixel * obj / (pixel + obj) if pixel + obj else 0.0
                )
            else:
                row_scores[name] = 1 - m["confusion_matrix"][0][1] / max(
                    1, m["classes"][0]["support"]
                )
        examples = identity_examples(
            fast,
            truth,
            prob,
            v,
            eligible,
            (item["gsd_x_m"], item["gsd_y_m"]),
            (pix, sam, native, scale15, scale30),
        )
        for name, n in (
            ("original", 8),
            ("multiscale_physical", len(FEATURES)),
        ):
            risk.setdefault(name, []).extend(
                {
                    **e,
                    "features": e["features"][:n],
                    "group": row["region"],
                    "split": "validation",
                }
                for e in examples
            )
        with rasterio.open(row["paths"]["image"]) as src:
            rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
        gsd = item["gsd_x_m"]
        route.append(
            {
                "region": row["region"],
                "sample_id": key,
                "has_reference": bool(truth_sem[eligible].any()),
                "features": structure_features(rgb, v)
                + [float(gsd or 0), float(gsd is None)],
                "scores": row_scores,
            }
        )
        print(f"Evaluate {i+1}/{len(p['samples'])}: {key}", flush=True)
    results = {
        name: {
            "all": summarize(rows),
            "regions": {
                r: summarize([v for v in rows if v["region"] == r])
                for r in sorted({v["region"] for v in rows})
            },
        }
        for name, rows in records.items()
    }
    calibration = {
        name: {
            "iou50": structural_calibration(
                rows, feature_names=FEATURES[: len(rows[0]["features"])]
            ),
            "iou75": structural_calibration(
                rows,
                "correct75",
                feature_names=FEATURES[: len(rows[0]["features"])],
            ),
        }
        if rows
        else {"evaluated": False, "reason": "No eligible object evidence."}
        for name, rows in risk.items()
    }
    report = sealed(
        {
            "plan_sha256": p["sha256"],
            "qualification": "validation_only",
            "test_evaluated": False,
            "model_promoted": False,
            "reference_integrity": audit,
            "candidates": results,
            "risk_region_held_out": calibration,
            "routing": routing_diagnostic(route),
            "records": records,
            "limits": [
                "Pilot selection uses reference density; not independent holdout.",
                "Resampling cannot recover image context outside native chip.",
                "Legacy scoring and identity scoring are separate; no metric substitution.",
                "Risk calibration uses ID-level targets and region-held-out fits; no deletion policy.",
                "No automatic model promotion; confirm gains on complete validation and independent holdout.",
            ],
        }
    )
    path = a.output / "report.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(
        json.dumps(
            {
                "report": str(path),
                "samples": len(p["samples"]),
                "candidates": {
                    n: {
                        "pixel_f1": r["all"]["legacy_pixel_f1"],
                        "object50": r["all"]["identity"]["all50"]["f1"],
                        "object75": r["all"]["identity"]["all75"]["f1"],
                    }
                    for n, r in results.items()
                },
                "qualification": "validation_only",
            },
            indent=2,
        )
    )


def routing_diagnostic(rows):
    """Leave-one-region-out choice using only observed image/scale features.

    Compare against the best fixed policy selected on the same training fold.
    No learned router is qualified by this small pilot.
    """
    from sklearn.linear_model import Ridge

    names = (
        "fast",
        "sam_original",
        "current_consensus",
        "sam_multiscale_consensus",
        "guided_supplemented",
    )
    regions = np.asarray([r["region"] for r in rows])
    x = np.asarray([r["features"] for r in rows])
    y = np.asarray([[r["scores"][n] for n in names] for r in rows])
    positive = np.asarray([r["has_reference"] for r in rows])
    selected = []
    fixed = []
    folds = []
    for region in sorted(set(regions)):
        train = regions != region
        test = ~train
        if not train.any() or not positive[train].any():
            continue
        # Fit on all training outcomes but do not use reference presence as
        # an input. Weight regions equally.
        _, inv, count = np.unique(
            regions[train], return_inverse=True, return_counts=True
        )
        weight = 1 / count[inv]
        mu = np.average(x[train], axis=0, weights=weight)
        scale = np.maximum(
            np.sqrt(np.average((x[train] - mu) ** 2, axis=0, weights=weight)),
            0.01,
        )
        model = Ridge(alpha=1.0).fit(
            (x[train] - mu) / scale, y[train], sample_weight=weight
        )
        best = int(np.argmax(np.average(y[train], axis=0, weights=weight)))
        pred = model.predict((x[test] - mu) / scale)
        inside = np.all(
            (x[test] >= x[train].min(0)) & (x[test] <= x[train].max(0)), axis=1
        )
        choice = np.where(inside, np.argmax(pred, axis=1), best)
        chosen = y[test][np.arange(test.sum()), choice]
        fallback = y[test, best]
        selected.append(float(chosen.mean()))
        fixed.append(float(fallback.mean()))
        folds.append(
            {
                "region": str(region),
                "selected": float(chosen.mean()),
                "fixed": float(fallback.mean()),
                "positive_samples": int(positive[test].sum()),
                "fallback": names[best],
                "choices": dict(Counter(names[i] for i in choice)),
            }
        )
    return {
        "qualified": False,
        "evaluated": bool(folds),
        "folds": folds,
        "region_macro_selected": float(np.mean(selected)) if selected else None,
        "region_macro_fixed": float(np.mean(fixed)) if fixed else None,
        "scope": "Offline diagnostic only; no latency or independent deployment gate.",
    }


def run(a):
    if a.action == "infer":
        infer(a)
        return
    dataset, models, readers = inputs(a)
    p = plan(a, dataset, models)
    if a.action == "plan":
        print(
            json.dumps(
                {
                    "samples": len(p["samples"]),
                    "regions": dict(Counter(r["region"] for r in p["samples"])),
                    "plan": str(a.output / "plan.json"),
                },
                indent=2,
            )
        )
        return
    if (a.output / "report.json").exists():
        raise ValueError("Pilot report already exists; preserve it.")
    if a.action == "all":
        if not a.authorized:
            raise ValueError(
                "Review model and weight permissions before --authorized."
            )
        cmd = [
            str(Path(__file__).resolve()),
            "infer",
            "--dataset",
            str(a.dataset),
            "--data",
            str(a.data),
            "--output",
            str(a.output),
            "--authorized",
        ]
        subprocess.run(
            conda_command("geofathom-pix2poly", cmd), cwd=ROOT, check=True
        )
    evaluate(a, dataset, models, readers, p)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "all", "infer", "evaluate"))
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
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/building-multiregion-results/scale-pilot",
    )
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    for key in ("dataset", "results", "study", "data", "output"):
        setattr(a, key, getattr(a, key).resolve())
    run(a)
