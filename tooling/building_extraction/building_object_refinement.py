"""Object-level refinement with paired native-context experiments.

Run 'reuse' without GPU to compare the same 32 sealed scale-pilot samples.
Run 'all' with authorization to add real source context and latency evidence.
Run 'validate' to compare native-only policies on all 419 existing predictions.
No test split is evaluated, and no model is promoted.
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
from collections import Counter
import hashlib
import json
import os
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
# Keep worker imports scoped: the three upstream Conda environments
# have different dependencies and do not need the evaluation stack.
MODELS = {
    "unibuild": ("unibuild-full", "UniBuild", "geofathom-dino"),
    "pix2poly": ("pix2poly-cached-full", "Pix2Poly", "geofathom-pix2poly"),
    "sampolybuild": (
        "sampolybuild-full",
        "SAMPolyBuild",
        "geofathom-sampolybuild",
    ),
}


def find_weights(data, digest):
    for p in sorted(Path(data).rglob("*")):
        if (
            p.is_file()
            and not p.is_symlink()
            and p.suffix.lower()
            in (".pt", ".pth", ".ckpt", ".bin", ".safetensors")
        ):
            if file_sha256(p) == digest:
                return p.resolve()
    raise ValueError("No checkpoint matches frozen model hash.")


CONTEXT_SCALES = {"context15": 0.15, "context30": 0.30}
FILES = (
    "tooling/building_extraction/building_object_refinement.py",
    "geospatial_vision/integration/building_context.py",
    "geospatial_vision/reconstruction/building_object_fusion.py",
    "geospatial_vision/evaluation/building_complete_metrics.py",
    "geospatial_vision/pipelines/building_adaptive_policy.py",
    "geospatial_vision/evaluation/building_identity_risk.py",
    "tooling/building_extraction/building_scale_pilot.py",
    "geospatial_vision/inference/building_scale_adaptive.py",
    "geospatial_vision/models/building_external.py",
    "geospatial_vision/reconstruction/building_instances.py",
    "geospatial_vision/pipelines/building_study.py",
    "geospatial_vision/integration/building_router.py",
    "geospatial_vision/evaluation/building_identity_metrics.py",
    "tooling/building_extraction/building_external_predict.py",
    "tooling/building_extraction/building_sam_worker.py",
    "geospatial_vision/reconstruction/building_stream_instances.py",
    "geospatial_vision/reconstruction/building_pix2poly.py",
    "tooling/building_extraction/building_open_cities_prepare.py",
)


def code_hash():
    return canonical_sha({p: file_sha256(ROOT / p) for p in FILES})


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def prepare(a):
    from tooling.building_scale_pilot import inputs, SCALES, code_hash as previous_code
    from tooling.building_urban_audit import inspect

    ds, models, readers = inputs(a)
    old = read_sealed(a.pilot / "plan.json")
    report = read_sealed(a.pilot / "report.json")
    if (
        old["dataset_fingerprint"] != ds["fingerprint"]
        or old["original_bundles"] != models
        or old["code_sha256"] != previous_code()
        or old["scales"] != SCALES
        or report["plan_sha256"] != old["sha256"]
        or report["test_evaluated"] is not False
    ):
        raise ValueError("Original scale pilot identity differs.")
    items = old["samples"]
    if a.action == "validate":
        items = [
            inspect(r) for r in ds["samples"] if r["split"] == "validation"
        ]
    source_plan = None
    if a.action == "all":
        from tooling.building_open_cities_prepare import verify, SCHEMA

        source_plan = verify(
            json.loads(a.source_plan.read_text(encoding="utf-8")), SCHEMA
        )
        audit = read_sealed(a.dataset.parent / "candidate-audit.json")
        if (
            audit["plan_sha256"] != source_plan["sha256"]
            or audit["sha256"]
            != ds["definition"]["provenance"]["candidate_audit_sha256"]
        ):
            raise ValueError(
                "Context source plan differs from the audited dataset."
            )
    manifests = {n: readers[n].manifest for n in MODELS}
    identity = sealed(
        {
            "schema": "geofathom-object-refinement-1",
            "dataset_fingerprint": ds["fingerprint"],
            "original_pilot": old["sha256"],
            "original_report": report["sha256"],
            "bundles": models,
            "models": {
                n: {"model": m["model"], "settings": m["settings"]}
                for n, m in manifests.items()
            },
            "code_sha256": code_hash(),
            "mode": a.action,
            "samples": items,
            "source_plan_sha256": source_plan["sha256"]
            if source_plan
            else None,
            "qualification": "validation_only",
            "test_evaluated": False,
        }
    )
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / "plan.json"
    if path.exists():
        if read_sealed(path) != identity:
            raise ValueError(
                "Refinement execution identity changed; use a fresh output."
            )
    else:
        write_json(path, identity)
    return ds, readers, old, identity


def verify_worker(a):
    plan = read_sealed(a.output / "plan.json")
    ds = load_dataset(a.dataset)
    if (
        plan["code_sha256"] != code_hash()
        or plan["dataset_fingerprint"] != ds["fingerprint"]
        or plan["mode"] != "all"
        or not a.authorized
    ):
        raise ValueError(
            "Worker inputs or authorization differ from frozen plan."
        )
    return plan, {
        r["id"]: r for r in ds["samples"] if r["split"] == "validation"
    }


def setup_model(a, plan, name):
    import torch
    from tooling.building_external_predict import safe_load
    from geospatial_vision.building_external import upstream_identity

    model = plan["models"][name]["model"]
    root = (a.data / "upstream" / MODELS[name][1]).resolve()
    ckpt = find_weights(a.data, model["checkpoint_sha256"])
    if upstream_identity(name, root, ckpt, authorized=a.authorized) != model:
        raise ValueError("Worker model or checkpoint changed.")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for new inference.")
    safe_load(torch)
    torch.manual_seed(731)
    np.random.seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.dont_write_bytecode = True
    return root, ckpt, model, plan["models"][name]["settings"]


def context_receipt(path, plan, row, valid):
    r = read_sealed(path / "receipt.json")
    if (
        r["plan_sha256"] != plan["sha256"]
        or r["sample_id"] != row["id"]
        or r["image_sha256"] != row["image_sha256"]
    ):
        raise ValueError("Context receipt identity differs.")
    if r["status"] == "unavailable":
        if "source_window" in row and "source_image_url" in row:
            raise ValueError("Context unexpectedly marked unavailable.")
        return None, r
    if r["status"] != "complete" or set(r["files"]) != {
        "context.npz",
        *{n + ".npy" for n in CONTEXT_SCALES},
    }:
        raise ValueError("Invalid context result inventory.")
    for name, digest in r["files"].items():
        if file_sha256(path / name) != digest:
            raise ValueError("Context artifact bytes changed.")
    values = {}
    for name in CONTEXT_SCALES:
        ids = np.load(path / (name + ".npy"), allow_pickle=False)
        if (
            ids.shape != valid.shape
            or ids.dtype != np.int32
            or np.any(ids < 0)
            or np.any((ids > 0) & ~valid)
        ):
            raise ValueError("Context native-core partition invalid.")
        values[name] = ids
    return values, r


def context_worker(a):
    import torch
    from tooling.building_external_predict import pix2poly_loader
    from geospatial_vision.building_context import read_context, crop_instances
    from geospatial_vision.building_scale_adaptive import infer_at_scale
    from tooling.building_open_cities_prepare import verify, SCHEMA, valid_asset, grid

    plan, rows = verify_worker(a)
    source = verify(
        json.loads(a.source_plan.read_text(encoding="utf-8")), SCHEMA
    )
    if source["sha256"] != plan["source_plan_sha256"]:
        raise ValueError("Context source plan changed.")
    scenes = {(s["region"], s["scene_id"]): s for s in source["scenes"]}
    root, ckpt, model, settings = setup_model(a, plan, "pix2poly")
    dest = a.output / "context"
    dest.mkdir(exist_ok=True)
    old = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    predict = None
    try:
        for i, item in enumerate(plan["samples"]):
            row = rows[item["sample_id"]]
            path = dest / f"{i:03d}"
            with rasterio.open(row["paths"]["image"]) as local:
                valid = (local.read_masks() > 0).all(0)
            if path.exists():
                context_receipt(path, plan, row, valid)
                continue
            base = {
                "plan_sha256": plan["sha256"],
                "sample_id": row["id"],
                "image_sha256": row["image_sha256"],
            }
            with TemporaryDirectory(prefix=".context-", dir=dest) as temp:
                stage = Path(temp) / "result"
                stage.mkdir()
                if "source_window" not in row or "source_image_url" not in row:
                    r = {
                        **base,
                        "status": "unavailable",
                        "reason": "No audited original-scene locator.",
                    }
                else:
                    s = scenes[(row["region"], row["scene_id"])]
                    if (
                        row["source_window"] not in s["windows"]
                        or row["source_image_url"] != s["image"]
                        or row["image_metadata_sha256"]
                        != s["image_metadata_sha256"]
                    ):
                        raise ValueError(
                            "Context locator differs from audited source window."
                        )
                    url = valid_asset(
                        source["catalog"], s["image"], (".tif", ".tiff")
                    )
                    gsd = (item["gsd_x_m"], item["gsd_y_m"])
                    print(
                        f"Context {i+1}/{len(plan['samples'])}: {row['id']}",
                        flush=True,
                    )
                    start = time.monotonic()
                    with rasterio.Env(
                        GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="2"
                    ):
                        with (
                            rasterio.open(url) as scene,
                            rasterio.open(row["paths"]["image"]) as local,
                        ):
                            if grid(scene) != s["grid"]:
                                raise ValueError("Remote scene grid changed.")
                            image, v, window, offset = read_context(
                                scene, local, row["source_window"], gsd
                            )
                    io_seconds = time.monotonic() - start
                    np.savez_compressed(
                        stage / "context.npz", rgb=image, valid=v
                    )
                    if predict is None:
                        predict = pix2poly_loader(
                            ckpt,
                            "cuda",
                            settings.get("pix_variant") or "inria",
                            bool(settings.get("encoder_cache")),
                        )
                    diagnostics = {}
                    for j, (name, target) in enumerate(CONTEXT_SCALES.items()):
                        torch.manual_seed(731 + i * 10 + j)
                        np.random.seed(731 + i * 10 + j)
                        torch.cuda.synchronize()
                        start = time.monotonic()
                        ids, d = infer_at_scale(
                            image, v, gsd, target, predict, temp
                        )
                        torch.cuda.synchronize()
                        d["seconds"] = time.monotonic() - start
                        np.save(
                            stage / (name + ".npy"),
                            crop_instances(ids, offset, valid),
                            allow_pickle=False,
                        )
                        diagnostics[name] = d
                    r = {
                        **base,
                        "status": "complete",
                        "source_image_url": url,
                        "source_window": window,
                        "core_offset": offset,
                        "source_scene_grid": s["grid"],
                        "read_seconds": io_seconds,
                        "diagnostics": diagnostics,
                        "files": {
                            p.name: file_sha256(p) for p in stage.iterdir()
                        },
                    }
                write_json(stage / "receipt.json", sealed(r))
                stage.replace(path)
    finally:
        os.chdir(old)
        sys.path.remove(str(root))


def benchmark_worker(a):
    import torch
    from tooling.building_external_predict import unibuild_loader, pix2poly_loader, source_rgb, isolated_sam_predict

    plan, rows = verify_worker(a)
    name = a.model
    root, ckpt, model, settings = setup_model(a, plan, name)
    dest = a.output / "benchmarks"
    dest.mkdir(exist_ok=True)
    path = dest / (name + ".json")
    # Deterministic four chips distributed across the existing pilot.
    selection = [
        plan["samples"][i]["sample_id"]
        for i in np.linspace(0, len(plan["samples"]) - 1, 4, dtype=int)
    ]
    if path.exists():
        r = read_sealed(path)
        if (
            r["plan_sha256"] != plan["sha256"]
            or r["model"] != model
            or r["sample_ids"] != selection
        ):
            raise ValueError("Latency receipt identity differs.")
        return
    old = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    measurements = []
    try:
        predict = None
        start = time.monotonic()
        if name == "unibuild":
            predict = unibuild_loader(ckpt, "cuda")
        elif name == "pix2poly":
            predict = pix2poly_loader(
                ckpt,
                "cuda",
                settings.get("pix_variant") or "inria",
                bool(settings.get("encoder_cache")),
            )
        torch.cuda.synchronize()
        load_seconds = time.monotonic() - start
        for i, key in enumerate(selection):
            row = rows[key]
            torch.manual_seed(731 + i)
            np.random.seed(731 + i)
            torch.cuda.synchronize()
            start = time.monotonic()
            if name == "sampolybuild":
                with TemporaryDirectory(prefix=".bench-", dir=dest) as temp:
                    isolated_sam_predict(
                        ckpt,
                        root,
                        [{**row, "index": i}],
                        Path(temp),
                        0.3,
                        731 + i,
                        model,
                    )
            else:
                predict(source_rgb(row["paths"]["image"]))
            torch.cuda.synchronize()
            measurements.append(time.monotonic() - start)
            print(f"Latency {name} {i+1}/4", flush=True)
    finally:
        os.chdir(old)
        sys.path.remove(str(root))
    write_json(
        path,
        sealed(
            {
                "plan_sha256": plan["sha256"],
                "model": model,
                "sample_ids": selection,
                "seconds": measurements,
                "model_load_seconds": load_seconds,
                "scope": "Four actual local model calls; SAM includes fresh worker startup, other models loaded once; not a latency guarantee.",
            }
        ),
    )


def counts(pred, truth, eligible, gsd):
    from geospatial_vision.building_complete_metrics import object_score
    from geospatial_vision.building_study import boundary_scores

    a = (pred > 0) & eligible
    b = (truth > 0) & eligible
    tp = int((a & b).sum())
    fp = int((a & ~b).sum())
    fn = int((b & ~a).sum())
    values = {
        "pixel": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "background": int((eligible & ~b).sum()),
        },
        "boundary": boundary_scores(pred, truth, eligible, instances=True),
    }
    for key, t, complete in (
        ("all50", 0.5, False),
        ("all75", 0.75, False),
        ("complete50", 0.5, True),
        ("complete75", 0.75, True),
    ):
        values[key] = object_score(
            pred, truth, eligible, gsd, threshold=t, complete_only=complete
        )
    # The original nine-pixel prediction filter is retained in main scores.
    # This secondary diagnostic measures how many tiny predictions survive.
    values["unfiltered50"] = object_score(
        pred, truth, eligible, gsd, minimum_pixels=1
    )
    return values


def summarize(rows):
    result = {"samples": len(rows), "regions": len({r["region"] for r in rows})}
    for key in (
        "pixel",
        "all50",
        "all75",
        "complete50",
        "complete75",
        "unfiltered50",
    ):
        tp, fp, fn = (
            sum(r["metrics"][key][k] for r in rows) for k in ("tp", "fp", "fn")
        )
        score = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        }
        if key != "pixel":
            area = {}
            names = sorted(
                {n for r in rows for n in r["metrics"][key]["physical_area"]}
            )
            for name in names:
                n, m = (
                    sum(
                        r["metrics"][key]["physical_area"]
                        .get(name, {})
                        .get(k, 0)
                        for r in rows
                    )
                    for k in ("reference_count", "matched_reference")
                )
                area[name] = {
                    "reference_count": n,
                    "matched_reference": m,
                    "recall": m / n if n else None,
                }
            score["physical_area"] = area
            score["ignored_predictions"] = sum(
                r["metrics"][key]["ignored_prediction_ids"] for r in rows
            )
        result[key] = score
    bg = [
        r
        for r in rows
        if not (r["metrics"]["pixel"]["tp"] + r["metrics"]["pixel"]["fn"])
    ]
    result["background_false_positive_rate"] = (
        sum(r["metrics"]["pixel"]["fp"] for r in bg)
        / max(1, sum(r["metrics"]["pixel"]["background"] for r in bg))
        if bg
        else None
    )
    p = sum(r["metrics"]["boundary"]["predicted_boundary_pixels"] for r in rows)
    t = sum(r["metrics"]["boundary"]["reference_boundary_pixels"] for r in rows)
    pp = (
        sum(r["metrics"]["boundary"]["matched_predicted_pixels"] for r in rows)
        / p
        if p
        else 0
    )
    rr = (
        sum(r["metrics"]["boundary"]["matched_reference_pixels"] for r in rows)
        / t
        if t
        else 0
    )
    result["instance_boundary_f1"] = 2 * pp * rr / (pp + rr) if pp + rr else 0.0
    result["postprocess_seconds_mean"] = float(
        np.mean([r["postprocess_seconds"] for r in rows])
    )
    return result


def quality(m):
    pixel = m["pixel"]
    p = (
        2 * pixel["tp"] / (2 * pixel["tp"] + pixel["fp"] + pixel["fn"])
        if 2 * pixel["tp"] + pixel["fp"] + pixel["fn"]
        else 0.0
    )
    if pixel["tp"] + pixel["fn"] == 0:
        return 1 - pixel["fp"] / max(1, pixel["background"])
    o = m["all50"]["f1"] or 0.0
    q = m["all75"]["f1"] or 0.0
    return 0.35 * p + 0.35 * o + 0.30 * q


def evaluate(a, ds, readers, old, plan):
    from tooling.building_scale_pilot import load_grid, SCALES
    from geospatial_vision.building_external import vector_consensus
    from geospatial_vision.building_scale_adaptive import fuse_scales
    from geospatial_vision.building_instances import separate_components
    from geospatial_vision.building_object_fusion import object_fusion, conservative_completion
    from geospatial_vision.building_identity_risk import identity_examples, FEATURES
    from geospatial_vision.building_adaptive_policy import risk_feature_selection, budgeted_router
    from geospatial_vision.building_router import structure_features

    rows = {r["id"]: r for r in ds["samples"] if r["split"] == "validation"}
    pilot_index = {r["sample_id"]: i for i, r in enumerate(old["samples"])}
    results = {}
    risk = {}
    route = []
    context_info = []
    scale_seconds = []
    context_seconds = []
    work = a.output / "samples"
    work.mkdir(exist_ok=True)
    for i, item in enumerate(plan["samples"]):
        row = rows[item["sample_id"]]
        key = row["id"]
        gsd = (item["gsd_x_m"], item["gsd_y_m"])
        path = work / f"{i:04d}.json"
        if path.exists():
            saved = read_sealed(path)
            if (
                saved["plan_sha256"] != plan["sha256"]
                or saved["sample_id"] != key
            ):
                raise ValueError("Refinement sample receipt identity differs.")
        else:
            uni = readers["unibuild"][key][0]
            pix = readers["pix2poly"][key][1]
            sam = readers["sampolybuild"][key][1]
            v = uni["valid"]
            p = uni["probability"]
            with rasterio.open(row["paths"]["labels"]) as src:
                eligible = v & (src.read_masks(1) > 0)
            with rasterio.open(row["paths"]["instances"]) as src:
                truth = src.read(1)
            start = time.monotonic()
            fast = separate_components(
                v & (p >= 0.5), np.maximum(p, 0), seed_distance=6, graph=True
            ).astype(np.int32)
            fast_seconds = time.monotonic() - start
            multi = pix
            scales = None
            scale_time = None
            if plan["mode"] != "validate":
                index = pilot_index[key]
                loaded = [
                    load_grid(
                        a.pilot / "predictions" / f"{index:03d}-{name}",
                        old["sha256"],
                        row,
                        name,
                        v.shape,
                        v,
                    )
                    for name in SCALES
                ]
                scales = [r[0] for r in loaded]
                scale_time = sum(r[1]["seconds"] for r in loaded)
                start = time.monotonic()
                multi, _ = fuse_scales(scales[1], scales[2], uni)
                multi, _ = fuse_scales(multi, scales[0], uni)
                multi, _ = fuse_scales(multi, pix, uni)
                scale_time += time.monotonic() - start
            ctx = None
            context = None
            ctx_time = None
            if plan["mode"] == "all":
                loaded, context = context_receipt(
                    a.output / "context" / f"{i:03d}", plan, row, v
                )
                if loaded is not None:
                    ctx, _ = fuse_scales(
                        loaded["context15"], loaded["context30"], uni
                    )
                    ctx_time = (
                        sum(
                            d["seconds"]
                            for d in context["diagnostics"].values()
                        )
                        + context["read_seconds"]
                    )
            candidates = {}

            def add(name, fn, base=0.0):
                start = time.monotonic()
                ids = fn()
                candidates[name] = (ids, base + time.monotonic() - start)
                return ids

            add("fast", lambda: fast, fast_seconds)
            add("sam", lambda: sam)
            add("current", lambda: vector_consensus(sam, pix, uni)[0])
            add(
                "pix_consensus_native",
                lambda: vector_consensus(pix, sam, uni)[0],
            )
            native = add(
                "object_native",
                lambda: object_fusion(sam, pix, fast, uni, gsd)[0],
                fast_seconds,
            )
            add(
                "completed_native",
                lambda: conservative_completion(native, uni, gsd)[0],
                candidates["object_native"][1],
            )
            add(
                "object_small_native",
                lambda: object_fusion(
                    sam, pix, fast, uni, gsd, minimum_m2=0.05
                )[0],
                fast_seconds,
            )
            obj = None
            if scales is not None:
                add(
                    "pix_consensus",
                    lambda: vector_consensus(multi, sam, uni)[0],
                )
                obj = add(
                    "object_multiscale",
                    lambda: object_fusion(sam, multi, fast, uni, gsd)[0],
                    fast_seconds,
                )
                add(
                    "object_pix_bias",
                    lambda: object_fusion(
                        sam, multi, fast, uni, gsd, geometry_bias=0.12
                    )[0],
                    fast_seconds,
                )
                add(
                    "object_strict",
                    lambda: object_fusion(
                        sam,
                        multi,
                        fast,
                        uni,
                        gsd,
                        support=0.65,
                        semantic_add=0.9,
                    )[0],
                    fast_seconds,
                )
                add(
                    "completed_multiscale",
                    lambda: conservative_completion(obj, uni, gsd)[0],
                    candidates["object_multiscale"][1],
                )
            if ctx is not None:
                c = add(
                    "object_context",
                    lambda: object_fusion(
                        sam, multi, fast, uni, gsd, context=ctx
                    )[0],
                    fast_seconds,
                )
                add(
                    "completed_context",
                    lambda: conservative_completion(c, uni, gsd)[0],
                    candidates["object_context"][1],
                )
                add(
                    "context_pix_consensus",
                    lambda: vector_consensus(ctx, sam, uni)[0],
                )
            measurements = {
                name: {
                    "sample_id": key,
                    "region": row["region"],
                    "group": row["group"],
                    "metrics": counts(ids, truth, eligible, gsd),
                    "postprocess_seconds": elapsed,
                }
                for name, (ids, elapsed) in candidates.items()
            }
            examples = {}
            # No invented scale agreement: native-only evaluation uses
            # exactly the first eight features, with original Pix/SAM evidence.
            others = (
                (pix, sam, *scales)
                if scales is not None
                else (pix, sam, *([np.zeros_like(pix)] * 3))
            )
            for n in (
                "fast",
                "object_native",
                "object_multiscale",
                "object_context",
            ):
                if n not in candidates:
                    continue
                ex = identity_examples(
                    candidates[n][0], truth, p, v, eligible, gsd, others
                )
                examples[n] = [
                    {
                        **e,
                        "features": e["features"]
                        if scales is not None
                        else e["features"][:8],
                        "region": row["region"],
                    }
                    for e in ex
                ]
            with rasterio.open(row["paths"]["image"]) as src:
                rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            saved = sealed(
                {
                    "plan_sha256": plan["sha256"],
                    "sample_id": key,
                    "measurements": measurements,
                    "risk": examples,
                    "route": {
                        "region": row["region"],
                        "features": structure_features(rgb, v)
                        + [float(gsd[0] or 0), float(gsd[0] is None)],
                        "scores": {
                            n: quality(r["metrics"])
                            for n, r in measurements.items()
                        },
                    },
                    "context": context,
                    "scale_seconds": scale_time,
                    "context_seconds": ctx_time,
                }
            )
            with TemporaryDirectory(prefix=".sample-", dir=work) as temp:
                stage = Path(temp) / "receipt.json"
                write_json(stage, saved)
                stage.replace(path)
        for name, r in saved["measurements"].items():
            results.setdefault(name, []).append(r)
        for n, examples in saved["risk"].items():
            risk.setdefault(n, []).extend(examples)
        route.append(saved["route"])
        if saved["context"] is not None:
            context_info.append(saved["context"])
        if saved["scale_seconds"] is not None:
            scale_seconds.append(saved["scale_seconds"])
        if saved["context_seconds"] is not None:
            context_seconds.append(saved["context_seconds"])
        print(f"Refinement {i+1}/{len(plan['samples'])}: {key}", flush=True)
    summaries = {
        name: {
            "all": summarize(rr),
            "regions": {
                g: summarize([r for r in rr if r["region"] == g])
                for g in sorted({r["region"] for r in rr})
            },
        }
        for name, rr in results.items()
    }
    paired = {}
    ids = {r["sample_id"] for r in results.get("object_context", [])}
    if ids:
        paired = {
            name: summarize([r for r in rr if r["sample_id"] in ids])
            for name, rr in results.items()
        }
    names = (
        "fast",
        "sam",
        "current",
        "object_native",
        "completed_native",
        "object_multiscale",
        "completed_multiscale",
    )
    if plan["mode"] == "validate":
        names = names[:5]
    # Invocation-count proxy is not actual latency. Measured latency report
    # below uses real representative model calls and observed scale work.
    proxy = {
        n: (1.0 if n in ("fast", "sam") else 3.0 if n in names[:5] else 6.0)
        for n in names
    }
    routing = {
        "workload_proxy": budgeted_router(route, names, proxy, (1.0, 3.0, 6.0))
    }
    routing["workload_proxy"][
        "units"
    ] = "model-family/scale invocations, not seconds or FLOPs"
    benchmark = {}
    if plan["mode"] == "all":
        for n in MODELS:
            b = read_sealed(a.output / "benchmarks" / (n + ".json"))
            if (
                b["plan_sha256"] != plan["sha256"]
                or b["model"] != plan["models"][n]["model"]
            ):
                raise ValueError("Latency report identity differs.")
            benchmark[n] = b
        t = {n: float(np.max(b["seconds"])) for n, b in benchmark.items()}
        cost = {}
        for n in names:
            post = summaries[n]["all"]["postprocess_seconds_mean"]
            cost[n] = (
                t["unibuild"]
                if n == "fast"
                else t["sampolybuild"]
                if n == "sam"
                else sum(t.values())
            ) + post
            if n in names[5:]:
                cost[n] += max(scale_seconds)
        routing["estimated_seconds"] = budgeted_router(
            route, names, cost, sorted(set(cost.values()))
        )
        routing["estimated_seconds"][
            "units"
        ] = "sampled maximum model-call seconds plus mean postprocess; not certified latency"
        if ids:
            paired_routes = [
                r for r in route if "object_context" in r["scores"]
            ]
            cn = (*names, "object_context", "completed_context")
            cc = {
                **cost,
                **{
                    n: sum(t.values())
                    + max(scale_seconds)
                    + max(context_seconds)
                    + paired[n]["postprocess_seconds_mean"]
                    for n in cn[-2:]
                },
            }
            routing["context_estimated_seconds"] = budgeted_router(
                paired_routes, cn, cc, sorted(set(cc.values()))
            )
    report = sealed(
        {
            "plan_sha256": plan["sha256"],
            "qualification": "validation_only",
            "test_evaluated": False,
            "model_promoted": False,
            "mode": plan["mode"],
            "candidates": summaries,
            "paired_context": paired,
            "context": context_info,
            "risk": {
                n: {
                    k: risk_feature_selection(
                        ex,
                        FEATURES
                        if plan["mode"] != "validate"
                        else FEATURES[:8],
                        k,
                    )
                    for k in ("correct", "correct75")
                }
                for n, ex in risk.items()
            },
            "routing": routing,
            "latency_benchmarks": benchmark,
            "sample_receipts": {
                p.name: read_sealed(p)["sha256"]
                for p in sorted(work.glob("*.json"))
            },
            "limitations": [
                "Physical area is approximate visible native area; clipped objects have lower-bound area.",
                "Complete-object ignore protocol is separate from historical scores.",
                "Small pilot is not independent; city and source-group independence not established.",
                "Context reuses frozen evaluation cores; no claim of full-scene or independent context-label accuracy.",
                "Latency is sampled offline evidence; not a runtime SLA or deployment gate.",
            ],
        }
    )
    write_json(a.output / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(a.output / "report.json"),
                "samples": len(plan["samples"]),
                "context_samples": len(ids),
                "candidates": {
                    n: {
                        k: r["all"][k]["f1"]
                        for k in ("pixel", "all50", "all75", "complete75")
                    }
                    for n, r in summaries.items()
                },
                "qualification": "validation_only",
            },
            indent=2,
        )
    )


def run(a):
    if a.action == "context-worker":
        context_worker(a)
        return
    if a.action == "benchmark-worker":
        benchmark_worker(a)
        return
    if (a.output / "report.json").exists():
        raise ValueError(
            "Completed report exists; preserve it or choose a fresh output."
        )
    ds, readers, old, plan = prepare(a)
    if a.action == "all":
        from tooling.building_multiregion import conda_command

        if not a.authorized:
            raise ValueError(
                "Review model and checkpoint permission before --authorized."
            )
        common = [
            "--dataset",
            str(a.dataset),
            "--data",
            str(a.data),
            "--output",
            str(a.output),
            "--source-plan",
            str(a.source_plan),
            "--authorized",
        ]
        subprocess.run(
            conda_command(
                MODELS["pix2poly"][2],
                [str(Path(__file__).resolve()), "context-worker", *common],
            ),
            cwd=ROOT,
            check=True,
        )
        for n in MODELS:
            subprocess.run(
                conda_command(
                    MODELS[n][2],
                    [
                        str(Path(__file__).resolve()),
                        "benchmark-worker",
                        "--model",
                        n,
                        *common,
                    ],
                ),
                cwd=ROOT,
                check=True,
            )
    evaluate(a, ds, readers, old, plan)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "reuse",
            "all",
            "validate",
            "context-worker",
            "benchmark-worker",
        ),
    )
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
        "--pilot",
        type=Path,
        default=ROOT / "data/building-multiregion-results/scale-pilot",
    )
    p.add_argument(
        "--source-plan",
        type=Path,
        default=ROOT / "data/open-cities/plan-full.json",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path)
    p.add_argument("--model", choices=tuple(MODELS), default="pix2poly")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    if a.output is None:
        a.output = a.results / ("object-refinement-" + a.action)
    for key in ("dataset", "results", "pilot", "source_plan", "data", "output"):
        setattr(a, key, getattr(a, key).resolve())
    run(a)
