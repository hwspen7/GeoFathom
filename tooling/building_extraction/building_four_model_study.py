"""Incremental four-model ROI experiment: reuse all previous raw model work."""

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
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tooling import building_urban_upgrade as u
from tooling import building_candidate_study as raw
from tooling.building_object_refinement import counts
from geospatial_vision.building_candidate_pool import (
    from_ids,
    clip_candidate,
    oracle,
    features,
    select_candidates,
    validate_pool,
)
from geospatial_vision.building_four_model import POLICY, proposals, conflict_alternatives, append_unique, select
from geospatial_vision.building_instances import separate_components
from geospatial_vision.building_urban_metrics import urban_score
from geospatial_vision.building_study import _identity, boundary_scores
from geospatial_vision.building_study_cache import sealed, read_sealed
from geospatial_vision.building_upgrade_cache import PredictionCache
from geospatial_vision.building_dataset import canonical_sha
from imagery.store import file_sha256

MODEL = "geofathom-dino-lora"
INFERENCE_FILES = (
    "geospatial_vision/models/building_prediction.py",
    "geospatial_vision/models/semantic.py",
    "geospatial_vision/inference/tiles.py",
    "geospatial_vision/inference/tiled.py",
    "core/cuda_environment.py",
)
EVAL_FILES = (
    "tooling/building_extraction/building_four_model_study.py",
    "geospatial_vision/integration/building_four_model.py",
    "geospatial_vision/models/building_candidate_pool.py",
    "geospatial_vision/evaluation/building_urban_metrics.py",
    "geospatial_vision/pipelines/building_study.py",
    "geospatial_vision/evaluation/building_complete_metrics.py",
)


def identity(row, extent, model):
    import onnxruntime as ort
    from geospatial_vision.semantic import _manifest

    config = _manifest(MODEL)
    if any(
        config.get(k + "_channel") is None for k in ("boundary", "distance")
    ):
        raise ValueError("Require the trained three-head LoRA model.")
    return {
        "schema": "four-model-lora-roi-1",
        "source": row["image_sha256"],
        "extent": extent,
        "model": model,
        "device": "cuda",
        "augmentation": "flips",
        "tile_size": config["tile_size"],
        "halo": config["halo"],
        "runtime": ort.__version__,
        "inference": u.hashes(INFERENCE_FILES),
    }


def cached_fields(cache, key, row, rgb, v, *, authorized=False):
    found = cache.get(key)
    if found is None:
        if not authorized:
            raise ValueError("Missing LoRA cache; run all with --authorized.")
        from geospatial_vision.building_prediction import predict_image

        y, x, h, w = key["extent"]
        with TemporaryDirectory(prefix=".lora-native-", dir=cache.root) as tmp:
            chip = Path(tmp) / "native.tif"
            with rasterio.open(row["paths"]["image"]) as src:
                transform = src.window_transform(Window(x, y, w, h))
                crs = src.crs
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                with rasterio.open(
                    chip,
                    "w",
                    driver="GTiff",
                    width=w,
                    height=h,
                    count=3,
                    dtype="uint8",
                    transform=transform,
                    crs=crs,
                ) as dst:
                    dst.write(np.moveaxis(rgb, -1, 0))
                    dst.write_mask(v.astype(np.uint8) * 255)
            fields = predict_image(
                chip, MODEL, device="cuda", augmentation="flips"
            )
        if _identity(MODEL) != key["model"]:
            raise ValueError("Model changed during inference.")
        if not np.array_equal(fields["valid"], v):
            raise ValueError("LoRA native support differs.")
        values = np.stack(
            [fields[n] for n in ("probability", "boundary", "distance")] + [v]
        ).astype(np.float32)
        cache.put(key, values, {"roi_context_only": True, "native_grid": True})
    else:
        values, _ = found
    if (
        values.shape != (4, *v.shape)
        or values.dtype != np.float32
        or not np.array_equal(values[3], v)
        or not np.isfinite(values).all()
    ):
        raise ValueError("LoRA cache grid/support differs.")
    return dict(
        zip(
            ("probability", "boundary", "distance", "valid"),
            [values[0], values[1], values[2], v],
        )
    )


def historical_identity_differences(expected, actual):
    """Compare the physical/model contract, not today's producer fingerprint.

    The sealed historical report already binds the exact original receipt,
    including its historical producer hashes. Those hashes identify the
    past execution; they need not equal the current evaluator's code/AST.
    """
    differences = []
    fingerprints = {
        ("adapter",),
        ("model", "adapter_sha256"),
        ("model", "driver_sha256"),
    }
    gsd_fields = {
        ("layout", "target_gsd_m"),
        ("layout", "effective_gsd_m", 0),
        ("layout", "effective_gsd_m", 1),
    }

    def compare(left, right, path=()):
        label = ".".join(map(str, path))
        if path in fingerprints:
            # Retain both fingerprints in their original receipts; do not
            # replace a missing provenance field with a generated value.
            if not left or not right or type(left) is not type(right):
                differences.append(label)
            return
        if isinstance(left, dict) and isinstance(right, dict):
            if set(left) != set(right):
                differences.extend(
                    ".".join(map(str, (*path, k)))
                    for k in sorted(set(left) ^ set(right))
                )
            for k in sorted(set(left) & set(right)):
                compare(left[k], right[k], (*path, k))
        elif isinstance(left, (tuple, list)) and isinstance(
            right, (tuple, list)
        ):
            if len(left) != len(right):
                differences.append(label)
            else:
                for i, (a, b) in enumerate(zip(left, right)):
                    compare(a, b, (*path, i))
        elif path in gsd_fields:
            # PROJ/geodesic library changes can introduce tiny roundoff.
            # Native and inference grid dimensions remain exact.
            if (
                not isinstance(left, (int, float))
                or not isinstance(right, (int, float))
                or min(left, right) <= 0
                or not math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)
            ):
                differences.append(label)
        elif left != right:
            differences.append(label)

    compare(expected, actual)
    return differences


def frozen_raw_jobs(a, ds, rows, p, baseline):
    """Reuse exact historical raw receipts, never substitute a different pool.

    The original report binds source, ROI, and raw receipt digests. Current
    inference implementation hashes may differ (including Python AST versions).
    Producer fingerprints (including nested model adapter/driver hashes) may\n    differ from today's expected capture identity.
    """
    from types import SimpleNamespace

    if (
        baseline.get("schema") != "four-model-development-1"
        or baseline.get("dataset") != ds["fingerprint"]
        or baseline.get("parent_plan") != p["sha256"]
        or baseline.get("test_evaluated") is not False
    ):
        raise ValueError("Historical baseline dataset or plan differs.")
    old = {r["sample"]: r for r in baseline["samples"]}
    if len(old) != len(rows) or set(old) != {r["id"] for r in rows}:
        raise ValueError("Historical baseline scene coverage differs.")
    wanted = {digest for r in old.values() for digest in r["old_raw_receipts"]}
    found = {}
    if wanted:
        for path in sorted((a.output / "candidate-pools").glob("*/pool.json")):
            # Inspect receipts only, never launch historical inference.
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("sha256") not in wanted:
                continue
            value = read_sealed(path)
            if path.parent.name != canonical_sha(value["identity"]):
                raise ValueError(
                    "Historical raw receipt path identity differs."
                )
            if value["sha256"] in found:
                raise ValueError("Duplicate historical raw receipt.")
            found[value["sha256"]] = value
        if set(found) != wanted:
            raise ValueError(
                "Historical raw receipts missing: "
                + ", ".join(sorted(wanted - set(found)))
            )
    jobs = {}
    opts = SimpleNamespace(halo=a.halo, small_pass=True)
    raw_rows = [r for r in rows if not r.get("resolved_only", False)]
    expected = {}
    for row, name, tag, key, _, _, core in raw.jobs(opts, raw_rows, p):
        expected.setdefault(row["id"], {})[(name, tag)] = (key, core)
    for row in rows:
        prior = old[row["id"]]
        _, _, _, extent, core = raw.context(row, a.halo)
        if prior["extent"] != extent or prior["core"] != core:
            raise ValueError(
                "Historical baseline ROI/halo differs: " + row["id"]
            )
        is_resolved = row.get("resolved_only", False)
        if prior["pool_kind"] != (
            "resolved_only" if is_resolved else "raw_and_resolved"
        ):
            raise ValueError("Historical baseline pool kind differs.")
        receipts = prior["old_raw_receipts"]
        if is_resolved:
            if receipts:
                raise ValueError(
                    "Resolved-only baseline contains raw receipts."
                )
            continue
        candidates = expected[row["id"]]
        remaining = set(candidates)
        for digest in receipts:
            value = found[digest]
            actual = value["identity"]
            # Identify the expected pass by model and tag, then diagnose
            # individual contract differences instead of an opaque cache miss.
            details = {
                k: historical_identity_differences(candidates[k][0], actual)
                + ([] if value["core"] == candidates[k][1] else ["core"])
                for k in remaining
            }
            matches = [k for k, fields in details.items() if not fields]
            if len(matches) != 1:
                raise ValueError(
                    "Historical raw model/grid identity differs: "
                    + digest
                    + "; mismatched fields: "
                    + json.dumps(
                        {
                            "/".join(k): fields
                            for k, fields in sorted(details.items())
                        }
                    )
                )
            remaining.remove(matches[0])
            jobs.setdefault(row["id"], []).append((actual, value))
        if remaining not in (set(), {("pix2poly", "small")}):
            raise ValueError("Historical raw passes incomplete: " + row["id"])
    return jobs


def original_pool(a, ds, rows, p, *, baseline=None):
    readers = {}
    for name in u.MODELS:
        _, receipt, reader = u.read_bundle(a.results / name, ds, lazy=True)
        if receipt["model"] != p["models"][name] or (
            name == "unibuild"
            and receipt["sha256"] != p["semantic_bundle_sha256"]
        ):
            raise ValueError("Frozen old bundle differs.")
        readers[name] = reader
    if baseline is not None:
        jobs = frozen_raw_jobs(a, ds, rows, p, baseline)
    else:
        jobs = {}
        raw_rows = [row for row in rows if not row.get("resolved_only", False)]
        for row, name, tag, key, _, _, core in raw.jobs(a, raw_rows, p):
            path = raw.raw_path(a, key)
            if not path.exists():
                raise ValueError("Missing prior raw pool: " + str(path))
            receipt = read_sealed(path)
            if receipt["identity"] != key or receipt["core"] != core:
                raise ValueError("Raw cache identity differs.")
            jobs.setdefault(row["id"], []).append((key, receipt))
    for row in rows:
        rgb, v, gsd, extent, core = raw.context(row, a.halo)
        pool = []
        receipts = []
        for key, receipt in jobs.get(row["id"], []):
            if key["extent"] != extent:
                raise ValueError("Raw halo extent differs.")
            pool.extend(receipt["candidates"])
            receipts.append(receipt["sha256"])
        fields = u.selected_fields(
            {**row, "roi": extent}, readers["unibuild"][row["id"]][0]
        )
        if not np.array_equal(fields["valid"], v):
            raise ValueError("UniBuild support differs.")
        for family, model in (("pix", "pix2poly"), ("sam", "sampolybuild")):
            ids = u.selected_instances(
                {**row, "roi": extent}, readers[model][row["id"]][1]
            )
            pool.extend(from_ids(ids, family, "halo_original_" + family))
        q = fields["probability"]
        ids = separate_components(
            v & (q >= 0.5), np.maximum(q, 0), seed_distance=6, graph=True
        )
        pool.extend(from_ids(ids, "semantic", "halo_semantic"))
        validate_pool(pool, v.shape)
        yield row, rgb, v, gsd, extent, core, q, pool, receipts


def clipped_pool(pool, core, v):
    return [
        c for old in pool if (c := clip_candidate(old, core, v)) is not None
    ]


def compare_oracles(base, added, repair, truth, valid, gsd, core_area):
    reports = {}
    for name, pool in (
        ("old", base),
        ("lora_only", added),
        ("old_plus_lora", base + added),
        ("old_plus_lora_plus_repairs", base + added + repair),
    ):
        reports[name], _ = oracle(
            pool, truth, valid, gsd, core_area_m2=core_area
        )
    old = {r["reference_id"]: r for r in reports["old"]["references"]}
    new = {r["reference_id"]: r for r in reports["old_plus_lora"]["references"]}
    end = {
        r["reference_id"]: r
        for r in reports["old_plus_lora_plus_repairs"]["references"]
    }
    gains = []
    for i, r in old.items():
        gains.append(
            {
                "reference_id": i,
                "area_m2": r["area_m2"],
                "courtyard": r["courtyard"],
                "old_best": r["best_iou"],
                "new_best": new[i]["best_iou"],
                "repaired_best": end[i]["best_iou"],
                "new_source": new[i]["best_source"],
                "repair_source": end[i]["best_source"],
            }
        )
    for name in ("old_plus_lora", "old_plus_lora_plus_repairs"):
        for threshold, b in reports["old"]["thresholds"].items():
            if reports[name]["thresholds"][threshold]["matched"] < b["matched"]:
                raise ValueError("Additive candidate oracle cannot decrease.")
    return reports, gains


def load_native_experiment(a, rows):
    """A new DINO experiment is separate from the legacy three-head runtime."""
    import torch
    from safetensors.torch import load_file
    from geospatial_vision.building_dino import load_backbone
    from geospatial_vision.building_native_instance import NativeDino, HEADS

    manifest = json.loads(
        (a.native_checkpoint / "report.json").read_text(encoding="utf-8")
    )
    weights = a.native_checkpoint / "model.safetensors"
    if (
        manifest.get("schema") != "native-instance-experiment-1"
        or manifest.get("heads") != list(HEADS)
        or manifest.get("test_evaluated") is not False
        or manifest.get("checkpoint_sha256") != file_sha256(weights)
    ):
        raise ValueError("Native experiment checkpoint provenance differs.")
    for key in ("train_regions", "train_groups", "train_image_sha256"):
        if not isinstance(manifest.get(key), list) or not manifest[key]:
            raise ValueError(
                "Native experiment lacks training split provenance."
            )
    for row in rows:
        if (
            row["region"] in manifest["train_regions"]
            or row["group"] in manifest["train_groups"]
            or row["image_sha256"] in manifest["train_image_sha256"]
        ):
            raise ValueError(
                "Native experiment overlaps training source: " + row["id"]
            )
    size, halo = manifest["tile_size"], manifest["halo"]
    if not 64 <= size <= 512 or size % 32 or not 0 <= halo < size // 2:
        raise ValueError("Native experiment grid contract differs.")
    if a.native_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Native CUDA requested but unavailable.")
    encoder, identity = load_backbone(a.native_backbone)
    if identity != manifest["backbone"]:
        raise ValueError("Native backbone identity differs.")
    net = NativeDino(encoder)
    net.load_state_dict(load_file(str(weights)), strict=True)
    net.eval().to(a.native_device)
    a.native_identity = {
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "training_dataset": manifest["dataset"],
        "tile_size": size,
        "halo": halo,
        "device": a.native_device,
        "torch": str(torch.__version__),
        "manifest_sha256": file_sha256(a.native_checkpoint / "report.json"),
        "inference": u.hashes(
            (
                "geospatial_vision/reconstruction/building_native_instance.py",
                "geospatial_vision/pipelines/building_native_experiment.py",
                "geospatial_vision/models/building_dino.py",
            )
        ),
    }
    return net


def native_roi(a, row, rgb, valid, extent, *, capture):
    from geospatial_vision.building_native_experiment import full_fields
    from geospatial_vision.building_native_instance import native_candidates, decode_native
    from scipy.special import expit

    cache = PredictionCache(a.output / "cache" / "native-instance")
    key = {
        "schema": "native-instance-roi-1",
        "source": row["image_sha256"],
        "extent": extent,
        "model": a.native_identity,
    }
    saved = cache.get(key)
    if saved is None:
        if not capture:
            raise ValueError(
                "Missing native instance cache; run all --authorized."
            )
        image = np.where(valid[None], np.moveaxis(rgb, -1, 0), 0)
        values = full_fields(
            a.native_net,
            image,
            a.native_identity["tile_size"],
            a.native_identity["halo"],
            a.native_device,
        )
        values = np.concatenate([values, valid[None].astype(np.float32)])
        cache.put(key, values, {"native_grid": True, "roi_context_only": True})
    else:
        values, _ = saved
    if values.shape != (11, *valid.shape) or not np.array_equal(
        values[10], valid
    ):
        raise ValueError("Native cache support differs.")
    scale = a.native_identity["tile_size"]
    pred, trace = decode_native(values[:10], valid, offset_scale=scale)
    candidates, _ = native_candidates(values[:10], valid, offset_scale=scale)
    return candidates, pred, expit(values[0]), trace


def evaluate(a, ds, rows, p, model, *, capture=False):
    cache = PredictionCache(a.output / "cache" / "lora-native")
    result = []
    for row, rgb, v, gsd, extent, core, q, pool, receipts in original_pool(
        a, ds, rows, p
    ):
        key = identity(row, extent, model)
        fields = cached_fields(cache, key, row, rgb, v, authorized=capture)
        lora = fields["probability"]
        new, fused, delta, proposal_stats = proposals(pool, q, fields, v, gsd)
        combined = pool + new
        repairs, repair_stats = conflict_alternatives(combined, q, lora, v)
        repair, limits = append_unique(
            combined, repairs, v.shape, POLICY["max_overlap_repairs"]
        )
        # Same three-source pool, same halo and same core for all ablations.
        # Original selector is not retroactively modified by the new policy.
        x = features(pool, q, v, rgb, gsd)
        original, original_info = select_candidates(pool, x, v, trace=False)
        predictions = {
            "old_selector": (original, original_info),
            "new_selector_without_lora": select(
                pool, q, lora, v, rgb, gsd, dual=False
            ),
            "lora_evidence_only": select(pool, q, lora, v, rgb, gsd),
            "lora_evidence_and_proposals": select(
                combined, q, lora, v, rgb, gsd
            ),
            "lora_and_overlap_repairs": select(
                combined + repair, q, lora, v, rgb, gsd
            ),
        }
        reconstructed = []
        joint = []
        geometry_info = None
        geometry_pool = None
        if getattr(a, "reconstruct", False):
            from geospatial_vision.building_vector_reconstruction import reconstruction
            from geospatial_vision.building_identity_reconstruction import choose, shared_wall_alternatives
            # Start from the stronger old-family pool; weak LoRA remains evidence.
            reconstructed, detail = reconstruction(pool, q, lora, v, rgb, gsd)
            geometry_pool = pool + reconstructed
            candidates, wall_info = shared_wall_alternatives(
                geometry_pool, q, lora, fields["boundary"], v, rgb
            )
            joint, limits = append_unique(
                geometry_pool, candidates, v.shape, 96
            )
            geometry_info = {
                "vector": detail,
                "shared_wall": wall_info,
                "shared_wall_limits": limits,
                "joint_count": len(joint),
            }
            predictions["identity_selector_only"] = choose(
                pool, q, lora, v, rgb, gsd
            )
            predictions["native_vector_reconstruction"] = choose(
                geometry_pool, q, lora, v, rgb, gsd
            )
            geometry_pool = geometry_pool + joint
            predictions["joint_identity_reconstruction"] = choose(
                geometry_pool, q, lora, v, rgb, gsd
            )
            if getattr(a, "learned_model", None) is not None:
                predictions["learned_identity_reconstruction"] = choose(
                    geometry_pool, q, lora, v, rgb, gsd, learned=a.learned_model
                )
        native = []
        native_trace = None
        if getattr(a, "native_net", None) is not None:
            candidates, pred, native_p, native_trace = native_roi(
                a, row, rgb, v, extent, capture=capture
            )
            native, limits = append_unique(pool, candidates, v.shape, 512)
            native_trace["admission_limits"] = limits
            predictions["native_instance_only"] = (pred, native_trace)
            # Old and new DINO are correlated evidence, not independent votes.
            predictions["native_instance_fusion"] = select(
                pool + native, q, native_p, v, rgb, gsd
            )
        # Reference read happens after every prediction is frozen.
        cut = u.roi_slice(core)
        core_valid = v[cut]
        with rasterio.open(row["paths"]["labels"]) as src:
            eligible = core_valid & (
                src.read_masks(1, window=u.raster_window(row)) > 0
            )
        with rasterio.open(row["paths"]["instances"]) as src:
            truth = src.read(1, window=u.raster_window(row))
        area = ds["definition"]["provenance"]["core_area_m2"]
        oracles, contribution = compare_oracles(
            clipped_pool(pool, core, core_valid),
            clipped_pool(new, core, core_valid),
            clipped_pool(repair, core, core_valid),
            truth,
            eligible,
            gsd,
            area,
        )
        if native_trace is not None:
            cn = clipped_pool(native, core, core_valid)
            cb = clipped_pool(pool, core, core_valid)
            ca = clipped_pool(new + repair, core, core_valid)
            for name, candidates in (
                ("native_only", cn),
                ("old_plus_native", cb + cn),
                ("all_plus_native", cb + ca + cn),
            ):
                oracles[name], _ = oracle(
                    candidates, truth, eligible, gsd, core_area_m2=area
                )
        metrics = {}
        for name, (pred, info) in predictions.items():
            pred = pred[cut]
            metrics[name] = {
                "metrics": counts(pred, truth, eligible, gsd),
                "core50": urban_score(
                    pred, truth, eligible, gsd, threshold=0.5, core_area_m2=area
                ),
                "core75": urban_score(
                    pred, truth, eligible, gsd, core_area_m2=area
                ),
                "semantic_boundary": boundary_scores(
                    pred > 0, truth > 0, eligible
                ),
                "selection": info,
            }
        if a.reconstruct:
            from tooling.building_geometry_diagnostics import diagnose, export_vectors, reference_audit, quality_rows

            geometry_info.update(
                diagnose(
                    pool,
                    reconstructed,
                    joint,
                    geometry_pool,
                    predictions,
                    truth,
                    eligible,
                    core_valid,
                    core,
                    gsd,
                    area,
                )
            )
            geometry_info["vector_artifact"] = export_vectors(
                a.output,
                row,
                extent,
                core,
                geometry_pool,
                predictions["joint_identity_reconstruction"],
                core_valid,
            )
            geometry_info["reference_audit"] = reference_audit(
                a.output,
                row,
                extent,
                core,
                truth,
                eligible,
                [(k, pred[cut]) for k, (pred, _) in predictions.items()],
            )
            geometry_info["quality_training"] = quality_rows(
                geometry_pool,
                q,
                lora,
                rgb,
                v,
                core,
                truth,
                eligible,
                gsd,
                area,
                row,
            )
        record = {
            "sample": row["id"],
            "region": row["region"],
            "group": row["group"],
            "extent": extent,
            "pool_kind": "resolved_only"
            if row.get("resolved_only")
            else "raw_and_resolved",
            "reconstruction": geometry_info,
            "native_instance": native_trace,
            "core": core,
            "old_raw_receipts": receipts,
            "lora_cache_identity": key,
            "lora_cache_receipt": read_sealed(cache.path(key) / "receipt.json")[
                "sha256"
            ],
            "proposals": proposal_stats,
            "repairs": {
                **repair_stats,
                "limits": limits,
                "accepted": len(repair),
            },
            "mean_semantic_disagreement": float(delta[v].mean())
            if v.any()
            else None,
            "oracles": oracles,
            "reference_contribution": contribution,
            "scores": metrics,
        }
        result.append(record)
        print(
            json.dumps(
                {
                    "sample": row["id"],
                    "oracle75": {
                        k: m["thresholds"]["0.75"] for k, m in oracles.items()
                    },
                    "selected_core75": {
                        k: m["core75"]["core_tp"] for k, m in metrics.items()
                    },
                    "lora_new": len(new),
                    "repair_new": len(repair),
                }
            ),
            flush=True,
        )
    return result, cache.stats()


def summary(rows):
    output = {}
    for name in rows[0]["scores"]:
        r = [s["scores"][name] for s in rows]
        item = {}
        for key in ("pixel", "all50", "all75", "complete50", "complete75"):
            tp, fp, fn = (
                sum(x["metrics"][key][k] for x in r) for k in ("tp", "fp", "fn")
            )
            item[key] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            }
        for key in ("core50", "core75"):
            tp, fp, fn = (
                sum(x[key][k] for x in r)
                for k in ("core_tp", "core_fp", "core_fn")
            )
            item[key] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                "courtyard_preserved": sum(
                    x[key]["courtyard_preserved"] for x in r
                ),
                "courtyard_reference": sum(
                    x[key]["courtyard_reference"] for x in r
                ),
            }
            names = sorted({n for x in r for n in x[key]["sizes"]})
            item[key]["size_recall"] = {}
            for n in names:
                total, hit = (
                    sum(x[key]["sizes"].get(n, {}).get(k, 0) for x in r)
                    for k in ("reference", "matched")
                )
                item[key]["size_recall"][n] = {
                    "reference": total,
                    "matched": hit,
                    "recall": hit / total if total else None,
                }
        for key, get in (
            ("instance_boundary", lambda x: x["metrics"]["boundary"]),
            ("semantic_boundary", lambda x: x["semantic_boundary"]),
        ):
            p, t, mp, mt = (
                sum(get(x)[k] for x in r)
                for k in (
                    "predicted_boundary_pixels",
                    "reference_boundary_pixels",
                    "matched_predicted_pixels",
                    "matched_reference_pixels",
                )
            )
            precision = mp / p if p else 0.0
            recall = mt / t if t else 0.0
            item[key + "_f1"] = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
        output[name] = item
    return output


def main(a):
    ds, rows, p = u.verify_plan(a)
    if getattr(a, "suite", False):
        from tooling.building_geometry_diagnostics import suite_rows

        rows = suite_rows(a, ds, p, rows)
    if (
        ds["definition"]["provenance"].get("development_only") is not True
        or not rows
        or any(r["split"] != "validation" for r in rows)
    ):
        raise ValueError("Use development ROIs only.")
    if any("roi" not in r for r in rows):
        raise ValueError(
            "Current experiment requires bounded cached ROIs, not full scenes."
        )
    implementation = u.hashes(
        EVAL_FILES
        + (
            (
                "geospatial_vision/reconstruction/building_vector_reconstruction.py",
                "geospatial_vision/reconstruction/building_identity_reconstruction.py",
                "tooling/building_extraction/building_geometry_diagnostics.py",
                "geospatial_vision/evaluation/building_accuracy.py",
                "geospatial_vision/evaluation/building_candidate_quality.py",
            )
            if a.reconstruct
            else ()
        )
    )
    if getattr(a, "quality", None) is not None:
        if not a.reconstruct:
            raise ValueError("Learned ranker requires reconstruction.")
        receipt = read_sealed(a.quality)
        if (
            receipt.get("dataset") != ds["fingerprint"]
            or receipt.get("feature_contract") != "geometry-halo-quality-1"
            or receipt.get("implementation") != implementation
            or any(r["region"] in receipt["regions"] for r in rows)
        ):
            raise ValueError(
                "Quality model requires same corpus identity and unseen regions."
            )
        a.learned_model = receipt
    selection = read_sealed(a.selection)
    if selection.get("test_used_for_selection") is not False:
        raise ValueError("Require frozen development selection.")
    model = _identity(MODEL)
    if model not in selection["models"]:
        raise ValueError(
            "Installed LoRA does not match frozen training-study identity."
        )
    workloads = []
    cache = PredictionCache(a.output / "cache" / "lora-native")
    # Preflight all old raw receipts before any neural execution.
    for row, rgb, v, gsd, extent, core, q, pool, receipts in original_pool(
        a, ds, rows, p
    ):
        key = identity(row, extent, model)
        stride = key["tile_size"] - 2 * key["halo"]
        n = math.ceil(v.shape[0] / stride) * math.ceil(v.shape[1] / stride)
        workloads.append(
            {
                "sample": row["id"],
                "tiles": n,
                "old_raw_pools": len(receipts),
                "cached": cache.get(key) is not None,
            }
        )
    needed = sum(r["tiles"] for r in workloads if not r["cached"])
    if needed > a.max_lora_tiles:
        raise ValueError("LoRA tile budget exceeded.")
    print(
        json.dumps(
            {
                "samples": workloads,
                "new_lora_tiles": needed,
                "new_external_model_tiles": 0,
                "qualified": False,
            }
        ),
        flush=True,
    )
    if getattr(a, "native_checkpoint", None) is not None:
        if a.native_backbone is None:
            raise ValueError("--native-backbone required.")
        if a.action != "plan":
            if a.action == "all" and not a.authorized:
                raise ValueError("Explicit --authorized required.")
            a.native_net = load_native_experiment(a, rows)
        print(
            json.dumps(
                {
                    "native_checkpoint": str(a.native_checkpoint),
                    "native_model_requested": True,
                    "qualified": False,
                }
            ),
            flush=True,
        )
    if a.action == "plan":
        return
    if a.action == "all" and not a.authorized:
        raise ValueError("Explicit --authorized required.")
    results, cache_stats = evaluate(
        a, ds, rows, p, model, capture=a.action == "all"
    )
    if _identity(MODEL) != model:
        raise ValueError("LoRA identity changed.")
    reconstruction_policy = None
    if getattr(a, "reconstruct", False):
        from geospatial_vision.building_vector_reconstruction import POLICY as VECTOR_POLICY
        from geospatial_vision.building_identity_reconstruction import POLICY as IDENTITY_POLICY

        reconstruction_policy = {
            "vector": VECTOR_POLICY,
            "identity": IDENTITY_POLICY,
        }
    report = sealed(
        {
            "schema": "four-model-development-1",
            "dataset": ds["fingerprint"],
            "parent_plan": p["sha256"],
            "selection_sha256": selection["sha256"],
            "models": {**p["models"], "lora": model},
            "implementation": implementation,
            "native_experiment": getattr(a, "native_identity", None),
            "policy": POLICY,
            "reconstruction_policy": reconstruction_policy,
            "samples": results,
            "aggregate": summary(results),
            "cache_stats": cache_stats,
            "reconstruction_enabled": getattr(a, "reconstruct", False),
            "suite": getattr(a, "suite", False),
            "learned_ranker": getattr(a, "learned_model", {}).get("sha256"),
            "stratified_aggregate": {
                kind: summary(
                    [row for row in results if row["pool_kind"] == kind]
                )
                for kind in sorted({row["pool_kind"] for row in results})
            },
            "test_evaluated": False,
            "qualified": False,
            "model_promoted": False,
            "limitations": [
                "ROI/context study, not full-scene certification.",
                "Oracle relaxes mutual overlap.",
                "LoRA proposals are dense partitions, not native detector instances.",
                "Local reliability is heuristic, not independently calibrated.",
                "No new physical image detail or ground-truth correction.",
            ],
        }
    )
    dest = a.output / "four-model-studies" / report["sha256"] / "report.json"
    u.atomic_json(dest, report)
    print(
        json.dumps(
            {
                "report": str(dest),
                "aggregate": report["aggregate"],
                "qualified": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "all", "evaluate"))
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument(
        "--selection",
        type=Path,
        default=ROOT / "data/building-robust-validation/selection.json",
    )
    for k, default in (
        ("dataset", ROOT / "data/building-urban48-development/dataset.json"),
        ("results", ROOT / "data/building-urban48-results"),
        ("output", ROOT / "data/building-urban48-upgrade"),
    ):
        p.add_argument("--" + k, type=Path, default=default)
    p.add_argument("--halo", type=int, default=96)
    p.add_argument(
        "--quality",
        type=Path,
        help="Cross-region supported reconstruction ranker, optional.",
    )
    p.add_argument("--small-pass", action="store_true")
    p.add_argument(
        "--reconstruct",
        action="store_true",
        help="Native image graph cut, continuous vector fitting, shared-wall reconstruction and identity selection.",
    )
    p.add_argument(
        "--suite",
        action="store_true",
        help="Also run fixed eight-scene resolved-cache pilot; no old external inference.",
    )
    p.add_argument("--max-lora-tiles", type=int, default=64)
    p.add_argument(
        "--native-checkpoint",
        type=Path,
        help="Optional trained native-instance experiment directory.",
    )
    p.add_argument("--native-backbone", type=Path)
    p.add_argument("--native-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    if not 0 <= a.halo <= 256 or not 1 <= a.max_lora_tiles <= 512:
        raise ValueError("Invalid ROI inference budget.")
    for k in ("plan", "selection", "dataset", "results", "output"):
        setattr(a, k, getattr(a, k).resolve())
    main(a)
