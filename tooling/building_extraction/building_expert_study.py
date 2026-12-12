"""Independent expert admission on the existing frozen nine-scene ROI plan."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from PIL import Image

from imagery.store import file_sha256
from geospatial_vision.building_experts import (
    EXPERTS,
    layout,
    tile_rgb,
    place,
    deduplicate,
    independent_prediction,
    coco_candidates,
    probability_candidates,
)
from geospatial_vision.building_candidate_pool import validate_pool, oracle
from geospatial_vision.building_study_cache import sealed, read_sealed
from geospatial_vision.building_urban_metrics import urban_score
from tooling import building_urban_upgrade as u
from tooling.building_candidate_study import context
from tooling.building_four_model_study import original_pool, clipped_pool
from tooling.building_geometry_diagnostics import suite_rows


def frozen(a):
    ds, rows, plan = u.verify_plan(a)
    if a.suite:
        rows = suite_rows(a, ds, plan, rows)
    if (
        ds["definition"]["provenance"].get("development_only") is not True
        or not rows
        or any(r["split"] != "validation" or "roi" not in r for r in rows)
    ):
        raise ValueError("Expert study requires frozen validation ROIs")
    return ds, rows, plan


def prepare(a):
    ds, rows, plan = frozen(a)
    spec = EXPERTS[a.model]
    directory = a.workspace / a.model
    if directory.exists():
        raise ValueError("Expert workspace already exists")
    size = a.tile_size if a.tile_size is not None else spec["tile"]
    stride = a.stride if a.stride is not None else spec["stride"]
    if not 64 <= size <= 1024 or not 0 < stride <= size:
        raise ValueError("Invalid detail grid")
    # Reject over-budget work before writing the first image.
    if "gsd_range" in spec:
        lo, hi = spec["gsd_range"]
        for r in rows:
            gsd = context(r, a.halo)[2]
            if min(gsd) < lo or max(gsd) > hi:
                raise ValueError(
                    "Expert requires original source GSD within "
                    + str(spec["gsd_range"])
                    + " m; do not downsample this benchmark to simulate a sensor"
                )
    total = sum(
        len(layout(context(r, a.halo)[1].shape, size, stride)) for r in rows
    )
    if total > a.max_tiles:
        raise ValueError("Expert tile budget exceeded")
    directory.mkdir(parents=True)
    (directory / "images").mkdir()
    records = []
    for row in rows:
        rgb, valid, gsd, extent, core = context(row, a.halo)
        for tile in layout(valid.shape, size, stride):
            name = "tile-%06d.png" % len(records)
            file = directory / "images" / name
            Image.fromarray(tile_rgb(rgb, valid, tile, size)).save(file)
            records.append(
                {
                    "tile_id": len(records) + 1,
                    "file": name,
                    "sample": row["id"],
                    "source": row["image_sha256"],
                    "extent": extent,
                    "core": core,
                    "tile": list(tile),
                    "image_sha256": file_sha256(file),
                }
            )
    if len(records) > a.max_tiles:
        raise ValueError("Expert tile budget exceeded")
    receipt = sealed(
        {
            "schema": "building-expert-input",
            "model": a.model,
            "dataset": ds["fingerprint"],
            "plan": plan["sha256"],
            "halo": a.halo,
            "suite": a.suite,
            "tile_size": size,
            "stride": stride,
            "tiles": records,
        }
    )
    u.atomic_json(directory / "inputs.json", receipt)
    return {
        "workspace": str(directory),
        "tiles": len(records),
        "model": a.model,
        "reference_labels_exported": False,
        "qualified": False,
    }


def manifest(directory, model):
    value = read_sealed(directory / "inputs.json")
    if value["schema"] != "building-expert-input" or value["model"] != model:
        raise ValueError("Expert input identity differs")
    for row in value["tiles"]:
        path = directory / "images" / row["file"]
        if path.name != row["file"] or file_sha256(path) != row["image_sha256"]:
            raise ValueError("Expert input bytes differ")
    return value


def save_tile(directory, identity, row, candidates, size, proposals=None):
    validate_pool(candidates, (size, size))
    if any(c["family"] != identity["model"] for c in candidates):
        raise ValueError("Unexpected expert source")
    dest = directory / "predictions" / ("%06d.json" % row["tile_id"])
    u.atomic_json(
        dest,
        sealed(
            {
                "identity": identity,
                "tile": row,
                "candidates": candidates,
                **(
                    {"detector_proposals": proposals}
                    if proposals is not None
                    else {}
                ),
            }
        ),
    )


def identity(a, m):
    if a.checkpoint is None or not a.checkpoint.is_file():
        raise ValueError("Provide a reviewed local checkpoint")
    digest = file_sha256(a.checkpoint)
    if digest != a.checkpoint_sha256:
        raise ValueError("Checkpoint SHA-256 differs from explicit review")
    official = EXPERTS[a.model].get("official_sha256")
    if official is not None and official != digest:
        raise ValueError("BONAI weights differ from official checkpoint")
    material = {
        "model": a.model,
        "input": m["sha256"],
        "checkpoint_sha256": digest,
        "mode": EXPERTS[a.model]["mode"],
        "device": a.device,
        "implementation": u.hashes(
            (
                "geospatial_vision/models/building_experts.py",
                "geospatial_vision/models/building_expert_adapters.py",
                "tooling/building_extraction/building_expert_study.py",
                "geospatial_vision/models/building_additional_adapters.py",
                "geospatial_vision/models/building_satlas.py",
            )
        ),
    }
    material["tile_size"] = m.get("tile_size", EXPERTS[a.model]["tile"])
    material["stride"] = m.get("stride", EXPERTS[a.model]["stride"])
    material["auxiliary"] = {
        key: file_sha256(path) for key, path in a.auxiliary.items()
    }
    required = set(EXPERTS[a.model].get("auxiliary", []))
    if a.model == "acpv":
        required = {"vae", "vmamba"}
    if set(a.auxiliary) != required:
        raise ValueError(
            "Required auxiliary files: " + ", ".join(sorted(required))
        )
    if a.model == "satlas-building":
        report = json.loads(
            (a.checkpoint.parent / "report.json").read_text(encoding="utf-8")
        )
        if (
            report.get("schema") != "satlas-building-head"
            or report.get("checkpoint_sha256") != digest
            or report.get("backbone_sha256")
            != material["auxiliary"]["backbone"]
        ):
            raise ValueError("Satlas trained-head provenance differs")
        material["training"] = {
            k: report[k]
            for k in (
                "dataset",
                "train_regions",
                "train_groups",
                "train_image_sha256",
            )
        }
    if a.model == "polyfootnet" and not a.upstream_revision:
        raise ValueError(
            "PolyFootNet requires a real released checkpoint and reviewed source revision"
        )
    if a.upstream is not None:
        head = subprocess.check_output(
            ["git", "-C", str(a.upstream), "rev-parse", "HEAD"], text=True
        ).strip()
        changed = subprocess.check_output(
            [
                "git",
                "-C",
                str(a.upstream),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            text=True,
        ).strip()
        if changed:
            raise ValueError("Upstream tracked source differs from its commit")
        expected = EXPERTS[a.model].get("revision") or a.upstream_revision
        if head != expected:
            raise ValueError(
                "Upstream revision differs; pin the reviewed checkout"
            )
        material["upstream_revision"] = head
    return material


def capture(a):
    if not a.authorized:
        raise ValueError(
            "Explicit authorization after license and source review required"
        )
    directory = a.workspace / a.model
    m = manifest(directory, a.model)
    ident = identity(a, m)
    mode = EXPERTS[a.model]["mode"]
    proposals_by_tile = {}
    if a.model == "roipoly":
        proposal_dir = (a.proposals_workspace or a.workspace) / "polyrcnn"
        pm = manifest(proposal_dir, "polyrcnn")
        complete = read_sealed(proposal_dir / "completed.json")
        if (
            pm["tiles"] != m["tiles"]
            or pm["dataset"] != m["dataset"]
            or pm["plan"] != m["plan"]
            or complete["input"] != pm["sha256"]
            or complete["tiles"] != len(pm["tiles"])
        ):
            raise ValueError(
                "RoIPoly requires matching completed PolyR-CNN detector predictions"
            )
        from geospatial_vision.building_experts import checked_proposals

        digests = []
        for row in pm["tiles"]:
            r = read_sealed(
                proposal_dir / "predictions" / ("%06d.json" % row["tile_id"])
            )
            if (
                r["tile"] != row
                or r["identity"] != complete["identity"]
                or "detector_proposals" not in r
            ):
                raise ValueError("RoIPoly predicted proposal receipt differs")
            proposals_by_tile[row["tile_id"]] = checked_proposals(
                r["detector_proposals"], (m["tile_size"], m["tile_size"])
            )
            digests.append(r["sha256"])
        ident["proposal_receipts"] = digests
        ident["proposal_identity"] = complete["identity"]
    if a.predictions is not None and mode == "direct":
        raise ValueError("Direct expert does not accept external predictions")
    size = m["tile_size"]
    if mode == "direct":
        ident["scales"] = a.scales
        import torch

        if a.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA unavailable")
        ident["runtime"] = {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0)
            if a.device == "cuda"
            else None,
        }
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if a.upstream is None:
            raise ValueError("Provide the reviewed upstream repository")
        from geospatial_vision.building_expert_adapters import load

        predict = load(a.model, a.upstream, a.checkpoint, a.device, a.auxiliary)
    elif mode == "coco":
        # Require an explicit output manifest with one entry for EVERY tile,
        # including explicit empty predictions. Do not infer missing as empty.
        raw = json.loads(a.predictions.read_text(encoding="utf-8"))
        if (
            raw["input_sha256"] != m["sha256"]
            or raw["checkpoint_sha256"] != ident["checkpoint_sha256"]
        ):
            raise ValueError("COCO output provenance differs")
        outputs = raw["tiles"]
        if set(outputs) != {str(r["tile_id"]) for r in m["tiles"]}:
            raise ValueError("Missing or unexpected COCO tile")
        ident["import_sha256"] = file_sha256(a.predictions)
    else:
        # Large model decoder-only release is not a complete ONNX. Use only
        # actual native probability outputs from the authorized upstream model.
        raw = json.loads(a.predictions.read_text(encoding="utf-8"))
        if (
            raw["input_sha256"] != m["sha256"]
            or raw["checkpoint_sha256"] != ident["checkpoint_sha256"]
        ):
            raise ValueError("Probability output provenance differs")
        outputs = raw["tiles"]
        if set(outputs) != {str(r["tile_id"]) for r in m["tiles"]}:
            raise ValueError("Missing or unexpected probability tile")
        ident["import_sha256"] = file_sha256(a.predictions)
    root = directory / "predictions"
    root.mkdir(exist_ok=True)
    selected = m["tiles"] if a.limit is None else m["tiles"][: a.limit]
    for row in selected:
        target = root / ("%06d.json" % row["tile_id"])
        if target.exists():
            previous = read_sealed(target)
            if previous["identity"] != ident or previous["tile"] != row:
                raise ValueError("Prediction cache identity differs")
            continue
        if mode == "direct":
            rgb = np.asarray(
                Image.open(directory / "images" / row["file"]).convert("RGB")
            )
            if a.model == "roipoly":
                candidates = predict(rgb, proposals_by_tile[row["tile_id"]])
            elif a.scales == [1.0]:
                candidates = predict(rgb)
            else:
                from geospatial_vision.building_experts import scaled_candidates

                candidates = scaled_candidates(predict, rgb, a.model, a.scales)
        elif mode == "coco":
            candidates = coco_candidates(
                outputs[str(row["tile_id"])], (size, size), family=a.model
            )
        else:
            rec = outputs[str(row["tile_id"])]
            path = (a.predictions.parent / rec["file"]).resolve()
            if (
                not path.is_relative_to(a.predictions.parent.resolve())
                or file_sha256(path) != rec["sha256"]
            ):
                raise ValueError("Probability tile bytes differ")
            candidates = probability_candidates(
                np.load(path, allow_pickle=False), (size, size), family=a.model
            )
        proposals = (
            getattr(predict, "proposals", None)
            if mode == "direct" and a.model == "polyrcnn" and a.scales == [1.0]
            else None
        )
        save_tile(directory, ident, row, candidates, size, proposals=proposals)
        print(
            json.dumps(
                {
                    "model": a.model,
                    "tile": row["tile_id"],
                    "candidates": len(candidates),
                }
            ),
            flush=True,
        )
    if file_sha256(a.checkpoint) != ident["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed during inference")
    if any(
        file_sha256(path) != ident["auxiliary"][key]
        for key, path in a.auxiliary.items()
    ):
        raise ValueError("Auxiliary weights changed during inference")
    telemetry = {}
    if mode == "direct" and a.device == "cuda":
        torch.cuda.synchronize()
        telemetry = {
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
            "device": torch.cuda.get_device_name(0),
            "hardware_profiled": False,
        }
    if len(selected) < len(m["tiles"]):
        return {
            "model": a.model,
            "tiles_processed_or_reused": len(selected),
            "tiles_required": len(m["tiles"]),
            "complete": False,
            "telemetry": telemetry,
            "qualified": False,
        }
    receipt = sealed(
        {
            "identity": ident,
            "input": m["sha256"],
            "tiles": len(m["tiles"]),
            "qualified": False,
        }
    )
    u.atomic_json(directory / "completed.json", receipt)
    return {**receipt, "telemetry": telemetry}


def score(a):
    ds, rows, plan = frozen(a)
    experts = {}
    for model in a.models:
        directory = a.expert_workspaces.get(model, a.workspace) / model
        m = manifest(directory, model)
        complete = read_sealed(directory / "completed.json")
        if (
            m["dataset"] != ds["fingerprint"]
            or m["plan"] != plan["sha256"]
            or m["halo"] != a.halo
            or m["suite"] != a.suite
            or complete["input"] != m["sha256"]
            or complete["tiles"] != len(m["tiles"])
        ):
            raise ValueError("Expert study scope differs")
        ident = complete["identity"]
        if "training" in ident:
            tr = ident["training"]
            if any(
                r["region"] in tr["train_regions"]
                or r["group"] in tr["train_groups"]
                or r["image_sha256"] in tr["train_image_sha256"]
                for r in rows
            ):
                raise ValueError(
                    "Expert training/evaluation geographic leakage"
                )
        experts[model] = (directory, m, ident)
    baseline = (
        read_sealed(a.baseline_report)
        if a.baseline_report is not None
        else None
    )
    historical = (
        {r["sample"]: r for r in baseline["samples"]} if baseline else {}
    )
    from geospatial_vision.building_expert_quality import diagnostic, calibration_rows, scene_features, fuse

    identities = {k: x[2] for k, x in experts.items()}
    calibration = read_sealed(a.calibration) if a.calibration else None
    learner = None
    if a.proposal_checkpoint:
        from geospatial_vision.building_proposal_correction import load_reviewed

        learner = load_reviewed(
            a.proposal_checkpoint, identities, rows, a.device
        )
    records = []
    fit_rows = []
    for (
        row,
        rgb,
        valid,
        gsd,
        extent,
        core,
        q,
        base,
        old_receipts,
    ) in original_pool(a, ds, rows, plan, baseline=baseline):
        pools, independent = {}, {}
        for model, (directory, m, ident) in experts.items():
            raw = []
            tiles = [t for t in m["tiles"] if t["sample"] == row["id"]]
            expected = layout(valid.shape, m["tile_size"], m["stride"])
            if [tuple(t["tile"]) for t in tiles] != expected:
                raise ValueError("Expert tile coverage differs")
            for t in tiles:
                if (
                    t["extent"] != extent
                    or t["core"] != core
                    or t["source"] != row["image_sha256"]
                ):
                    raise ValueError("Native ROI transform differs")
                result = read_sealed(
                    directory / "predictions" / ("%06d.json" % t["tile_id"])
                )
                if result["identity"] != ident or result["tile"] != t:
                    raise ValueError("Expert tile receipt differs")
                validate_pool(
                    result["candidates"], (m["tile_size"], m["tile_size"])
                )
                raw.extend(place(result["candidates"], t["tile"], valid, model))
            pools[model] = deduplicate(raw, valid.shape)
            # Do not mix roof and shifted footprint as independent detections.
            primary = (
                [
                    c
                    for c in pools[model]
                    if c["source"].split("@")[0] == "footprint"
                ]
                if model == "loft"
                else pools[model]
            )
            independent[model] = independent_prediction(primary, valid)[0]
        from geospatial_vision.building_candidate_pool import features, select_candidates
        from geospatial_vision.building_proposal_correction import unique_pool

        old_pool = unique_pool(base)
        independent["old_selected"], _ = select_candidates(
            old_pool, features(old_pool, q, valid, rgb, gsd), valid
        )
        primary_pool = unique_pool(
            list(base)
            + [
                c
                for name, p in pools.items()
                for c in p
                if name != "loft" or c["source"].split("@")[0] == "footprint"
            ]
        )
        independent["all_experts_evidence"], _ = select_candidates(
            primary_pool, features(primary_pool, q, valid, rgb, gsd), valid
        )
        learned_extra = []
        learned_trace = None
        if learner is not None:
            from geospatial_vision.building_proposal_correction import score_proposals, select_scored

            net, receipt, admitted = learner
            admitted_pool = unique_pool(
                [
                    c
                    for k, p in pools.items()
                    if k in admitted
                    for c in p
                    if k != "loft" or c["source"].split("@")[0] == "footprint"
                ]
            )
            proposed, scores, learned_extra, n = score_proposals(
                net, admitted_pool, rgb, valid, a.device
            )
            independent["learned_raw"], _ = select_scored(
                proposed,
                scores,
                valid,
                receipt["threshold"],
                allow_refined=False,
            )
            independent["learned_experts"], learned_trace = select_scored(
                proposed, scores, valid, receipt["threshold"]
            )
            learned_trace.update(original=n, refined=len(learned_extra))
        refinement = None
        derived = []
        if a.refine_sam3:
            from geospatial_vision.building_sam3_refine import alternatives as refine, select
            from geospatial_vision.building_candidate_pool import MAX_CANDIDATES, MAX_MASK_PIXELS

            peers = list(base) + [
                c
                for k, p in pools.items()
                if k != "sam3" and k != "loft"
                for c in p
            ]
            original = list(base) + [c for p in pools.values() for c in p]
            derived, refinement = refine(
                pools["sam3"],
                peers,
                rgb,
                valid,
                max_new=max(0, min(1200, MAX_CANDIDATES - len(original))),
                max_pixels=max(
                    0,
                    min(
                        12_000_000,
                        MAX_MASK_PIXELS
                        - sum(c["box"][2] * c["box"][3] for c in original),
                    ),
                ),
            )
            independent["sam3_selected"], _ = select(pools["sam3"], rgb, valid)
            independent["sam3_refined"], refinement["selection"] = select(
                pools["sam3"] + derived, rgb, valid
            )
        if calibration is not None:
            independent["calibrated_fusion"], _ = fuse(
                [
                    c
                    for k, pool in pools.items()
                    for c in pool
                    if k != "loft" or c["source"].split("@")[0] == "footprint"
                ],
                valid,
                gsd,
                calibration,
                {
                    k: {
                        n: v
                        for n, v in ident.items()
                        if n not in ("input", "import_sha256")
                    }
                    for k, ident in identities.items()
                },
                row["region"],
                row["group"],
            )
        # Ground truth is opened only after all candidates and predictions are fixed.
        cut = u.roi_slice(core)
        with rasterio.open(row["paths"]["labels"]) as src:
            eligible = valid[cut] & (
                src.read_masks(1, window=u.raster_window(row)) > 0
            )
        with rasterio.open(row["paths"]["instances"]) as src:
            truth = src.read(1, window=u.raster_window(row))
        area = ds["definition"]["provenance"]["core_area_m2"]
        cb = clipped_pool(base, core, valid[cut])
        alternatives = {"old": cb}
        union = list(cb)
        for model, pool in pools.items():
            cp = clipped_pool(pool, core, valid[cut])
            alternatives[model] = cp
            alternatives["old_plus_" + model] = cb + cp
            union.extend(cp)
            if model == "loft":
                alternatives["loft_roof"] = [
                    c for c in cp if c["source"].split("@")[0] == "roof"
                ]
                alternatives["loft_footprint"] = [
                    c for c in cp if c["source"].split("@")[0] == "footprint"
                ]
        alternatives["all_experts"] = union
        if learner is not None:
            alternatives["learned_experts_pool"] = clipped_pool(
                admitted_pool, core, valid[cut]
            ) + clipped_pool(learned_extra, core, valid[cut])
            from geospatial_vision.building_candidate_pool import MAX_CANDIDATES, MAX_MASK_PIXELS

            added = []
            budget = MAX_MASK_PIXELS - sum(
                c["box"][2] * c["box"][3] for c in union
            )
            for c in clipped_pool(learned_extra, core, valid[cut]):
                n = c["box"][2] * c["box"][3]
                if len(union) + len(added) < MAX_CANDIDATES and n <= budget:
                    added.append(c)
                    budget -= n
            alternatives["all_experts_learned"] = union + added
        if a.refine_sam3:
            cd = clipped_pool(derived, core, valid[cut])
            alternatives["sam3_refined"] = alternatives["sam3"] + cd
            alternatives["all_experts_refined"] = union + cd
        scored = {
            k: oracle(v, truth, eligible, gsd, core_area_m2=area)
            for k, v in alternatives.items()
        }
        report = {k: r[0] for k, r in scored.items()}
        diagnostic_rows = {
            k: diagnostic(
                v, truth, eligible, gsd, {**report[k], "core_area_m2": area}
            )
            for k, v in alternatives.items()
        }
        scene = scene_features(rgb, valid, gsd)
        for model in pools:
            key = "loft_footprint" if model == "loft" else model
            fit_rows.extend(
                calibration_rows(
                    alternatives[key],
                    truth,
                    eligible,
                    gsd,
                    scored[key][1],
                    row["region"],
                    row["group"],
                    row["id"],
                    scene,
                )
            )
        if baseline is not None:
            old = historical[row["id"]]["oracles"]["old"]
            for threshold, value in old["thresholds"].items():
                observed = report["old"]["thresholds"][threshold]
                if any(
                    observed[k] != value[k] for k in ("matched", "reference")
                ):
                    raise ValueError(
                        "Historical baseline oracle differs: "
                        + row["id"]
                        + " @"
                        + threshold
                    )
        metrics = {
            k: {
                str(t): urban_score(
                    v[cut], truth, eligible, gsd, threshold=t, core_area_m2=area
                )
                for t in (0.5, 0.75, 0.9)
            }
            for k, v in independent.items()
        }
        records.append(
            {
                "sample": row["id"],
                "pool_kind": "resolved_only"
                if row.get("resolved_only")
                else "raw_and_resolved",
                "old_raw_receipts": old_receipts,
                "oracle": report,
                "independent": metrics,
                "diagnostics": diagnostic_rows,
                "sam3_refinement": refinement,
                "learned_selection": learned_trace,
            }
        )
        print(
            json.dumps(
                {
                    "sample": row["id"],
                    "oracle75": {
                        k: v["thresholds"]["0.75"] for k, v in report.items()
                    },
                }
            ),
            flush=True,
        )
    aggregate = {}
    for key in records[0]["oracle"]:
        total = sum(
            r["oracle"][key]["thresholds"]["0.75"]["reference"] for r in records
        )
        hit = sum(
            r["oracle"][key]["thresholds"]["0.75"]["matched"] for r in records
        )
        aggregate[key] = {
            "matched": hit,
            "reference": total,
            "recall": hit / total if total else None,
        }
    actual = {}
    for key in records[0]["independent"]:
        actual[key] = {}
        for threshold in ("0.5", "0.75", "0.9"):
            tp, fp, fn = (
                sum(
                    r["independent"][key][threshold]["core_" + n]
                    for r in records
                )
                for n in ("tp", "fp", "fn")
            )
            actual[key][threshold] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / max(1, tp + fp),
                "recall": tp / max(1, tp + fn),
                "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            }
    report = sealed(
        {
            "schema": "building-expert-admission",
            "plan": plan["sha256"],
            "dataset": ds["fingerprint"],
            "models": {k: x[2] for k, x in experts.items()},
            "aggregate_oracle75": aggregate,
            "aggregate_actual": actual,
            "samples": records,
            "proposal_learning_sha256": learner[1]["sha256"]
            if learner is not None
            else None,
            "learned_families": sorted(learner[2])
            if learner is not None
            else [],
            "sam3_refinement_sha256": file_sha256(
                ROOT
                / "geospatial_vision/reconstruction/building_sam3_refine.py"
            )
            if a.refine_sam3
            else None,
            "historical_baseline_sha256": baseline["sha256"]
            if baseline
            else None,
            "calibration_rows": fit_rows,
            "calibration_sha256": calibration["sha256"]
            if calibration
            else None,
            "test_evaluated": False,
            "qualified": False,
            "model_promoted": False,
        }
    )
    dest = a.workspace / "studies" / report["sha256"] / "report.json"
    u.atomic_json(dest, report)
    return {
        "report": str(dest),
        "aggregate_oracle75": aggregate,
        "aggregate_actual": actual,
        "qualified": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("catalog", "prepare", "capture", "score"))
    p.add_argument("--model", choices=tuple(EXPERTS))
    p.add_argument("--models", nargs="+", choices=tuple(EXPERTS))
    p.add_argument(
        "--workspace", type=Path, default=ROOT / "data/building-experts"
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/building-urban48-development/dataset.json",
    )
    p.add_argument(
        "--results", type=Path, default=ROOT / "data/building-urban48-results"
    )
    p.add_argument(
        "--output", type=Path, default=ROOT / "data/building-urban48-upgrade"
    )
    p.add_argument("--plan", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument(
        "--proposal-checkpoint",
        type=Path,
        help="Reviewed disjoint-region proposal correction model",
    )
    p.add_argument(
        "--tile-size", type=int, help="SAM3 detail tile size on native grid"
    )
    p.add_argument(
        "--stride", type=int, help="SAM3 detail stride on native grid"
    )
    p.add_argument(
        "--refine-sam3",
        action="store_true",
        help="Label-free offline SAM3 refinement ablation",
    )
    p.add_argument(
        "--expert-workspace",
        action="append",
        default=[],
        metavar="MODEL=PATH",
        help="Read selected expert from separate sealed workspace",
    )
    p.add_argument(
        "--baseline-report",
        type=Path,
        help="Reuse exact old raw receipt identities from a sealed four-model study.",
    )
    p.add_argument("--suite", action="store_true")
    p.add_argument("--halo", type=int, default=96)
    p.add_argument("--small-pass", action="store_true")
    p.add_argument("--max-tiles", type=int, default=512)
    p.add_argument(
        "--scales",
        nargs="+",
        type=float,
        choices=(0.5, 1.0, 2.0),
        default=[1.0],
    )
    p.add_argument(
        "--limit",
        type=int,
        help="Capture only the first N tiles for a smoke test; never mark a partial run complete.",
    )
    p.add_argument("--upstream", type=Path)
    p.add_argument("--upstream-revision")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--predictions", type=Path)
    p.add_argument("--proposals-workspace", type=Path)
    p.add_argument("--auxiliary", nargs="*", default=[], metavar="NAME=PATH")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    if (a.tile_size is not None or a.stride is not None) and (
        a.action != "prepare" or a.model != "sam3"
    ):
        p.error("Custom native tile grid requires SAM3 prepare")
    if a.proposal_checkpoint is not None and a.action != "score":
        p.error("Proposal checkpoint requires score")
    a.expert_workspaces = {}
    for item in a.expert_workspace:
        name, sep, path = item.partition("=")
        if (
            not sep
            or not path
            or name not in (a.models or [])
            or name in a.expert_workspaces
            or a.action != "score"
        ):
            p.error(
                "--expert-workspace requires unique selected model=path for score"
            )
        a.expert_workspaces[name] = Path(path).resolve()
    if a.refine_sam3 and (
        a.action != "score" or "sam3" not in (a.models or [])
    ):
        p.error("--refine-sam3 requires SAM3 score")
    if a.action == "catalog":
        print(json.dumps(EXPERTS, indent=2))
        return
    if a.limit is not None and (
        a.action != "capture" or not 1 <= a.limit <= 4096
    ):
        p.error("--limit is for bounded capture only")
    if not 0 <= a.halo <= 256 or not 1 <= a.max_tiles <= 4096:
        raise ValueError("Invalid expert budget")
    for key in (
        "workspace",
        "dataset",
        "results",
        "output",
        "plan",
        "upstream",
        "checkpoint",
        "predictions",
        "baseline_report",
        "proposal_checkpoint",
    ):
        if getattr(a, key) is not None:
            setattr(a, key, getattr(a, key).resolve())
    aux = {}
    for entry in a.auxiliary:
        key, sep, value = entry.partition("=")
        if (
            not sep
            or key
            not in (
                "vae",
                "vmamba",
                "sam",
                "seg-head",
                "matching",
                "detector",
                "backbone",
            )
            or key in aux
            or not value
        ):
            p.error("Use unique --auxiliary NAME=PATH entries")
        aux[key] = Path(value).resolve()
        if not aux[key].is_file():
            p.error("Auxiliary weights not found")
    a.auxiliary = aux
    if a.action in ("prepare", "capture") and a.model is None:
        p.error("--model required")
    if a.action in ("prepare", "score") and a.plan is None:
        p.error("--plan required")
    if a.action == "score" and (
        not a.models or len(set(a.models)) != len(a.models)
    ):
        p.error("--models requires unique expert names")
    if a.action == "capture" and a.model == "roipoly" and a.scales != [1.0]:
        p.error("RoIPoly requires native-grid detector proposals")
    if len(set(a.scales)) != len(a.scales):
        p.error("Duplicate inference scale")
    if (
        a.action == "capture"
        and a.scales != [1.0]
        and EXPERTS[a.model]["mode"] != "direct"
    ):
        p.error("Scale ablation requires direct inference")
    if (
        a.action == "capture"
        and EXPERTS[a.model]["mode"] != "direct"
        and a.predictions is None
    ):
        p.error("--predictions required for externally executed expert")
    print(
        json.dumps(
            {"prepare": prepare, "capture": capture, "score": score}[a.action](
                a
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
