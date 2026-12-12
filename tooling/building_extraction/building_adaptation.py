"""Review-first local adaptation: inventory, data evidence, frozen training, validation.

No remote downloads or test prediction evaluation. Existing datasets and
weights are never modified. A plan is not a quality certification.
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
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import rasterio
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from imagery.store import file_sha256
from geospatial_vision.building_dataset import load_dataset, canonical_sha
from geospatial_vision.building_reference_review import review_template, verify_review
from geospatial_vision.building_study_cache import sealed, read_sealed
from geospatial_vision.building_urban_fusion import hole_mask
from geospatial_vision.building_identity_metrics import compact

SCHEMA = "building-adaptation-plan-1"
CODE_FILES = (
    "tooling/building_extraction/building_adaptation.py",
    "geospatial_vision/training/building_dino_training.py",
    "geospatial_vision/models/building_dino.py",
    "geospatial_vision/training/building_learning.py",
    "geospatial_vision/training/building_training.py",
    "geospatial_vision/training/building_topology_loss.py",
    "geospatial_vision/datasets/building_reference_review.py",
    "geospatial_vision/datasets/building_dataset.py",
    "geospatial_vision/training/building_robust_learning.py",
    "geospatial_vision/training/building_epoch_checkpoint.py",
)
SPLITS = ("train", "validation")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def code_identity():
    return canonical_sha({p: file_sha256(ROOT / p) for p in CODE_FILES})


def inventory(data):
    """Inspect local manifests only; no inference or downloading."""
    data = Path(data).resolve()
    manifests = sorted(
        set(data.glob("dataset.json"))
        | set(data.glob("*/dataset.json"))
        | set(data.glob("*/*/dataset.json"))
        | set(data.glob("*/*/*/dataset.json"))
    )
    if len(manifests) > 256:
        raise ValueError("Specify a narrower --data directory.")
    datasets = []
    for path in manifests:
        try:
            if path.stat().st_size > 2 * 1024**2:
                raise ValueError("Manifest too large.")
            d = json.loads(path.read_text(encoding="utf-8"))
            rows = d["samples"]
            if d["schema"] != "geofathom-building-dataset-1" or not isinstance(
                rows, list
            ):
                continue
            groups = defaultdict(set)
            for row in rows:
                if row["split"] == "train":
                    groups[row["region"]].add(row["group"])
            counts = Counter(row["split"] for row in rows)
            datasets.append(
                {
                    "path": str(path),
                    "fingerprint": d["fingerprint"],
                    "counts": dict(counts),
                    "training_groups": {k: len(v) for k, v in groups.items()},
                    "basic_training_support": counts["train"] >= 100
                    and len(groups) >= 2
                    and all(len(v) >= 12 for v in groups.values()),
                    "development_only": d.get("provenance", {}).get(
                        "development_only", False
                    ),
                    "source": d.get("provenance", {}).get("dataset"),
                    "bytes_verified": False,
                    "review_verified": False,
                }
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            datasets.append({"path": str(path), "error": str(exc)})
    backbones = []
    for path in sorted(data.glob("backbones/*/config.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            weights = path.parent / "model.safetensors"
            if (
                d.get("model_type") == "dinov3_vit"
                and d.get("hidden_size") == 384
                and d.get("patch_size") == 16
                and weights.is_file()
            ):
                backbones.append(
                    {
                        "path": str(path.parent),
                        "weights_bytes": weights.stat().st_size,
                        "bytes_verified": False,
                    }
                )
        except (OSError, ValueError):
            continue
    return {
        "schema": "adaptation-local-inventory-1",
        "datasets": datasets,
        "backbones": backbones,
        "open_cities_candidate_manifests": [
            str(p) for p in sorted(data.glob("open-cities/*/candidate.json"))
        ],
        "training_started": False,
        "downloads": False,
        "qualified": False,
    }


def chip_stats(row, *, tile_size=256):
    with (
        rasterio.open(row["paths"]["image"]) as src,
        rasterio.open(row["paths"]["labels"]) as lab,
        rasterio.open(row["paths"]["instances"]) as ins,
    ):
        image = src.read([1, 2, 3], masked=True)
        labels = lab.read(1, masked=True)
        ids = ins.read(1)
        valid = ~np.ma.getmaskarray(image).any(0) & ~np.ma.getmaskarray(labels)
        gsd = row.get("ground_sampling_distance_m")
        if src.crs and not src.transform.is_identity:
            from tooling.building_urban_audit import ground_sampling

            gx, gy = ground_sampling(src)
            area = gx * gy
        elif isinstance(gsd, (int, float)) and gsd > 0:
            area = float(gsd) ** 2
        else:
            area = None
        georef = bool(src.crs and not src.transform.is_identity)
    truth = compact(np.where(valid, ids, 0))
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    cut = set(np.unique(truth[edge]))
    counts = Counter()
    for j, w in enumerate(ndi.find_objects(truth), 1):
        if w is None:
            continue
        m = truth[w] == j
        counts["visible"] += 1
        if j in cut:
            continue
        counts["complete"] += 1
        if hole_mask(m).any():
            counts["courtyard"] += 1
        if area is not None and 15 <= m.sum() * area < 100:
            counts["small_15_100m2"] += 1
        if area is not None and m.sum() * area >= 500:
            counts["large_500m2"] += 1
    rgb = np.moveaxis(image.filled(0), 0, -1)
    finite = np.isfinite(rgb).all() and np.min(rgb) >= 0 and np.max(rgb) <= 255
    stats = {
        "id": row["id"],
        "region": row["region"],
        "group": row["group"],
        "split": row["split"],
        "shape": list(valid.shape),
        "known_pixels": int(valid.sum()),
        "unknown_pixels": int((~valid).sum()),
        "foreground_pixels": int((truth > 0).sum()),
        "background_pixels": int((valid & (truth == 0)).sum()),
        "georeferenced": georef,
        "pixel_area_m2": area,
        "objects": dict(counts),
        "eligible_for_existing_trainer": bool(
            valid.all() and finite and min(valid.shape) >= tile_size
        ),
    }
    return stats, np.asarray(rgb, np.uint8), truth, valid


def audit(dataset_path, destination, *, tile_size=256):
    """Generate numbered native-image review pairs, not synthetic approvals."""
    ds = load_dataset(dataset_path)
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    review = review_template(ds)
    rows = []
    totals = defaultdict(Counter)
    from geospatial_vision.building_object_competition import instance_edges

    lookup = {r["id"]: r for r in review["rows"]}
    for row in ds["samples"]:
        if row["split"] not in SPLITS:
            continue
        if "instances" not in row["paths"]:
            raise ValueError(
                "Missing independent instance reference: " + row["id"]
            )
        stats, rgb, ids, v = chip_stats(row, tile_size=tile_size)
        overlay = rgb.copy()
        overlay[instance_edges(ids)] = [255, 70, 35]
        overlay[~v] = [210, 50, 220]
        width, height = rgb.shape[1], rgb.shape[0]
        panel = Image.new("RGB", (width * 2, height + 36), (24, 24, 24))
        panel.paste(Image.fromarray(rgb), (0, 36))
        panel.paste(Image.fromarray(overlay), (width, 36))
        ImageDraw.Draw(panel).text(
            (8, 8), f'{row["id"]} | RGB / independent reference', fill="white"
        )
        name = f'{len(rows)+1:04d}.png'
        panel.save(dest / name)
        stats["review_image"] = name
        stats["review_image_sha256"] = file_sha256(dest / name)
        lookup[row["id"]]["review_image"] = name
        rows.append(stats)
        t = totals[row["split"]]
        t.update(stats["objects"])
        for k in (
            "known_pixels",
            "unknown_pixels",
            "foreground_pixels",
            "background_pixels",
        ):
            t[k] += stats[k]
        t["chips"] += 1
        t["trainer_eligible"] += int(stats["eligible_for_existing_trainer"])
    checks = {
        "all_training_chips_fully_observed": all(
            r["eligible_for_existing_trainer"] for r in rows
        ),
        "train_has_foreground_and_background": totals["train"][
            "foreground_pixels"
        ]
        > 0
        and totals["train"]["background_pixels"] > 0,
        "train_has_complete_courtyards": totals["train"]["courtyard"] > 0,
        "validation_has_complete_courtyards": totals["validation"]["courtyard"]
        > 0,
    }
    report = sealed(
        {
            "schema": "adaptation-data-audit-1",
            "dataset": ds["fingerprint"],
            "tile_size": tile_size,
            "rows": rows,
            "totals": {k: dict(v) for k, v in totals.items()},
            "checks": checks,
            "test_predictions_evaluated": False,
            "human_review_complete": False,
        }
    )
    write(dest / "audit.json", report)
    write(dest / "review.json", review)
    return report


def plan(
    dataset,
    backbone,
    review,
    audit_path,
    output,
    *,
    epochs=12,
    triage=None,
    allow_unreviewed=False,
):
    from geospatial_vision.building_dino import backbone_identity
    from geospatial_vision.building_dino_training import DinoOptions, audit_training_support

    ds = load_dataset(dataset)
    data_audit = read_sealed(audit_path)
    policy = None
    verified = None
    if triage is not None:
        if not allow_unreviewed or review is not None:
            raise ValueError(
                "Use explicit --allow-unreviewed for experimental noisy-label training only."
            )
        from geospatial_vision.building_robust_learning import triage_policy

        policy = triage_policy(
            ds, data_audit, json.loads(Path(triage).read_text(encoding="utf-8"))
        )
    else:
        if review is None or allow_unreviewed:
            raise ValueError(
                "Strict plan requires completed review; experimental plan requires triage."
            )
        verified = verify_review(
            ds, json.loads(Path(review).read_text(encoding="utf-8"))
        )
    if (
        data_audit["schema"] != "adaptation-data-audit-1"
        or data_audit["dataset"] != ds["fingerprint"]
        or not all(data_audit["checks"].values())
    ):
        raise ValueError(
            "Require matching fully observed audit with complete courtyard examples in train and validation."
        )
    if data_audit["tile_size"] != 256:
        raise ValueError("Audit must use the frozen 256px tile size.")
    rows = [r for r in ds["samples"] if r["split"] in SPLITS]
    if len(data_audit["rows"]) != len(rows) or {r["id"] for r in rows} != {
        r["id"] for r in data_audit["rows"]
    }:
        raise ValueError("Audit cohort differs.")
    # Audit values are rechecked from source bytes rather than trusting a
    # self-resealed input manifest.
    audited = []
    for row in rows:
        stats, _, _, _ = chip_stats(row)
        audited.append(stats)
        recorded = next(r for r in data_audit["rows"] if r["id"] == row["id"])
        if any(recorded.get(k) != v for k, v in stats.items()):
            raise ValueError("Audit data mismatch.")
    if (
        not all(r["eligible_for_existing_trainer"] for r in audited)
        or not all(
            any(
                r["objects"].get("courtyard", 0) > 0
                for r in audited
                if r["split"] == split
            )
            for split in SPLITS
        )
        or not all(
            sum(r[k] for r in audited if r["split"] == "train") > 0
            for k in ("foreground_pixels", "background_pixels")
        )
    ):
        raise ValueError(
            "Training evidence does not satisfy required observation and topology support."
        )
    if policy is not None and not any(
        r["split"] == "train"
        and r["objects"].get("courtyard", 0) > 0
        and policy["rows"][r["id"]]["topology"]
        for r in audited
    ):
        raise ValueError(
            "No complete courtyard in eligible topology-training chips."
        )
    options = {
        "device": "cuda",
        "precision": "bf16",
        "gpu_memory_mib": 12000,
        "tile_size": 256,
        "batch_size": 2,
        "accumulation": 4,
        "crops_per_chip": 2,
        "epochs": epochs,
        "cache_mb": 8192,
        "seed": 731,
        "patience": 5,
        "topology_weight": 0.1,
    }
    stages = [
        {
            "name": "decoder",
            "options": DinoOptions(
                **options, mode="decoder", learning_rate=0.0003
            ).model_dump(),
        },
        {
            "name": "lora",
            "options": DinoOptions(
                **options, mode="lora", rank=8, learning_rate=0.0001
            ).model_dump(),
        },
    ]
    groups = audit_training_support(
        ds, DinoOptions.model_validate(stages[0]["options"])
    )
    bytes_needed = sum(
        int(np.prod(r["shape"]))
        * (12 if policy is not None and r["split"] == "train" else 8)
        * 4
        for r in data_audit["rows"]
    )
    if bytes_needed > 8192 * 1024**2:
        raise ValueError("Training cache estimate exceeds 8 GiB budget.")
    result = sealed(
        {
            "schema": SCHEMA,
            "dataset": str(Path(dataset).resolve()),
            "dataset_fingerprint": ds["fingerprint"],
            "backbone": str(Path(backbone).resolve()),
            "backbone_identity": backbone_identity(backbone),
            "review": str(Path(review).resolve()) if review else None,
            "review_sha256": verified["sha256"] if verified else None,
            "triage": str(Path(triage).resolve()) if triage else None,
            "robust_policy": policy,
            "human_review_complete": verified is not None,
            "audit": str(Path(audit_path).resolve()),
            "audit_sha256": data_audit["sha256"],
            "code": code_identity(),
            "stages": stages,
            "training_groups": groups,
            "estimated_cache_bytes": bytes_needed,
            "test_used_for_selection": False,
            "qualified": False,
        }
    )
    write(output, result)
    return result


def completed_run(path, p, stage):
    from geospatial_vision.building_dino_training import check_warm_start

    identity = check_warm_start(
        path,
        p["backbone_identity"],
        p["dataset_fingerprint"],
        stage["options"]["tile_size"],
    )
    report = json.loads((path / "training.json").read_text(encoding="utf-8"))
    review_sha = (report.get("reference_review") or {}).get("sha256")
    policy_sha = (
        canonical_sha(p["robust_policy"]) if p.get("robust_policy") else None
    )
    if (
        report["parameters"] != stage["options"]
        or review_sha != p["review_sha256"]
        or report.get("robust_policy_sha256") != policy_sha
    ):
        raise ValueError(
            "Existing training run does not match the frozen stage."
        )
    return identity, report


def train(plan_path, output, *, authorized=False, stage_name="decoder"):
    if not authorized:
        raise ValueError("Training requires explicit authorization.")
    p = read_sealed(plan_path)
    from geospatial_vision.building_dino import backbone_identity
    from geospatial_vision.building_dino_training import train_dino

    if (
        p["schema"] != SCHEMA
        or p["code"] != code_identity()
        or p["backbone_identity"] != backbone_identity(p["backbone"])
    ):
        raise ValueError("Frozen training plan changed.")
    ds = load_dataset(p["dataset"])
    audit_receipt = read_sealed(p["audit"])
    policy = p.get("robust_policy")
    if policy is not None:
        from geospatial_vision.building_robust_learning import triage_policy

        if (
            triage_policy(
                ds,
                audit_receipt,
                json.loads(Path(p["triage"]).read_text(encoding="utf-8")),
            )
            != policy
        ):
            raise ValueError("Triage policy changed.")
    else:
        review = verify_review(
            ds, json.loads(Path(p["review"]).read_text(encoding="utf-8"))
        )
        if review["sha256"] != p["review_sha256"]:
            raise ValueError("Review changed.")
    if (
        ds["fingerprint"] != p["dataset_fingerprint"]
        or audit_receipt["sha256"] != p["audit_sha256"]
    ):
        raise ValueError("Frozen data or review changed.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index = 0 if stage_name == "decoder" else 1
    stage = p["stages"][index]
    path = output / stage["name"]
    warm = None
    warm_identity = None
    if index:
        warm = output / "decoder"
        warm_identity, previous = completed_run(warm, p, p["stages"][0])
        if not previous["validation_improved"]:
            raise ValueError(
                "Decoder did not improve validation loss; inspect before LoRA."
            )
    if path.exists():
        _, report = completed_run(path, p, stage)
        if report.get("warm_start") != warm_identity:
            raise ValueError("Existing run warm start differs.")
    else:
        report = train_dino(
            p["dataset"],
            p["backbone"],
            path,
            stage["options"],
            warm_start=warm,
            reference_review=p["review"],
            robust_policy=policy,
            resume_dir=output / (stage["name"] + "-checkpoints"),
            resume_identity=p["sha256"],
            progress=lambda message: print(message, flush=True),
        )
    return {
        "stage": stage_name,
        "output": str(path),
        "best_epoch": report["best_epoch"],
        "validation_improved": report["validation_improved"],
        "onnx_parity": report["onnx_parity"],
        "qualified": False,
        "human_review_complete": p["human_review_complete"],
        "test_evaluated": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("inventory", "audit", "plan", "train")
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    for name in ("dataset", "backbone", "review", "audit", "output", "plan"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--triage", type=Path)
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument(
        "--stage", choices=("decoder", "lora"), default="decoder"
    )
    parser.add_argument("--authorized", action="store_true")
    a = parser.parse_args()
    if a.action == "inventory":
        result = inventory(a.data)
        if a.output:
            write(a.output, result)
    elif a.action == "audit":
        result = audit(a.dataset, a.output)
        result = {k: v for k, v in result.items() if k != "rows"}
        result["review"] = str(a.output / "review.json")
    elif a.action == "plan":
        result = plan(
            a.dataset,
            a.backbone,
            a.review,
            a.audit,
            a.output,
            epochs=a.epochs,
            triage=a.triage,
            allow_unreviewed=a.allow_unreviewed,
        )
        if result.get("robust_policy"):
            result = {
                **result,
                "robust_policy": {
                    k: v
                    for k, v in result["robust_policy"].items()
                    if k != "rows"
                },
                "policy_counts": dict(
                    Counter(
                        str(v["weight"])
                        for v in result["robust_policy"]["rows"].values()
                    )
                ),
            }
    else:
        result = train(
            a.plan, a.output, authorized=a.authorized, stage_name=a.stage
        )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
