"""Frozen geographic validation and development-only reconstruction sweeps."""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform

from imagery.store import file_sha256
from .building_dataset import canonical_sha
from .building_study_cache import sealed
from .building_holdout import source_audit

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "geospatial_vision/pipelines/building_upgrade_geometry.py",
    "geospatial_vision/inference/building_upgrade_stream.py",
    "geospatial_vision/evaluation/building_risk_model.py",
    "geospatial_vision/evaluation/building_upgrade_validation.py",
    "geospatial_vision/reconstruction/building_stream_instances.py",
    "geospatial_vision/inference/building_stream.py",
    "tooling/building_extraction/building_urban_deep.py",
    "tooling/building_extraction/building_external_predict.py",
    "tooling/building_extraction/building_sam_worker.py",
    "tooling/building_extraction/building_urban_upgrade.py",
)


def _sample_inventory(dataset):
    rows = []
    for r in dataset["samples"]:
        if r["split"] != "test":
            continue
        image = r["paths"]["image"]
        sidecars = {
            suffix: file_sha256(Path(str(image) + suffix))
            for suffix in (".msk", ".ovr", ".aux.xml")
            if Path(str(image) + suffix).is_file()
        }
        rows.append(
            {
                "id": r["id"],
                "image_sha256": r["image_sha256"],
                "region": r["region"],
                "group": r["group"],
                "sidecars": sidecars,
            }
        )
    return rows


def implementation_hash():
    from tooling.building_urban_upgrade import INFERENCE_FILES, EVALUATION_FILES

    files = set(FILES) | set(INFERENCE_FILES) | set(EVALUATION_FILES)
    files.update(
        (
            "geospatial_vision/datasets/building_reference_review.py",
            "geospatial_vision/training/building_topology_loss.py",
            "geospatial_vision/training/building_dino_training.py",
            "tooling/building_extraction/building_reference_review.py",
            "geospatial_vision/evaluation/building_accuracy.py",
            "geospatial_vision/models/building_candidate_pool.py",
            "geospatial_vision/evaluation/building_candidate_quality.py",
            "tooling/building_extraction/building_candidate_study.py",
            "tooling/building_extraction/building_raw_candidate_adapter.py",
            "tooling/building_extraction/building_raw_sam_worker.py",
        )
    )
    return canonical_sha({p: file_sha256(ROOT / p) for p in sorted(files)})


def geographic_isolation(development, holdout, *, minimum_gap_m=1000.0):
    """Check all development splits, hashes and real footprints, not region names alone."""
    if minimum_gap_m < 0:
        raise ValueError("Negative geographic separation.")
    dev = development["samples"]
    test = [r for r in holdout["samples"] if r["split"] == "test"]
    if len({r["region"] for r in test}) < 2:
        raise ValueError(
            "Independent validation requires at least two held-out geographic regions."
        )
    for key in ("region", "group"):
        if {r[key] for r in dev} & {r[key] for r in test}:
            raise ValueError(
                "Geographic holdout repeats a development " + key + "."
            )
    digest = lambda rows: {
        r[k]
        for r in rows
        for k in ("image_sha256", "source_image_sha256")
        if r.get(k)
    }
    if digest(dev) & digest(test):
        raise ValueError("Independent holdout repeats source imagery.")
    projection = Transformer.from_crs(
        "EPSG:4326", "EPSG:6933", always_xy=True
    ).transform

    def footprint(row):
        with rasterio.open(row["paths"]["image"]) as src:
            if not src.crs:
                raise ValueError("Independent source has no CRS.")
            bounds = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds, densify_pts=21
            )
        return transform(projection, box(*bounds))

    development_boxes = [footprint(r) for r in dev]
    nearest = float("inf")
    for row in test:
        candidate = footprint(row)
        gap = min(candidate.distance(b) for b in development_boxes)
        if gap <= minimum_gap_m:
            raise ValueError(
                "Held-out geography overlaps or lies inside the development exclusion buffer."
            )
        nearest = min(nearest, gap)
    return {
        "passed": True,
        "test_regions": sorted({r["region"] for r in test}),
        "all_development_splits_checked": True,
        "minimum_gap_m": minimum_gap_m,
        "nearest_projected_gap_m": nearest,
        "distance_crs": "EPSG:6933",
        "limitation": "Projected footprint buffer is an engineering exclusion check, not survey distance.",
    }


def freeze_independent(
    development, holdout, models, settings, policy, *, router=None, audit=None
):
    isolation = geographic_isolation(development, holdout)
    provenance = source_audit(holdout, audit)
    if (
        provenance["status"]
        != "operator_reviewed_disjoint_not_independently_verified"
    ):
        raise ValueError(
            "Independent validation requires explicit acquisition, label and training-overlap review."
        )
    if router is not None:
        from .building_risk_model import validate_router

        validate_router(router)
        if set(router["training_regions"]) & set(isolation["test_regions"]):
            raise ValueError("Router training overlaps a held-out region.")
    if set(models) != {"unibuild", "pix2poly", "sampolybuild"}:
        raise ValueError("Freeze all three model identities.")
    return sealed(
        {
            "schema": "building-upgraded-independent-1",
            "implementation_sha256": implementation_hash(),
            "development_fingerprint": development["fingerprint"],
            "dataset_fingerprint": holdout["fingerprint"],
            "samples": _sample_inventory(holdout),
            "models": models,
            "settings": settings,
            "policy": policy,
            "router": router,
            "geographic_isolation": isolation,
            "source_audit": provenance,
            "test_used_for_selection": False,
            "promotion_allowed": False,
        }
    )


def check_protocol(protocol, dataset):
    if (
        protocol.get("schema") != "building-upgraded-independent-1"
        or protocol.get("sha256")
        != canonical_sha({k: v for k, v in protocol.items() if k != "sha256"})
        or protocol.get("implementation_sha256") != implementation_hash()
        or protocol.get("dataset_fingerprint") != dataset["fingerprint"]
        or protocol.get("test_used_for_selection") is not False
    ):
        raise ValueError(
            "Independent protocol changed; test data cannot be used to retune this evaluation."
        )
    expected = _sample_inventory(dataset)
    if protocol["samples"] != expected:
        raise ValueError("Independent sample inventory changed.")
    return protocol


def select_development_policy(rows, policies):
    """Nested region-held-out policy selection from already measured candidate scores."""
    if (
        not rows
        or len({r["region"] for r in rows}) < 3
        or any(r.get("split") != "validation" for r in rows)
    ):
        raise ValueError(
            "Threshold selection needs three development regions; test rows are forbidden."
        )
    names = sorted(policies)
    regions = sorted({r["region"] for r in rows})

    def mean_score(name, selected):
        return float(
            np.mean(
                [
                    np.mean(
                        [
                            r["scores"][name]
                            for r in selected
                            if r["region"] == g
                        ]
                    )
                    for g in sorted({r["region"] for r in selected})
                ]
            )
        )

    for row in rows:
        if (
            set(row["scores"]) != set(names)
            or not np.isfinite(list(row["scores"].values())).all()
        ):
            raise ValueError("Threshold experiment coverage is incomplete.")
    folds = []
    for region in regions:
        training = [r for r in rows if r["region"] != region]
        test = [r for r in rows if r["region"] == region]
        choice = min(names, key=lambda n: (-mean_score(n, training), n))
        folds.append(
            {
                "region": region,
                "policy": choice,
                "held_out_score": mean_score(choice, test),
            }
        )
    selected = min(names, key=lambda n: (-mean_score(n, rows), n))
    return sealed(
        {
            "schema": "building-development-policy-selection-1",
            "policies": policies,
            "selected_name": selected,
            "selected_policy": policies[selected],
            "folds": folds,
            "held_out_region_macro_score": float(
                np.mean([f["held_out_score"] for f in folds])
            ),
            "development_region_scores": {
                n: mean_score(n, rows) for n in names
            },
            "test_used_for_selection": False,
            "independent_qualification": False,
            "rows_sha256": canonical_sha(rows),
        }
    )


def acceptance_report(evaluation, probes, *, independent=None):
    """Expose missing hardware/geographic evidence instead of manufacturing a pass."""
    hardware = {
        n: bool(
            p.get("cuda_events", 0) > 0
            and p.get("device_type") == "cuda"
            and p.get("checkpoint_loading") == "weights_only"
            and p.get("model") == evaluation.get("models", {}).get(n)
            and p.get("source_image_sha256")
            in evaluation.get("source_images", {}).values()
        )
        for n, p in probes.items()
    }
    checks = {
        "three_models_hardware_observed": set(hardware)
        == {"unibuild", "pix2poly", "sampolybuild"}
        and all(hardware.values()),
        "real_validation_measured": evaluation.get("qualification")
        == "validation_only"
        and evaluation.get("samples", 0) > 0,
        "independent_regions_evaluated": bool(
            independent
            and independent.get("schema") == "building-independent-result-1"
            and independent.get("test_evaluated")
            and independent.get("test_used_for_selection") is False
            and independent.get("geographic_isolation", {}).get("passed")
            and len(independent.get("regions", [])) >= 2
            and independent.get("source_audit", {}).get("status")
            == "operator_reviewed_disjoint_not_independently_verified"
            and independent.get("models") == evaluation.get("models")
            and independent.get("records")
        ),
    }
    if "samples" in evaluation:
        checks["full48_measured"] = (
            evaluation.get("scope") == "full" and evaluation["samples"] == 48
        )
    return sealed(
        {
            "schema": "building-upgrade-evidence-1",
            "checks": checks,
            "complete_evidence": all(checks.values()),
            "hardware": hardware,
            "validation_report_sha256": evaluation.get("sha256"),
            "independent_report_sha256": independent.get("sha256")
            if independent
            else None,
            "model_promoted": False,
            "missing": [k for k, v in checks.items() if not v],
        }
    )
