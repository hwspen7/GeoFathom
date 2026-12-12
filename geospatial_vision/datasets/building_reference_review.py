"""Explicit human review gate. No model-derived shift can approve a dataset."""

import numpy as np
from .building_study_cache import sealed


def control_points(points, *, maximum_rmse_px=1.0):
    """Translation estimated on manually surveyed ties, tested on separate ties."""
    if len(points) < 6 or not 0 < maximum_rmse_px <= 2:
        raise ValueError("At least six independent control points required.")
    if any(
        p.get("role") not in ("fit", "check")
        or p.get("source") not in ("survey", "independent_orthophoto")
        for p in points
    ):
        raise ValueError(
            "Control points must use independent evidence, not model predictions."
        )
    a = np.asarray([p["image_xy"] for p in points], float)
    b = np.asarray([p["reference_xy"] for p in points], float)
    if (
        a.shape != (len(points), 2)
        or b.shape != a.shape
        or not np.isfinite([a, b]).all()
        or len(np.unique(a, axis=0)) != len(a)
        or len(np.unique(b, axis=0)) != len(b)
    ):
        raise ValueError("Invalid or duplicated control points.")
    fit = np.array([p["role"] == "fit" for p in points])
    if (
        fit.sum() < 3
        or (~fit).sum() < 3
        or np.linalg.matrix_rank(a[fit] - a[fit].mean(0)) < 2
        or np.linalg.matrix_rank(a[~fit] - a[~fit].mean(0)) < 2
    ):
        raise ValueError("Both control groups require three noncollinear ties.")
    delta = np.median((b - a)[fit], axis=0)
    residual = np.linalg.norm((b - a)[~fit] - delta, axis=1)
    rmse = float(np.sqrt(np.mean(residual**2)))
    return {
        "translation_xy_pixels": delta.tolist(),
        "held_out_rmse_px": rmse,
        "held_out_max_px": float(residual.max()),
        "passed": rmse <= maximum_rmse_px
        and residual.max() <= 2 * maximum_rmse_px,
        "applied_to_predictions": False,
        "source_independence_operator_attested": True,
    }


def review_template(dataset):
    rows = []
    for r in dataset["samples"]:
        if r["split"] not in ("train", "validation"):
            continue
        rows.append(
            {
                "id": r["id"],
                "image_sha256": r["image_sha256"],
                "labels_sha256": r["labels_sha256"],
                "instances_sha256": r.get("instances_sha256"),
                "reviewer": "",
                "review_date": "",
                "imagery_acquisition": "",
                "reference_acquisition": "",
                "evidence": "",
                "temporal_consistency": False,
                "roofprint_consistency": False,
                "georeferencing_reviewed": False,
                "complete_labels_reviewed": False,
            }
        )
    return {
        "schema": "building-reference-review-1",
        "dataset": dataset["fingerprint"],
        "rows": rows,
    }


def verify_review(dataset, review):
    expected = review_template(dataset)
    if (
        review.get("schema") != expected["schema"]
        or review.get("dataset") != expected["dataset"]
    ):
        raise ValueError("Review does not bind frozen dataset.")
    entries = review.get("rows", [])
    lookup = {r["id"]: r for r in entries}
    if len(lookup) != len(entries) or set(lookup) != {
        r["id"] for r in expected["rows"]
    }:
        raise ValueError(
            "Review must cover every train and validation scene, without test data."
        )
    for row in expected["rows"]:
        r = lookup[row["id"]]
        if any(
            r.get(k) != row[k] or not row[k]
            for k in ("image_sha256", "labels_sha256", "instances_sha256")
        ):
            raise ValueError("Review source hashes differ.")
        if any(
            not isinstance(r.get(k), str) or not r[k].strip()
            for k in (
                "reviewer",
                "review_date",
                "imagery_acquisition",
                "reference_acquisition",
                "evidence",
            )
        ):
            raise ValueError("Missing human review provenance.")
        if any(
            r.get(k) is not True
            for k in (
                "temporal_consistency",
                "roofprint_consistency",
                "georeferencing_reviewed",
                "complete_labels_reviewed",
            )
        ):
            raise ValueError(
                "Unreviewed or rejected training scene: " + row["id"]
            )
    return sealed(
        {
            "schema": "building-reference-review-receipt-1",
            "dataset": dataset["fingerprint"],
            "review": review,
            "operator_attested": True,
            "independently_verified": False,
            "test_used": False,
        }
    )
