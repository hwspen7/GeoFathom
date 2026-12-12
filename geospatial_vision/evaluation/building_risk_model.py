"""Region-held-out object failure prediction for budgeted second-pass routing."""

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

from .building_dataset import canonical_sha
from .building_identity_risk import FEATURES
from .building_study_cache import sealed


def descriptors(
    ids,
    probability,
    valid,
    gsd,
    others,
    *,
    origin=(0, 0),
    scene_shape=None,
    other_counts=None,
):
    """Prediction-only descriptors shared by fitting, chip and disk routing."""
    if (
        len(others) != 5
        or ids.shape != valid.shape
        or probability.shape != valid.shape
        or valid.dtype != np.bool_
        or any(a.shape != ids.shape for a in others)
        or np.any(ids < 0)
        or np.any(ids[~valid])
        or not np.isfinite(probability[valid]).all()
    ):
        raise ValueError("Invalid structural routing inputs.")
    shape = scene_shape or valid.shape
    y0, x0 = origin
    crop = np.zeros(valid.shape, bool)
    if y0 == 0:
        crop[0] = True
    if x0 == 0:
        crop[:, 0] = True
    if y0 + valid.shape[0] == shape[0]:
        crop[-1] = True
    if x0 + valid.shape[1] == shape[1]:
        crop[:, -1] = True
    unknown = valid & ndi.binary_dilation(~valid)
    known = None not in gsd
    counts = np.bincount(ids.ravel())
    agreements = []
    for index, other in enumerate(others):
        totals = (
            np.bincount(other.ravel())
            if other_counts is None
            else other_counts[index]
        )
        agreement = np.zeros(len(counts), float)
        joint = (ids > 0) & (other > 0)
        pairs, n = np.unique(
            np.column_stack((ids[joint], other[joint])),
            axis=0,
            return_counts=True,
        )
        if len(pairs):
            a, b = pairs.T
            np.maximum.at(agreement, a, n / (counts[a] + totals[b] - n))
        agreements.append(agreement)
    result = []
    for j, window in enumerate(ndi.find_objects(ids), 1):
        if window is None:
            continue
        w = tuple(
            slice(max(0, s.start - 2), min(n, s.stop + 2))
            for s, n in zip(window, ids.shape)
        )
        mask = ids[w] == j
        edge = mask & ~ndi.binary_erosion(mask)
        ring = ndi.binary_dilation(mask, iterations=2) & ~mask & valid[w]
        p = probability[w]
        values = p[mask]
        size = int(mask.sum())
        features = [
            float(values.mean()),
            float(values.std()),
            float(np.log1p(size)),
            float(size / np.prod([s.stop - s.start for s in window])),
            float(p[edge].mean()),
            float(p[ring].mean()) if ring.any() else float(values.mean()),
            *[float(a[j]) for a in agreements],
            float(np.log1p(size * gsd[0] * gsd[1])) if known else 0.0,
            float(known),
            float(edge.sum() / np.sqrt(size)),
            float((edge & crop[w]).sum() / max(1, edge.sum())),
            float((edge & unknown[w]).sum() / max(1, edge.sum())),
        ]
        result.append({"instance_id": j, "features": features})
    return result


def _fit(x, y, groups, regularization):
    from sklearn.linear_model import LogisticRegression

    _, inverse, counts = np.unique(
        groups, return_inverse=True, return_counts=True
    )
    weights = 1 / counts[inverse]
    weights /= weights.mean()
    mean = np.average(x, axis=0, weights=weights)
    std = np.maximum(
        np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)), 0.01
    )
    model = LogisticRegression(C=regularization, max_iter=1500).fit(
        (x - mean) / std, y, sample_weight=weights
    )
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "minimum": x.min(0).tolist(),
        "maximum": x.max(0).tolist(),
    }


def probability(model, x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Routing feature schema mismatch.")
    mean, std = np.asarray(model["mean"]), np.asarray(model["std"])
    return expit(
        ((x - mean) / std) @ np.asarray(model["coef"]) + model["intercept"]
    )


def fit_failure_model(rows, *, development_fingerprint, regularization=1.0):
    """Fit failure probability; hold each region out before any quality claim."""
    from sklearn.metrics import roc_auc_score

    if not rows or any(
        r.get("split") not in ("train", "validation") for r in rows
    ):
        raise ValueError(
            "Router fitting requires development rows; test labels are forbidden."
        )
    x = np.asarray([r["features"] for r in rows], float)
    y = 1 - np.asarray([r["correct75"] for r in rows], int)
    groups = np.asarray([r["group"] for r in rows])
    if (
        x.shape != (len(rows), len(FEATURES))
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
        or len(set(groups)) < 4
        or len(set(y)) < 2
    ):
        raise ValueError(
            "Router needs four regions, finite structural features and both outcomes."
        )
    predictions = np.zeros(len(rows))
    priors = np.zeros(len(rows))
    folds = []
    for g in sorted(set(groups)):
        test = groups == g
        train = ~test
        if len(set(y[train])) != 2:
            raise ValueError(
                "An outer routing fold has only one outcome class."
            )
        model = _fit(x[train], y[train], groups[train], regularization)
        predictions[test] = probability(model, x[test])
        priors[test] = np.mean(
            [y[train & (groups == h)].mean() for h in set(groups[train])]
        )
        folds.append(
            {
                "region": str(g),
                "objects": int(test.sum()),
                "brier": float(np.square(predictions[test] - y[test]).mean()),
            }
        )
    macro = lambda p: float(
        np.mean(
            [
                np.square(p[groups == g] - y[groups == g]).mean()
                for g in set(groups)
            ]
        )
    )
    brier, baseline = macro(predictions), macro(priors)
    # A learned model that loses to a region-balanced prior is not activated.
    supported = brier < baseline and roc_auc_score(y, predictions) > 0.5
    return sealed(
        {
            "schema": "building-failure-router-1",
            "features": list(FEATURES),
            "target": "one-to-one object IoU below 0.75",
            "development_fingerprint": development_fingerprint,
            "training_regions": sorted(map(str, set(groups))),
            "objects": len(rows),
            "regularization": regularization,
            "folds": folds,
            "oof_brier": brier,
            "oof_prior_brier": baseline,
            "oof_auc": float(roc_auc_score(y, predictions)),
            "development_supported": bool(supported),
            "model": _fit(x, y, groups, regularization),
            "test_used_for_fitting": False,
            "independently_calibrated": False,
            "training_rows_sha256": canonical_sha(rows),
        }
    )


def validate_router(router):
    if (
        router.get("sha256")
        != canonical_sha({k: v for k, v in router.items() if k != "sha256"})
        or router.get("schema") != "building-failure-router-1"
        or router.get("features") != list(FEATURES)
        or router.get("test_used_for_fitting") is not False
    ):
        raise ValueError("Invalid learned risk router.")
    probability(router["model"], np.zeros((1, len(FEATURES))))
    return router


def rank_objects(rows, router):
    validate_router(router)
    if not rows:
        return []
    x = np.asarray([r["features"] for r in rows], float)
    predicted = probability(router["model"], x)
    model = router["model"]
    spread = np.maximum(
        np.asarray(model["maximum"]) - np.asarray(model["minimum"]), 0.01
    )
    outside = np.mean(
        (x < np.asarray(model["minimum"]) - 0.25 * spread)
        | (x > np.asarray(model["maximum"]) + 0.25 * spread),
        axis=1,
    )
    return [
        {
            "instance_id": row["instance_id"],
            "failure_probability": float(p),
            "in_distribution": bool(ood <= 0.125),
            "usable": bool(ood <= 0.125 and router["development_supported"]),
            "independently_calibrated": False,
        }
        for row, p, ood in zip(rows, predicted, outside)
    ]
