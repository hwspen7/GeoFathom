"""Geographically cross-validated candidate IoU75 quality model.

Fit only on development data. No automatic promotion; reject unsupported
models and fall back to an explicitly uncalibrated evidence score on shift.
"""

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from .building_candidate_pool import FEATURES
from .building_study_cache import sealed


def _fit(x, y, w):
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 0.05)
    z = np.column_stack((np.ones(len(x)), (x - mu) / sd))

    def loss(b):
        a = z @ b
        return float(
            np.sum(w * (np.logaddexp(0, a) - y * a)) + 0.01 * np.sum(b[1:] ** 2)
        )

    fit = minimize(loss, np.zeros(z.shape[1]), method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Quality fit failed.")
    return mu, sd, fit.x


def fit_quality(rows):
    if any(r["split"] not in ("train", "validation") for r in rows):
        raise ValueError("Test data forbidden in quality fitting.")
    groups = np.array([r["region"] for r in rows])
    x = np.asarray([r["features"] for r in rows], float)
    y = np.asarray([r["correct75"] for r in rows], float)
    unique = np.unique(groups)
    if (
        len(unique) < 4
        or len(rows) < 200
        or x.shape != (len(rows), len(FEATURES))
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError(
            "Require at least 200 candidates across four geographic regions."
        )

    def weights(g):
        _, inverse, counts = np.unique(
            g, return_inverse=True, return_counts=True
        )
        w = 1.0 / counts[inverse]
        return w / w.sum()

    oof = np.zeros(len(y))
    prior = np.zeros(len(y))
    for g in unique:
        train = groups != g
        test = ~train
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            raise ValueError("Each geographic fold requires both classes.")
        w = weights(groups[train])
        mu, sd, b = _fit(x[train], y[train], w)
        oof[test] = expit(b[0] + ((x[test] - mu) / sd) @ b[1:])
        prior[test] = np.dot(w, y[train])
    w = weights(groups)
    brier = float(np.dot(w, (oof - y) ** 2))
    base = float(np.dot(w, (prior - y) ** 2))
    mu, sd, b = _fit(x, y, w)
    return sealed(
        {
            "schema": "candidate-quality-1",
            "features": list(FEATURES),
            "mean": mu.tolist(),
            "scale": sd.tolist(),
            "coefficients": b.tolist(),
            "regions": unique.tolist(),
            "rows": len(rows),
            "oof_brier": brier,
            "oof_prior_brier": base,
            "development_supported": brier < base,
            "test_used_for_fitting": False,
            "qualified": False,
        }
    )


def predict_quality(model, x, fallback):
    if (
        model["schema"] != "candidate-quality-1"
        or model["features"] != list(FEATURES)
        or not model["development_supported"]
    ):
        raise ValueError("Unsupported candidate quality model.")
    mu = np.asarray(model["mean"])
    sd = np.asarray(model["scale"])
    b = np.asarray(model["coefficients"])
    if (
        mu.shape != (len(FEATURES),)
        or sd.shape != mu.shape
        or b.shape != (len(FEATURES) + 1,)
        or not np.isfinite(np.r_[mu, sd, b]).all()
        or np.any(sd <= 0)
    ):
        raise ValueError("Invalid quality parameters.")
    z = (x - mu) / sd
    return np.where((np.abs(z) > 6).any(1), fallback, expit(b[0] + z @ b[1:]))
