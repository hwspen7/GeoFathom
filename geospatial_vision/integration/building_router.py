"""Conservative, label-free scene features and grouped validation-only routing."""

import numpy as np

FEATURES = (
    "brightness",
    "contrast",
    "chroma",
    "horizontal_gradient",
    "vertical_gradient",
)
MIN_GROUPS = 4
MARGIN = 0.02


def image_features(rgb, valid):
    rgb = np.asarray(rgb)
    valid = np.asarray(valid)
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or valid.shape != rgb.shape[:2]
        or valid.dtype != np.bool_
        or not valid.any()
    ):
        raise ValueError("Router requires observed uint8 RGB pixels.")
    gray = rgb.astype(np.float32).mean(axis=2) / 255

    def gradient(axis):
        delta = np.abs(np.diff(gray, axis=axis))
        pair = (
            (valid[:, 1:] & valid[:, :-1])
            if axis == 1
            else (valid[1:] & valid[:-1])
        )
        return float(delta[pair].mean()) if pair.any() else 0.0

    return [
        float(gray[valid].mean()),
        float(gray[valid].std()),
        float(
            (
                (rgb.max(axis=2)[valid].astype(float) - rgb.min(axis=2)[valid])
                / 255
            ).mean()
        ),
        gradient(1),
        gradient(0),
    ]


def _fit(x, y, groups):
    # Equal source-group weight; fixed ridge coefficient, no test tuning.
    _, inverse, counts = np.unique(
        groups, return_inverse=True, return_counts=True
    )
    weight = 1 / counts[inverse]
    weight /= weight.sum()
    mean = np.average(x, axis=0, weights=weight)
    scale = np.maximum(
        np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weight)), 0.01
    )
    z = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    regularizer = np.diag([0.0] + [0.1] * x.shape[1])
    beta = np.linalg.solve(
        z.T @ (weight[:, None] * z) + regularizer, z.T @ (weight * y)
    )
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "beta": beta.tolist(),
        "minimum": x.min(axis=0).tolist(),
        "maximum": x.max(axis=0).tolist(),
    }


def decide(profile, features):
    x = np.asarray(features, float)
    if x.shape != (len(FEATURES),) or not np.isfinite(x).all():
        raise ValueError("Invalid router feature vector.")
    low = np.asarray(profile["minimum"])
    high = np.asarray(profile["maximum"])
    if np.any(x < low - 1e-8) or np.any(x > high + 1e-8):
        return {
            "mode": "precision",
            "reason": "outside_validation_feature_range",
            "estimated_gain": None,
        }
    z = np.r_[
        1.0, (x - np.asarray(profile["mean"])) / np.asarray(profile["scale"])
    ]
    gain = float(z @ np.asarray(profile["beta"]))
    return {
        "mode": "fast" if gain > MARGIN else "precision",
        "reason": "predicted_validation_gain"
        if gain > MARGIN
        else "conservative_default",
        "estimated_gain": gain,
    }


def crossfit_router(rows):
    """Fit Fast-minus-Precision balanced score using validation scenes only.

    Leave an entire region out when at least three regions exist; otherwise
    leave a source group out. No holdout access or automatic model deployment.
    """
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Router training must use only validation rows.")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate router samples.")
    groups = np.array([r["group"] for r in rows])
    regions = np.array([r["region"] for r in rows])
    if any(len(set(regions[groups == g])) != 1 for g in set(groups)):
        raise ValueError("A router source group cannot span regions.")
    x = np.asarray([r["features"] for r in rows], float)
    fast = np.asarray([r["fast_score"] for r in rows], float)
    precision = np.asarray([r["precision_score"] for r in rows], float)
    if (
        x.shape != (len(rows), len(FEATURES))
        or not np.isfinite(x).all()
        or not np.isfinite(fast).all()
        or not np.isfinite(precision).all()
        or np.any((fast < 0) | (fast > 1) | (precision < 0) | (precision > 1))
    ):
        raise ValueError("Invalid validation router evidence.")
    if len(set(groups)) < MIN_GROUPS:
        return {
            "evaluated": False,
            "reason": "Need at least four validation source groups.",
            "qualified": False,
        }
    fold_key = regions if len(set(regions)) >= 3 else groups
    chosen = np.zeros(len(rows), bool)
    decisions = []
    for key in sorted(set(fold_key)):
        train = fold_key != key
        test = ~train
        if len(set(groups[train])) < 2:
            return {
                "evaluated": False,
                "reason": "Insufficient training groups in a fold.",
                "qualified": False,
            }
        profile = _fit(x[train], (fast - precision)[train], groups[train])
        for i in np.flatnonzero(test):
            d = decide(profile, x[i])
            chosen[i] = d["mode"] == "fast"
            decisions.append(
                {"sample_id": rows[i]["sample_id"], "fold": str(key), **d}
            )
    selected = np.where(chosen, fast, precision)

    def macro(values):
        return float(
            np.mean([values[groups == g].mean() for g in sorted(set(groups))])
        )

    return {
        "evaluated": True,
        "qualified": False,
        "features": list(FEATURES),
        "fold_type": "region" if fold_key is regions else "source_group",
        "groups": len(set(groups)),
        "samples": len(rows),
        "fast_selected": int(chosen.sum()),
        "group_macro_selected_score": macro(selected),
        "group_macro_precision_score": macro(precision),
        "group_macro_fast_score": macro(fast),
        "group_macro_oracle_score": macro(np.maximum(fast, precision)),
        "decisions": decisions,
        "profile": _fit(x, fast - precision, groups),
        "margin": MARGIN,
        "scope": "Validation-only experiment, not independently qualified or deployed.",
    }


STRUCTURE_FEATURES = FEATURES + (
    "dark_fraction",
    "bright_fraction",
    "gradient_4px",
    "gradient_8px",
    "local_block_contrast",
    "gradient_anisotropy",
)
ROUTER_MIN_GROUPS = 20
ROUTER_MIN_REGIONS = 3


def structure_features(rgb, valid):
    base = image_features(rgb, valid)
    gray = rgb.astype(np.float32).mean(axis=2) / 255

    def lag_gradient(lag):
        values = []
        for axis in (0, 1):
            if gray.shape[axis] <= lag:
                continue
            a, b = (
                (gray[lag:], gray[:-lag])
                if axis == 0
                else (gray[:, lag:], gray[:, :-lag])
            )
            va, vb = (
                (valid[lag:], valid[:-lag])
                if axis == 0
                else (valid[:, lag:], valid[:, :-lag])
            )
            if (va & vb).any():
                values.append(float(np.abs(a - b)[va & vb].mean()))
        return float(np.mean(values)) if values else 0.0

    # Local observed blocks, no imputed or unknown pixels.
    local = []
    for y in range(0, gray.shape[0], 16):
        for x in range(0, gray.shape[1], 16):
            v = valid[y : y + 16, x : x + 16]
            if v.sum() >= 8:
                local.append(float(gray[y : y + 16, x : x + 16][v].std()))
    return base + [
        float((gray[valid] < 0.2).mean()),
        float((gray[valid] > 0.8).mean()),
        lag_gradient(4),
        lag_gradient(8),
        float(np.mean(local)) if local else 0.0,
        abs(base[3] - base[4]) / max(base[3] + base[4], 1e-6),
    ]


def guarded_router(rows):
    """Nested region-held-out routing with a fail-closed development gate.

    No outer fold outcomes enter its fitted model or inner gate. Only a
    future independent holdout can qualify a learned deployment policy.
    """
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Guarded routing is validation only.")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate router sample.")
    groups = np.asarray([r["group"] for r in rows])
    regions = np.asarray([r["region"] for r in rows])
    if any(len(set(regions[groups == g])) != 1 for g in set(groups)):
        raise ValueError("Router groups cannot cross regions.")
    x = np.asarray([r["structure_features"] for r in rows], float)
    fast = np.asarray([r["fast_score"] for r in rows], float)
    precision = np.asarray([r["precision_score"] for r in rows], float)
    if (
        x.shape != (len(rows), len(STRUCTURE_FEATURES))
        or not np.isfinite(x).all()
        or not np.isfinite(fast).all()
        or not np.isfinite(precision).all()
        or np.any((fast < 0) | (fast > 1) | (precision < 0) | (precision > 1))
    ):
        raise ValueError("Invalid guarded router evidence.")
    delta = fast - precision

    def macro(values, mask):
        return float(
            np.mean(
                [
                    values[mask & (groups == g)].mean()
                    for g in sorted(set(groups[mask]))
                ]
            )
        )

    all_rows = np.ones(len(rows), bool)
    fallback = {
        "qualified": False,
        "features": list(STRUCTURE_FEATURES),
        "groups": len(set(groups)),
        "regions": len(set(regions)),
        "samples": len(rows),
        "group_macro_precision_score": macro(precision, all_rows),
        "group_macro_fast_score": macro(fast, all_rows),
        "group_macro_oracle_score": macro(
            np.maximum(fast, precision), all_rows
        ),
        "minimum_groups": ROUTER_MIN_GROUPS,
        "minimum_regions": ROUTER_MIN_REGIONS,
    }
    if (
        len(set(groups)) < ROUTER_MIN_GROUPS
        or len(set(regions)) < ROUTER_MIN_REGIONS
    ):
        return {
            **fallback,
            "evaluated": False,
            "reason": "Insufficient independent development groups or regions.",
            "recommended_mode": "precision",
            "fast_selected": 0,
            "group_macro_selected_score": fallback[
                "group_macro_precision_score"
            ],
        }

    def predict(profile, mask):
        xx = x[mask]
        lo = np.asarray(profile["minimum"])
        hi = np.asarray(profile["maximum"])
        inside = np.all((xx >= lo - 1e-8) & (xx <= hi + 1e-8), axis=1)
        z = np.column_stack(
            (
                np.ones(len(xx)),
                (xx - np.asarray(profile["mean"]))
                / np.asarray(profile["scale"]),
            )
        )
        return inside & ((z @ np.asarray(profile["beta"])) > MARGIN)

    def gate(mask):
        # Inner grouped crossfit restricted to outer training data.
        inner = np.zeros(len(rows), bool)
        for g in sorted(set(groups[mask])):
            train = mask & (groups != g)
            test = mask & (groups == g)
            if len(set(groups[train])) < 2:
                return False, None
            inner[test] = predict(
                _fit(x[train], delta[train], groups[train]), test
            )
        gains = np.asarray(
            [
                np.where(inner, delta, 0.0)[mask & (groups == g)].mean()
                for g in sorted(set(groups[mask]))
            ]
        )
        rng = np.random.default_rng(731)
        bootstrap = gains[
            rng.integers(0, len(gains), size=(1000, len(gains)))
        ].mean(axis=1)
        lower = float(np.quantile(bootstrap, 0.025))
        return bool(gains.mean() >= 0.01 and lower > 0), lower

    chosen = np.zeros(len(rows), bool)
    folds = []
    for region in sorted(set(regions)):
        train = regions != region
        test = ~train
        allowed, lower = gate(train)
        if allowed:
            chosen[test] = predict(
                _fit(x[train], delta[train], groups[train]), test
            )
        folds.append(
            {
                "region": str(region),
                "inner_gate": allowed,
                "inner_lower_gain": lower,
                "fast_selected": int(chosen[test].sum()),
            }
        )
    selected = np.where(chosen, fast, precision)
    gain = macro(selected - precision, all_rows)
    allowed, lower = gate(all_rows)
    return {
        **fallback,
        "evaluated": True,
        "fast_selected": int(chosen.sum()),
        "folds": folds,
        "group_macro_selected_score": macro(selected, all_rows),
        "gain_vs_precision": gain,
        "recommended_mode": "experimental_router"
        if allowed and gain > 0
        else "precision",
        "full_development_inner_lower_gain": lower,
        "profile": _fit(x, delta, groups) if allowed and gain > 0 else None,
        "scope": "Nested development crossfit only; no automatic deployment.",
    }
