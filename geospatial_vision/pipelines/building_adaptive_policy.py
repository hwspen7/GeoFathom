"""Nested region validation for risk feature selection and budgeted routing.

No learned policy produced here is deployment qualified.
"""

from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score


def weights(groups):
    _, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1 / n[inv]


def macro(values, groups):
    return float(
        np.mean([np.mean(values[groups == g]) for g in sorted(set(groups))])
    )


def normalized(x, train, w):
    mean = np.average(x[train], axis=0, weights=w)
    scale = np.maximum(
        np.sqrt(np.average((x[train] - mean) ** 2, axis=0, weights=w)), 0.01
    )
    return (x - mean) / scale


def risk_feature_selection(rows, feature_names, target):
    """Outer region-held-out; inner regions choose feature family and L2."""
    if not rows or len({r["region"] for r in rows}) < 4:
        return {
            "evaluated": False,
            "qualified": False,
            "reason": "Insufficient regions.",
        }
    x = np.asarray([r["features"] for r in rows], float)
    y = np.asarray([r[target] for r in rows], int)
    groups = np.asarray([r["region"] for r in rows])
    if (
        x.shape != (len(rows), len(feature_names))
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid risk feature evidence.")
    if len(set(y)) < 2:
        return {
            "evaluated": False,
            "qualified": False,
            "reason": "Only one outcome class.",
        }
    specs = {
        "semantic": (0,),
        "original8": tuple(range(8)),
        "geometry11": tuple(range(11)),
        "physical": tuple(range(8)) + tuple(range(11, 16)),
        "all16": tuple(range(16)),
    }
    specs = {
        name: indices
        for name, indices in specs.items()
        if max(indices) < len(feature_names)
    }
    if "original8" not in specs:
        raise ValueError("Risk selection requires the original eight features.")

    def fit(train, test, indices, c):
        if len(set(y[train])) < 2:
            return None
        w = weights(groups[train])
        z = normalized(x[:, indices], train, w)
        # Group-equal total training weight; C is selected only in inner folds.
        model = LogisticRegression(C=c, max_iter=1000).fit(
            z[train], y[train], sample_weight=w / w.mean()
        )
        return model.predict_proba(z[test])[:, 1]

    chosen = np.zeros(len(y))
    baseline = np.zeros(len(y))
    original = np.zeros(len(y))
    folds = []
    for g in sorted(set(groups)):
        test = groups == g
        train = ~test
        options = []
        for name, indices in specs.items():
            for c in (0.1, 1.0, 10.0):
                errs = []
                for h in sorted(set(groups[train])):
                    val = train & (groups == h)
                    tr = train & ~val
                    pred = fit(tr, val, indices, c)
                    if pred is None:
                        break
                    errs.append(float(np.square(pred - y[val]).mean()))
                if len(errs) == len(set(groups[train])):
                    options.append(
                        (float(np.mean(errs)), len(indices), name, c)
                    )
        if not options:
            return {
                "evaluated": False,
                "qualified": False,
                "reason": "Inner training classes insufficient.",
            }
        _, _, name, c = min(options)
        a = fit(train, test, specs[name], c)
        b = fit(train, test, specs["semantic"], 1.0)
        d = fit(train, test, specs["original8"], 1.0)
        if a is None or b is None or d is None:
            return {
                "evaluated": False,
                "qualified": False,
                "reason": "Outer training classes insufficient.",
            }
        chosen[test] = a
        baseline[test] = b
        original[test] = d
        folds.append(
            {
                "region": str(g),
                "features": name,
                "C": c,
                "objects": int(test.sum()),
            }
        )

    def score(p):
        return {
            "region_macro_brier": macro(np.square(p - y), groups),
            "pooled_auc": float(roc_auc_score(y, p)),
        }

    return {
        "evaluated": True,
        "qualified": False,
        "objects": len(rows),
        "folds": folds,
        "semantic": score(baseline),
        "original8": score(original),
        "selected": score(chosen),
        "scope": "Nested region selection; predicted objects and targets identical; no deployment or deletion.",
    }


def budgeted_router(rows, names, costs, budgets):
    """Use a measured cost vector, or a declared workload proxy, in a hard budget.

    Costs are fixed before score selection. No label-derived features. Outer
    region evaluation compares learned routes to a same-training fixed policy.
    """
    if not rows or len({r["region"] for r in rows}) < 3:
        return {"evaluated": False, "qualified": False}
    x = np.asarray([r["features"] for r in rows], float)
    y = np.asarray([[r["scores"][n] for n in names] for r in rows], float)
    c = np.asarray([costs[n] for n in names], float)
    groups = np.asarray([r["region"] for r in rows])
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(c).all()
        or np.any(c <= 0)
    ):
        raise ValueError("Invalid budgeted router inputs.")
    results = []
    for budget in budgets:
        eligible = np.flatnonzero(c <= budget + 1e-12)
        if not len(eligible):
            continue
        folds = []
        for g in sorted(set(groups)):
            train = groups != g
            test = ~train
            w = weights(groups[train])
            z = normalized(x, train, w)
            model = Ridge(alpha=1.0).fit(
                z[train], y[train], sample_weight=w / w.mean()
            )
            means = np.average(y[train], axis=0, weights=w)
            best = int(eligible[np.argmax(means[eligible])])
            prediction = model.predict(z[test])
            inside = np.all(
                (x[test] >= x[train].min(0)) & (x[test] <= x[train].max(0)),
                axis=1,
            )
            choice = eligible[np.argmax(prediction[:, eligible], axis=1)]
            # Require an estimated improvement over the fixed fallback.
            gain = (
                prediction[np.arange(test.sum()), choice] - prediction[:, best]
            )
            choice = np.where(inside & (gain >= 0.02), choice, best)
            folds.append(
                {
                    "region": str(g),
                    "selected_quality": float(
                        y[test][np.arange(test.sum()), choice].mean()
                    ),
                    "fixed_quality": float(y[test, best].mean()),
                    "selected_cost": float(c[choice].mean()),
                    "fixed_cost": float(c[best]),
                    "choices": dict(Counter(names[i] for i in choice)),
                    "fallback": names[best],
                }
            )
        results.append(
            {
                "budget": float(budget),
                "folds": folds,
                **{
                    k: float(np.mean([f[k] for f in folds]))
                    for k in (
                        "selected_quality",
                        "fixed_quality",
                        "selected_cost",
                        "fixed_cost",
                    )
                },
            }
        )
    return {
        "evaluated": bool(results),
        "qualified": False,
        "costs": costs,
        "budgets": results,
        "scope": "Offline region-held-out policy; no deployment gate or independently qualified latency.",
    }
