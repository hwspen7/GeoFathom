"""Validation-only object correctness evidence and grouped calibration."""

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from skimage.measure import label
from .building_external import match_instances


def object_examples(ids, truth, probability, valid):
    """Rank predicted connected objects by semantic score; unique IoU matches."""
    if (
        ids.shape != truth.shape
        or ids.shape != probability.shape
        or ids.shape != valid.shape
        or valid.dtype != np.bool_
        or not np.isfinite(probability[valid]).all()
        or np.any((probability[valid] < 0) | (probability[valid] > 1))
    ):
        raise ValueError("Invalid object risk evidence.")
    pred = label(np.where(valid, ids, 0), background=0, connectivity=1).astype(
        np.int32
    )
    ref = label(np.where(valid, truth, 0), background=0, connectivity=1).astype(
        np.int32
    )
    counts = np.bincount(pred.ravel())
    keep = counts >= 9
    keep[0] = False
    pred = np.where(keep[pred], pred, 0).astype(np.int32)
    count = np.bincount(pred.ravel(), minlength=len(counts))
    sums = np.bincount(
        pred.ravel(),
        weights=np.where(valid, probability, 0).ravel(),
        minlength=len(counts),
    )
    # Strict >0.5 gives unique matches for disjoint partitions; at exactly
    # 0.5 deterministic matching is used and duplicates cannot count twice.
    matches = match_instances(pred, ref, minimum_iou=0.5)
    positive = {m["primary"] for m in matches}
    return [
        {"score": float(sums[i] / count[i]), "correct": int(i in positive)}
        for i in range(1, len(count))
        if count[i] > 0
    ]


def calibrate(rows):
    """Group-held-out Platt calibration; no promotion and no test-label tuning."""
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Object calibration is validation only.")
    if not rows:
        return {
            "evaluated": False,
            "reason": "No independent validation instance labels.",
        }
    scores = np.asarray([r["score"] for r in rows], float)
    y = np.asarray([r["correct"] for r in rows], float)
    groups = np.asarray([r["group"] for r in rows])
    if (
        not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid object calibration scores or targets.")
    if len(set(groups)) < 4 or len(set(y)) < 2:
        return {
            "evaluated": False,
            "reason": "Need four source groups and both correctness classes.",
        }
    p = np.clip(scores, 1e-6, 1 - 1e-6)
    x = np.log(p) - np.log1p(-p)

    def fit(mask):
        if len(set(y[mask])) < 2:
            return None
        _, inv, c = np.unique(
            groups[mask], return_inverse=True, return_counts=True
        )
        weight = 1 / c[inv]
        weight /= weight.sum()

        def loss(b):
            z = b[0] * x[mask] + b[1]
            return float(
                np.sum(weight * (np.logaddexp(0, z) - y[mask] * z))
                + 0.001 * ((b[0] - 1) ** 2 + b[1] ** 2)
            )

        opt = minimize(
            loss,
            [1.0, 0.0],
            bounds=[(0.0, 8.0), (-8.0, 8.0)],
            method="L-BFGS-B",
        )
        return opt.x if opt.success and np.isfinite(opt.x).all() else None

    predicted = np.zeros(len(y))
    for group in sorted(set(groups)):
        test = groups == group
        b = fit(~test)
        if b is None:
            return {
                "evaluated": False,
                "reason": "Insufficient outcomes or failed calibration fold.",
            }
        predicted[test] = expit(b[0] * x[test] + b[1])
    full = fit(np.ones(len(y), bool))
    if full is None:
        return {
            "evaluated": False,
            "reason": "Full development calibration failed.",
        }

    def group_brier(a):
        return float(
            np.mean(
                [
                    np.square(a[groups == g] - y[groups == g]).mean()
                    for g in sorted(set(groups))
                ]
            )
        )

    return {
        "evaluated": True,
        "qualified": False,
        "groups": len(set(groups)),
        "objects": len(y),
        "raw_group_macro_brier": group_brier(scores),
        "crossfit_group_macro_brier": group_brier(predicted),
        "slope": float(full[0]),
        "intercept": float(full[1]),
        "risk_coverage": [
            {
                "threshold": t,
                "objects": int((predicted >= t).sum()),
                "coverage": float((predicted >= t).mean()),
                "error_rate": float(1 - y[predicted >= t].mean())
                if (predicted >= t).any()
                else None,
            }
            for t in (0.5, 0.7, 0.8, 0.9)
        ],
        "target": "one-to-one native partition IoU >= .5; not positional accuracy",
        "scope": "Validation-only crossfit; not independent calibrated confidence.",
    }


RISK_FEATURES = (
    "semantic_mean",
    "semantic_std",
    "log_area",
    "fill_fraction",
    "boundary_mean",
    "context_mean",
    "pix2poly_iou",
    "sampolybuild_iou",
)


def structural_examples(ids, truth, probability, valid, precision, sam):
    """Post-inference object descriptors; labels used only for correctness targets."""
    from scipy import ndimage as ndi

    if any(
        a.shape != ids.shape
        for a in (truth, probability, valid, precision, sam)
    ):
        raise ValueError("Misaligned structural risk grids.")
    if (
        valid.dtype != np.bool_
        or not np.isfinite(probability[valid]).all()
        or np.any((probability[valid] < 0) | (probability[valid] > 1))
    ):
        raise ValueError("Invalid structural probability support.")
    pred = label(np.where(valid, ids, 0), background=0, connectivity=1).astype(
        np.int32
    )
    ref = label(np.where(valid, truth, 0), background=0, connectivity=1).astype(
        np.int32
    )
    counts = np.bincount(pred.ravel())
    keep = counts >= 9
    keep[0] = False
    pred = np.where(keep[pred], pred, 0).astype(np.int32)
    positives = {
        t: {m["primary"] for m in match_instances(pred, ref, minimum_iou=t)}
        for t in (0.5, 0.75)
    }

    def overlaps(other):
        other = label(
            np.where(valid, other, 0), background=0, connectivity=1
        ).astype(np.int32)
        return {
            m["primary"]: m["iou"]
            for m in match_instances(pred, other, minimum_iou=0.01)
        }

    agreement_a = overlaps(precision)
    agreement_b = overlaps(sam)
    out = []
    for i, box in enumerate(ndi.find_objects(pred), 1):
        if box is None:
            continue
        window = tuple(
            slice(max(0, s.start - 2), min(n, s.stop + 2))
            for s, n in zip(box, pred.shape)
        )
        local = pred[window] == i
        p = probability[window]
        v = valid[window]
        edge = local & ~ndi.binary_erosion(local)
        ring = ndi.binary_dilation(local, iterations=2) & ~local & v
        values = p[local]
        features = [
            float(values.mean()),
            float(values.std()),
            float(np.log1p(local.sum())),
            float(local.sum() / np.prod([s.stop - s.start for s in box])),
            float(p[edge].mean()),
            float(p[ring].mean()) if ring.any() else float(values.mean()),
            agreement_a.get(i, 0.0),
            agreement_b.get(i, 0.0),
        ]
        out.append(
            {
                "features": features,
                "score": features[0],
                "correct": int(i in positives[0.5]),
                "correct75": int(i in positives[0.75]),
            }
        )
    return out


def structural_calibration(rows, target="correct", *, feature_names=None):
    """Regularized group-held-out logistic quality model, with same-fold baseline."""
    if any(r["split"] != "validation" for r in rows) or target not in (
        "correct",
        "correct75",
    ):
        raise ValueError("Structural risk calibration is validation only.")
    if not rows:
        return {
            "evaluated": False,
            "reason": "No complete three-model labeled evidence.",
        }
    feature_names = tuple(
        RISK_FEATURES if feature_names is None else feature_names
    )
    x = np.asarray([r["features"] for r in rows], float)
    y = np.asarray([r[target] for r in rows], float)
    groups = np.asarray([r["group"] for r in rows])
    if (
        x.shape != (len(rows), len(feature_names))
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid structural risk evidence.")
    if len(set(groups)) < 4 or len(set(y)) < 2:
        return {
            "evaluated": False,
            "reason": "Insufficient groups or outcome classes.",
        }
    raw = np.clip(x[:, 0], 1e-6, 1 - 1e-6)
    simple = np.log(raw / (1 - raw))[:, None]

    def fit_predict(features, train, test):
        if len(set(y[train])) < 2:
            return None
        _, inv, c = np.unique(
            groups[train], return_inverse=True, return_counts=True
        )
        weight = 1 / c[inv]
        weight /= weight.sum()
        mean = np.average(features[train], axis=0, weights=weight)
        scale = np.maximum(
            np.sqrt(
                np.average(
                    (features[train] - mean) ** 2, axis=0, weights=weight
                )
            ),
            0.01,
        )
        z = np.column_stack(
            (np.ones(train.sum()), (features[train] - mean) / scale)
        )

        def objective(b):
            logits = z @ b
            return float(
                np.sum(weight * (np.logaddexp(0, logits) - y[train] * logits))
                + 0.03 * np.square(b[1:]).sum()
            )

        opt = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B")
        if not opt.success or not np.isfinite(opt.x).all():
            return None
        return expit(
            np.column_stack(
                (np.ones(test.sum()), (features[test] - mean) / scale)
            )
            @ opt.x
        )

    baseline = np.zeros(len(y))
    candidate = np.zeros(len(y))
    for g in sorted(set(groups)):
        test = groups == g
        a = fit_predict(simple, ~test, test)
        b = fit_predict(x, ~test, test)
        if a is None or b is None:
            return {
                "evaluated": False,
                "reason": "Insufficient training classes or failed fit.",
            }
        baseline[test] = a
        candidate[test] = b

    def brier(a):
        return float(
            np.mean(
                [
                    np.square(a[groups == g] - y[groups == g]).mean()
                    for g in sorted(set(groups))
                ]
            )
        )

    from sklearn.metrics import roc_auc_score

    a, b = brier(baseline), brier(candidate)
    auc0 = float(roc_auc_score(y, baseline))
    auc1 = float(roc_auc_score(y, candidate))
    return {
        "evaluated": True,
        "qualified": False,
        "features": list(feature_names),
        "target": target,
        "objects": len(rows),
        "groups": len(set(groups)),
        "baseline_group_macro_brier": a,
        "structural_group_macro_brier": b,
        "baseline_pooled_auc": auc0,
        "structural_pooled_auc": auc1,
        "development_improvement": bool(b < a and auc1 > auc0),
        "risk_coverage": [
            {
                "threshold": t,
                "coverage": float((candidate >= t).mean()),
                "error_rate": float(1 - y[candidate >= t].mean())
                if (candidate >= t).any()
                else None,
            }
            for t in (0.5, 0.7, 0.8, 0.9)
        ],
        "scope": "Post-inference development crossfit; no probability or deletion deployment.",
    }
