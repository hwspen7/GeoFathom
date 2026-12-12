"""Explicit ignored-instance protocol and physical reference-area strata.

Keep the original identity metrics unchanged for historical receipts.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from .building_identity_metrics import compact

AREA_BINS = (
    ("under_10m2", 0.0, 10.0),
    ("10_to_50m2", 10.0, 50.0),
    ("50_to_200m2", 50.0, 200.0),
    ("at_least_200m2", 200.0, np.inf),
)


def object_score(
    pred,
    truth,
    valid,
    gsd=(None, None),
    *,
    threshold=0.5,
    complete_only=False,
    minimum_pixels=9,
    ignore_overlap=0.5,
):
    if (
        pred.shape != truth.shape
        or valid.shape != truth.shape
        or valid.dtype != np.bool_
        or not 0 < threshold <= 1
        or not 0.5 <= ignore_overlap <= 1
        or minimum_pixels < 1
        or any(
            not np.issubdtype(a.dtype, np.integer) or np.any(a < 0)
            for a in (pred, truth)
        )
    ):
        raise ValueError("Invalid physical object evaluation grids.")
    if None not in gsd and (not np.isfinite(gsd).all() or min(gsd) <= 0):
        raise ValueError("Invalid physical evaluation scale.")
    a = compact(np.where(valid, pred, 0))
    b = compact(np.where(valid, truth, 0))
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    ignored = np.unique(b[edge])
    ignored = ignored[ignored > 0] if complete_only else np.array([], int)
    ac = np.bincount(a.ravel())
    bc = np.bincount(b.ravel())
    ap = np.flatnonzero(ac >= minimum_pixels)
    ap = ap[ap > 0]
    bp = np.flatnonzero(bc > 0)
    bp = bp[(bp > 0) & ~np.isin(bp, ignored)]
    if max(len(ac), len(bc)) > 20001:
        raise ValueError("Object matching budget exceeded.")
    shared = (a > 0) & (b > 0)
    pairs, n = np.unique(
        np.column_stack((a[shared], b[shared])), axis=0, return_counts=True
    )
    matched_a = np.array([], int)
    matched_b = np.array([], int)
    ignored_a = np.array([], int)
    if len(pairs):
        x, y = pairs.T
        # Match complete references first using the original eligible
        # prediction area, so ignore regions cannot inflate a true IoU.
        iou = n / (ac[x] + bc[y] - n)
        ok = (
            (iou >= threshold)
            & (ac[x] >= minimum_pixels)
            & ~np.isin(y, ignored)
        )
        graph = csr_matrix(
            (np.ones(ok.sum(), np.uint8), (x[ok], y[ok])),
            shape=(len(ac), len(bc)),
        )
        match = maximum_bipartite_matching(graph, perm_type="column")
        matched_a = np.flatnonzero(match >= 0)
        matched_b = match[matched_a]
        # Only unmatched predictions predominantly supported by excluded
        # references are ignored. Any qualifying complete-object match wins.
        covered = np.bincount(
            x[np.isin(y, ignored)],
            weights=n[np.isin(y, ignored)],
            minlength=len(ac),
        )
        ignored_a = ap[
            (covered[ap] / ac[ap] >= ignore_overlap) & ~np.isin(ap, matched_a)
        ]
    tp = len(matched_a)
    fp = len(ap) - tp - len(ignored_a)
    fn = len(bp) - tp
    sizes = {}
    if None not in gsd:
        area = bc[bp] * gsd[0] * gsd[1]
        for name, lo, hi in AREA_BINS:
            ids = bp[(area >= lo) & (area < hi)]
            sizes[name] = {
                "reference_count": len(ids),
                "matched_reference": int(np.isin(ids, matched_b).sum()),
            }
    else:
        sizes["unknown_gsd"] = {
            "reference_count": len(bp),
            "matched_reference": tp,
        }
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "ignored_reference_ids": len(ignored),
        "ignored_prediction_ids": len(ignored_a),
        "physical_area": sizes,
        "scope": "visible native area; truncated reference area is a lower bound",
    }
