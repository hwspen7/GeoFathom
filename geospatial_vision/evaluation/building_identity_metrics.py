"""Parallel instance-ID and complete-object diagnostics, without changing legacy scoring."""

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def compact(ids):
    values, inv = np.unique(ids, return_inverse=True)
    return (inv.reshape(ids.shape) + (0 if values[0] == 0 else 1)).astype(
        np.int32
    )


def identity_score(
    pred,
    truth,
    valid,
    threshold=0.5,
    *,
    minimum_pixels=1,
    complete_only=False,
    return_matches=False,
):
    if (
        pred.shape != truth.shape
        or pred.shape != valid.shape
        or valid.dtype != np.bool_
        or not 0 < threshold <= 1
        or minimum_pixels < 1
        or any(
            not np.issubdtype(a.dtype, np.integer) or np.any(a < 0)
            for a in (pred, truth)
        )
    ):
        raise ValueError("Invalid identity evaluation inputs.")
    a = compact(np.where(valid, pred, 0))
    b = compact(np.where(valid, truth, 0))
    # Reference IDs that touch crop/unknown support are not complete objects.
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    truncated = np.unique(b[edge])
    truncated = truncated[truncated > 0]
    if complete_only:
        # Ignore all pixels owned by truncated reference IDs. Predictions
        # entirely in excluded support are ignored; remaining FP still count.
        keep = valid & ~np.isin(b, truncated)
        a = compact(np.where(keep, a, 0))
        b = compact(np.where(keep, b, 0))
    ac = np.bincount(a.ravel())
    bc = np.bincount(b.ravel())
    ap = np.flatnonzero(ac >= minimum_pixels)
    ap = ap[ap > 0]
    bp = np.flatnonzero(bc > 0)
    bp = bp[bp > 0]
    if len(ap) > 20000 or len(bp) > 20000:
        raise ValueError("Identity matching budget exceeded.")
    mask = (a > 0) & (b > 0)
    pairs, counts = np.unique(
        np.column_stack((a[mask], b[mask])), axis=0, return_counts=True
    )
    if len(pairs):
        i, j = pairs.T
        iou = counts / (ac[i] + bc[j] - counts)
        ok = (iou >= threshold) & (ac[i] >= minimum_pixels)
        graph = csr_matrix(
            (np.ones(ok.sum(), np.uint8), (i[ok], j[ok])),
            shape=(len(ac), len(bc)),
        )
        matches = maximum_bipartite_matching(graph, perm_type="column")
        tp = int((matches >= 0).sum())
        matched_ref = matches[matches >= 0]
        matched_pred = np.flatnonzero(matches >= 0)
    else:
        tp = 0
        matched_ref = np.array([], int)
        matched_pred = np.array([], int)
    fp = len(ap) - tp
    fn = len(bp) - tp
    groups = {}
    for name, lo, hi in (
        ("small", 1, 64),
        ("medium", 64, 256),
        ("large", 256, np.inf),
    ):
        ids = bp[(bc[bp] >= lo) & (bc[bp] < hi)]
        groups[name] = {
            "reference_count": len(ids),
            "matched_reference": int(np.isin(matched_ref, ids).sum()),
        }
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "reference_truncated_ids": len(truncated),
        "size_breakdown": groups,
        **(
            {"matched_prediction_ids": matched_pred.tolist()}
            if return_matches
            else {}
        ),
    }


def reference_integrity(truth, valid):
    from skimage.measure import label

    b = compact(np.where(valid, truth, 0))
    pieces = label(b, background=0, connectivity=1)
    ids = np.unique(b[b > 0])
    pairs = np.unique(np.column_stack((b[b > 0], pieces[b > 0])), axis=0)
    counts = np.bincount(pairs[:, 0], minlength=int(b.max()) + 1)
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    truncated = np.unique(b[edge])
    truncated = truncated[truncated > 0]
    return {
        "reference_ids": len(ids),
        "connected_pieces": len(pairs),
        "fragmented_ids": int((counts > 1).sum()),
        "edge_or_unknown_touching_ids": len(truncated),
    }
