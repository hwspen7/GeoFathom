"""Native object identity risk features with explicit physical-scale uncertainty."""

import numpy as np
from scipy import ndimage as ndi
from .building_identity_metrics import compact, identity_score

FEATURES = (
    "semantic_mean",
    "semantic_std",
    "log_pixels",
    "fill",
    "edge_mean",
    "context_mean",
    "pix_iou",
    "sam_iou",
    "native_graph_iou",
    "gsd15_iou",
    "gsd30_iou",
    "log_area_m2_or_zero",
    "gsd_known",
    "perimeter_over_sqrt_area",
    "crop_edge_fraction",
    "unknown_edge_fraction",
)


def identity_examples(
    ids, truth, probability, source_valid, eligible, gsd, others
):
    """Labels supply correctness targets only; all features use observed image support."""
    v = source_valid
    if (
        len(others) != 5
        or v.dtype != np.bool_
        or eligible.dtype != np.bool_
        or any(
            a.shape != ids.shape
            for a in (truth, probability, v, eligible, *others)
        )
        or np.any(eligible & ~v)
    ):
        raise ValueError("Invalid identity risk evidence.")
    # Keep the full predicted object for descriptors. Evaluate only its
    # reference-eligible portion, preserving native ID correspondence.
    pred = compact(np.where(v, ids, 0))
    observed = compact(np.where(eligible, pred, 0))
    positives = {
        t: set(
            identity_score(
                pred, truth, eligible, t, minimum_pixels=9, return_matches=True
            )["matched_prediction_ids"]
        )
        for t in (0.5, 0.75)
    }
    p_counts = np.bincount(pred.ravel())
    agreements = []
    for other in others:
        b = compact(np.where(v, other, 0))
        bc = np.bincount(b.ravel())
        shared = (pred > 0) & (b > 0)
        pairs, n = np.unique(
            np.column_stack((pred[shared], b[shared])),
            axis=0,
            return_counts=True,
        )
        result = np.zeros(len(p_counts), float)
        if len(pairs):
            x, y = pairs.T
            np.maximum.at(result, x, n / (p_counts[x] + bc[y] - n))
        agreements.append(result)
    crop = np.zeros(v.shape, bool)
    crop[[0, -1], :] = True
    crop[:, [0, -1]] = True
    unknown = v & ndi.binary_dilation(~v)
    known = all(x is not None for x in gsd)
    out = []
    for j, w in enumerate(ndi.find_objects(pred), 1):
        if w is None:
            continue
        m = pred[w] == j
        valid_ref = m & eligible[w]
        if valid_ref.sum() < 9:
            continue
        obs_id = int(observed[w][valid_ref][0])
        window = tuple(
            slice(max(0, s.start - 2), min(n, s.stop + 2))
            for s, n in zip(w, pred.shape)
        )
        mask = pred[window] == j
        p = probability[window]
        edge = mask & ~ndi.binary_erosion(mask, border_value=0)
        ring = ndi.binary_dilation(mask, iterations=2) & ~mask & v[window]
        vals = p[mask]
        area = int(mask.sum())
        features = [
            float(vals.mean()),
            float(vals.std()),
            float(np.log1p(area)),
            float(area / np.prod([s.stop - s.start for s in w])),
            float(p[edge].mean()),
            float(p[ring].mean()) if ring.any() else float(vals.mean()),
            *[float(a[j]) for a in agreements],
            float(np.log1p(area * gsd[0] * gsd[1])) if known else 0.0,
            float(known),
            float(edge.sum() / np.sqrt(area)),
            float((edge & crop[window]).sum() / max(1, edge.sum())),
            float((edge & unknown[window]).sum() / max(1, edge.sum())),
        ]
        out.append(
            {
                "features": features,
                "score": features[0],
                "correct": int(obs_id in positives[0.5]),
                "correct75": int(obs_id in positives[0.75]),
            }
        )
    return out
