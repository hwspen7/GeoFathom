"""Report alignment sensitivity separately; never translate predictions to score."""

import numpy as np
from scipy import ndimage as ndi


def alignment_diagnostic(prediction, truth, valid, gsd, *, radius=3):
    if (
        prediction.shape != truth.shape
        or valid.shape != truth.shape
        or valid.dtype != np.bool_
        or not 0 <= radius <= 8
        or len(gsd) != 2
    ):
        raise ValueError("Invalid reference-alignment audit.")
    p = np.asarray(prediction > 0)
    t = np.asarray(truth > 0)
    # Use identical interior support for every offset; no shifting unknown
    # reference edges into a more favorable scoring window.
    interior = (
        ndi.binary_erosion(valid, iterations=radius, border_value=0)
        if radius
        else valid.copy()
    )
    if not t[interior].any() or not p[interior].any():
        return {
            "evaluated": False,
            "reason": "No common positive support.",
            "qualified": False,
        }

    def score(a):
        tp = int((a & t & interior).sum())
        fp = int((a & ~t & interior).sum())
        fn = int((~a & t & interior).sum())
        return 2 * tp / max(1, 2 * tp + fp + fn)

    baseline = score(p)
    alternatives = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = ndi.shift(
                p, (dy, dx), order=0, mode="constant", cval=0, prefilter=False
            )
            alternatives.append((score(shifted), -abs(dy) - abs(dx), dy, dx))
    best, _, dy, dx = max(alternatives)
    known = None not in gsd
    return {
        "evaluated": True,
        "unshifted_pixel_f1": baseline,
        "best_shift_pixel_f1": best,
        "diagnostic_gain": best - baseline,
        "diagnostic_shift_yx_pixels": [dy, dx],
        "diagnostic_shift_xy_m": [dx * gsd[0], dy * gsd[1]] if known else None,
        "suspected_alignment_sensitivity": bool(
            best - baseline >= 0.03 and (dy or dx)
        ),
        "score_modified": False,
        "qualified": False,
        "interpretation": "Sensitivity may originate in model, imagery or reference alignment; manual audit required.",
    }
