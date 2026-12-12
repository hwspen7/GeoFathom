"""Core-scale evidence-gated additions without deleting small existing objects."""

import numpy as np
from scipy import ndimage as ndi
from .building_object_fusion import validate_fields, overlaps
from .building_identity_metrics import compact
from .building_urban_fusion import hole_mask, topology


def corroborated_core_recovery(
    base,
    sam,
    pix,
    fast,
    fields,
    gsd,
    *,
    support=0.85,
    agreement=0.45,
    core_area_m2=20,
):
    """Add a whole observed core-area candidate only with two-family evidence.

    Existing geometry and ownership are immutable. Semantic support does not
    imply calibrated confidence. Small incumbent objects remain unchanged.
    Unknown GSD falls back to no new area-specific additions.
    """
    v, p = validate_fields([base, sam, pix, fast], fields)
    if (
        core_area_m2 not in (15, 20, 30)
        or len(gsd) != 2
        or not 0.5 <= support <= 1
        or not 0.3 <= agreement <= 1
    ):
        raise ValueError("Invalid core recovery settings.")
    if None in gsd:
        return base.copy(), {"added": 0, "unknown_gsd": True}
    if not np.isfinite(gsd).all() or min(gsd) <= 0:
        raise ValueError("Invalid physical scale.")
    a = base.copy()
    protected = hole_mask(a > 0)
    edge = v & ~ndi.binary_erosion(v, border_value=0)
    parts = [compact(b) for b in (sam, pix, fast)]
    candidate = []
    for i, b in enumerate(parts):
        others = [overlaps(b, q) for j, q in enumerate(parts) if i != j]
        agree = np.maximum.reduce(others)
        for j, w in enumerate(ndi.find_objects(b), 1):
            if w is None:
                continue
            m = b[w] == j
            area = m.sum() * gsd[0] * gsd[1]
            if (
                area < core_area_m2
                or agree[j] < agreement
                or p[w][m].mean() < support
            ):
                continue
            if np.any(m & (protected[w] | edge[w])) or topology(m)[0] != 1:
                continue
            candidate.append(
                (float(0.7 * p[w][m].mean() + 0.3 * agree[j]), i, j, w)
            )
    if len(candidate) > 60000:
        raise ValueError("Core recovery candidate budget exceeded.")
    added = 0
    conflicts = 0
    next_id = int(a.max()) + 1
    for _, i, j, w in sorted(candidate, key=lambda x: (-x[0], x[1], x[2])):
        m = parts[i][w] == j
        if np.any(m & (a[w] > 0)):
            conflicts += 1
            continue
        a[w][m] = next_id
        next_id += 1
        added += 1
    if not np.array_equal(a[base > 0], base[base > 0]) or np.any((a > 0) & ~v):
        raise ValueError("Core recovery changed primary support.")
    return a, {
        "added": added,
        "conflicts_rejected": conflicts,
        "unknown_gsd": False,
    }
