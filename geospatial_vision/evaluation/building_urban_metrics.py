"""Full-scale plus prospective urban area diagnostics, never label filtering."""

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from .building_identity_metrics import compact
from .building_urban_fusion import topology, hole_mask, conflict_groups

BINS = (
    ("under10", 0, 10),
    ("10_30", 10, 30),
    ("30_100", 30, 100),
    ("100_500", 100, 500),
    ("500_2000", 500, 2000),
    ("2000_10000", 2000, 10000),
    ("over10000", 10000, np.inf),
)


URBAN20_BINS = (
    ("under10", 0, 10),
    ("10_20", 10, 20),
    ("20_30", 20, 30),
    ("30_100", 30, 100),
    ("100_500", 100, 500),
    ("500_2000", 500, 2000),
    ("2000_10000", 2000, 10000),
    ("over10000", 10000, np.inf),
)


URBAN15_BINS = (
    ("under15", 0, 15),
    ("15_30", 15, 30),
    ("30_100", 30, 100),
    ("100_500", 100, 500),
    ("500_2000", 500, 2000),
    ("2000_10000", 2000, 10000),
    ("over10000", 10000, np.inf),
)


def area_bins(core_area_m2):
    if core_area_m2 == 15:
        return URBAN15_BINS
    if core_area_m2 == 20:
        return URBAN20_BINS
    if core_area_m2 == 30:
        return BINS
    raise ValueError("Unsupported core area.")


def urban_score(
    pred,
    truth,
    valid,
    gsd,
    *,
    threshold=0.75,
    complete_only=True,
    core_area_m2=30,
):
    if (
        pred.shape != truth.shape
        or valid.shape != truth.shape
        or valid.dtype != np.bool_
        or not 0 < threshold <= 1
        or core_area_m2 not in (15, 20, 30)
        or any(
            not np.issubdtype(x.dtype, np.integer) or np.any(x < 0)
            for x in (pred, truth)
        )
    ):
        raise ValueError("Invalid urban evaluation.")
    if None not in gsd and (not np.isfinite(gsd).all() or min(gsd) <= 0):
        raise ValueError("Invalid physical resolution.")
    a = compact(np.where(valid, pred, 0))
    b = compact(np.where(valid, truth, 0))
    ac = np.bincount(a.ravel())
    bc = np.bincount(b.ravel())
    ap = np.flatnonzero(ac >= 9)
    ap = ap[ap > 0]
    bp = np.flatnonzero(bc > 0)
    bp = bp[bp > 0]
    if max(len(ac), len(bc)) > 20001:
        raise ValueError("Urban object evaluation budget exceeded.")
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    cut = np.unique(b[edge])
    cut = cut[cut > 0]
    known = None not in gsd
    eligible = bp[~np.isin(bp, cut)] if complete_only else bp
    area = bc * gsd[0] * gsd[1] if known else None
    core = (
        eligible[area[eligible] >= core_area_m2] if known else np.array([], int)
    )
    # Match all eligible reference objects first: small real buildings are
    # neither mislabeled FP nor removed to manufacture a high score.
    shared = (a > 0) & (b > 0)
    pairs, n = np.unique(
        np.column_stack((a[shared], b[shared])), axis=0, return_counts=True
    )
    match = np.full(len(ac), -1, int)
    ignored_pred = np.array([], int)
    if len(pairs):
        x, y = pairs.T
        iou = n / (ac[x] + bc[y] - n)
        ok = (iou >= threshold) & (ac[x] >= 9) & np.isin(y, eligible)
        graph = csr_matrix(
            (np.ones(ok.sum(), np.uint8), (x[ok], y[ok])),
            shape=(len(ac), len(bc)),
        )
        match = maximum_bipartite_matching(graph, perm_type="column")
        excluded = bp[~np.isin(bp, eligible)]
        covered = np.bincount(
            x[np.isin(y, excluded)],
            weights=n[np.isin(y, excluded)],
            minlength=len(ac),
        )
        ignored_pred = ap[(match[ap] < 0) & (covered[ap] / ac[ap] >= 0.5)]
    matched = match[match >= 0]
    core_tp = int(np.isin(matched, core).sum())
    sizes = {}
    if known:
        for name, lo, hi in area_bins(core_area_m2):
            ids = eligible[(area[eligible] >= lo) & (area[eligible] < hi)]
            sizes[name] = {
                "reference": len(ids),
                "matched": int(np.isin(matched, ids).sum()),
            }
    else:
        sizes["unknown_gsd"] = {
            "reference": len(eligible),
            "matched": len(matched),
        }
    # Size-specific unmatched predicted objects use their own visible area;
    # matches to small refs do not count as false positives.
    fp = ap[(match[ap] < 0) & ~np.isin(ap, ignored_pred)]
    core_fp = (
        int((ac[fp] * gsd[0] * gsd[1] >= core_area_m2).sum()) if known else 0
    )
    aw, bw = ndi.find_objects(a), ndi.find_objects(b)
    courtyard_ref = courtyard_retained = shape_ref = shape_preserved = 0
    by_ref = {int(j): int(i) for i, j in enumerate(match) if j >= 0}
    for j in eligible:
        w = bw[j - 1]
        t = b[w] == j
        holes = topology(t)[1]
        courtyard_ref += int(holes > 0)
        shape_ref += 1
        i = by_ref.get(int(j))
        if i is None:
            continue
        pw = aw[i - 1]
        # Compare entire matched masks, not clipped bounding boxes.
        g = tuple(
            slice(min(x.start, y.start), max(x.stop, y.stop))
            for x, y in zip(w, pw)
        )
        tt = b[g] == j
        pp = a[g] == i
        same = topology(tt) == topology(pp)
        shape_preserved += int(same)
        courtyard_retained += int(
            holes > 0 and same and not np.any(pp & hole_mask(tt))
        )
    groups = conflict_groups(b, a)
    return {
        "known_gsd": known,
        "complete_only": complete_only,
        "core_tp": core_tp,
        "core_fp": core_fp,
        "core_fn": len(core) - core_tp,
        "core_reference": len(core),
        "sizes": sizes,
        "excluded_reference": len(bp) - len(eligible),
        "ignored_predictions": len(ignored_pred),
        "courtyard_reference": courtyard_ref,
        "courtyard_preserved": courtyard_retained,
        "topology_reference": shape_ref,
        "topology_matched_preserved": shape_preserved,
        "one_to_many": sum(len(x) == 1 and len(y) > 1 for x, y in groups),
        "many_to_one": sum(len(x) > 1 and len(y) == 1 for x, y in groups),
        "many_to_many": sum(len(x) > 1 and len(y) > 1 for x, y in groups),
        "scope": "visible area; complete references primary; small objects remain matched; unknown GSD separate",
    }
