"""Whole-object arbitration and conservative semantic completion.

All inputs are native-grid predicted partitions. No reference labels, city
identity, or ground-truth scale enter inference. Scores are ranking evidence,
not probabilities of correctness.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from .building_identity_metrics import compact


def validate_fields(partitions, fields):
    valid = np.asarray(fields["valid"])
    p = np.asarray(fields["probability"])
    if (
        valid.ndim != 2
        or valid.dtype != np.bool_
        or p.shape != valid.shape
        or valid.size > 4_194_304
        or not np.isfinite(p[valid]).all()
        or np.any((p[valid] < 0) | (p[valid] > 1))
    ):
        raise ValueError("Invalid native semantic evidence.")
    if any(
        a.shape != valid.shape
        or a.dtype != np.int32
        or np.any(a < 0)
        or np.any((a > 0) & ~valid)
        or int(a.max()) > 100000
        for a in partitions
    ):
        raise ValueError("Invalid native instance evidence.")
    return valid, np.where(valid, p, 0)


def overlaps(a, b):
    """Sparse intersections; compact native IDs, no quadratic dense matrix."""
    ac = np.bincount(a.ravel())
    bc = np.bincount(b.ravel())
    shared = (a > 0) & (b > 0)
    pairs, n = np.unique(
        np.column_stack((a[shared], b[shared])), axis=0, return_counts=True
    )
    best = np.zeros(len(ac), float)
    if len(pairs):
        x, y = pairs.T
        np.maximum.at(best, x, n / (ac[x] + bc[y] - n))
    return best


def area_floor(gsd, minimum_m2=0.20):
    if len(gsd) != 2 or minimum_m2 <= 0:
        raise ValueError("Invalid physical area floor.")
    if None in gsd:
        return 9
    if not np.isfinite(gsd).all() or min(gsd) <= 0:
        raise ValueError("Invalid GSD.")
    # Use a bounded floor, not a claim that tiny structures are detectable.
    return max(3, min(64, int(np.ceil(minimum_m2 / (gsd[0] * gsd[1])))))


def object_fusion(
    sam,
    pix,
    fast,
    fields,
    gsd=(None, None),
    *,
    context=None,
    support=0.5,
    geometry_bias=0.04,
    semantic_add=0.82,
    minimum_m2=0.20,
):
    """Select entire shapes from conflicting candidates by local evidence.

    Two geometric families contribute cross-family IoU. Context and Pix are
    correlated variants, not independent votes. A score-ranked conflict graph
    rejects every overlapping candidate rather than trimming high-quality
    footprints. Semantic-only additions require stronger support.
    """
    arrays = [sam, pix, fast] + ([context] if context is not None else [])
    valid, p = validate_fields(arrays, fields)
    if (
        not 0 <= support <= semantic_add <= 1
        or not -0.2 <= geometry_bias <= 0.2
    ):
        raise ValueError("Invalid fusion operating point.")
    names = ["sam", "pix", "semantic"] + (
        ["context"] if context is not None else []
    )
    families = ["sam", "pix", "semantic"] + (
        ["pix"] if context is not None else []
    )
    arrays = [
        label(compact(a), background=0, connectivity=1).astype(np.int32)
        for a in arrays
    ]
    minimum = area_floor(gsd, minimum_m2)
    candidates = []
    unsupported = 0
    too_small = 0
    for i, a in enumerate(arrays):
        family = families[i]
        geometric = [
            overlaps(a, b)
            for j, b in enumerate(arrays)
            if families[j] in ("sam", "pix") and families[j] != family
        ]
        cross = (
            np.maximum.reduce(geometric)
            if geometric
            else np.zeros(int(a.max()) + 1)
        )
        same = [
            overlaps(a, b)
            for j, b in enumerate(arrays)
            if j != i and families[j] == family
        ]
        scale = np.maximum.reduce(same) if same else np.zeros(int(a.max()) + 1)
        semantic = (
            overlaps(a, arrays[2])
            if family != "semantic"
            else np.zeros(int(a.max()) + 1)
        )
        for j, w in enumerate(ndi.find_objects(a), 1):
            if w is None:
                continue
            m = a[w] == j
            area = int(m.sum())
            if area < minimum:
                too_small += 1
                continue
            mean = float(p[w][m].mean())
            edge = m & ~ndi.binary_erosion(m, border_value=0)
            edge_mean = float(p[w][edge].mean())
            if family == "semantic":
                admitted = mean >= semantic_add
            else:
                admitted = mean >= support or (
                    cross[j] >= 0.65 and mean >= 0.25
                )
            if not admitted:
                unsupported += 1
                continue
            # Penalize lack of semantic coverage without treating semantic
            # boundaries as an exact geometry oracle.
            rank = (
                0.50 * mean
                + 0.12 * edge_mean
                + 0.20 * cross[j]
                + 0.08 * semantic[j]
                + 0.05 * scale[j]
            )
            rank += geometry_bias if family == "pix" else 0.0
            # High-confidence geometry is considered before semantic-only
            # supplementation; semantic cannot overwrite accepted geometry.
            candidates.append(
                (family == "semantic", float(rank), i, j, w, area)
            )
    if len(candidates) > 60000:
        raise ValueError("Object arbitration candidate budget exceeded.")
    result = np.zeros(valid.shape, np.int32)
    chosen = []
    conflicts = 0
    for _, rank, i, j, w, area in sorted(
        candidates, key=lambda a: (a[0], -a[1], a[2], a[3])
    ):
        m = arrays[i][w] == j
        r = result[w]
        if (r[m] > 0).any():
            conflicts += 1
            continue
        r[m] = len(chosen) + 1
        chosen.append(
            {
                "id": len(chosen) + 1,
                "source": names[i],
                "source_id": j,
                "pixels": area,
                "evidence_score": rank,
            }
        )
    return result, {
        "objects": chosen,
        "minimum_pixels": minimum,
        "unsupported": unsupported,
        "too_small": too_small,
        "conflicts_rejected": conflicts,
        "score_scope": "uncalibrated local ranking; correlated scales are not independent models",
    }


def conservative_completion(
    primary,
    fields,
    gsd=(None, None),
    *,
    probability=0.8,
    relative_limit=0.15,
    max_distance_m=0.4,
    minimum_m2=0.20,
):
    """Bounded geodesic expansion plus isolated high-confidence components.

    Never deletes/reassigns a primary pixel, joins different owners, bridges
    unknown support, or fills a hole. Additions to existing objects must attach
    to exactly one owner and preserve connectivity and hole count.
    """
    valid, p = validate_fields([primary], fields)
    if (
        not 0 < probability <= 1
        or not 0 <= relative_limit <= 0.3
        or max_distance_m <= 0
    ):
        raise ValueError("Invalid completion parameters.")
    out = primary.copy()
    minimum = area_floor(gsd, minimum_m2)
    radius = (
        2
        if None in gsd
        else max(1, min(12, int(np.ceil(max_distance_m / min(gsd)))))
    )
    near = (
        ndi.distance_transform_edt(
            primary == 0, sampling=(gsd[1], gsd[0]) if None not in gsd else None
        )
        if (primary > 0).any()
        else np.full(primary.shape, np.inf)
    )
    cap = max_distance_m if None not in gsd else radius
    eligible = valid & (p >= probability) & (primary == 0)
    additions, n = ndi.label(eligible)
    if n > 60000:
        raise ValueError("Completion component budget exceeded.")
    areas = np.bincount(primary.ravel())
    expanded = np.zeros_like(areas)
    isolated = 0
    extension = 0
    rejected = 0
    next_id = int(out.max()) + 1
    owner_windows = ndi.find_objects(primary)
    for j, w0 in enumerate(ndi.find_objects(additions), 1):
        if w0 is None:
            continue
        w = tuple(
            slice(max(0, s.start - 1), min(n, s.stop + 1))
            for s, n in zip(w0, primary.shape)
        )
        mask = additions[w] == j
        adjacent = ndi.binary_dilation(mask) & ~mask
        owners = np.unique(out[w][adjacent])
        owners = owners[owners > 0]
        if len(owners) == 0:
            if mask.sum() >= minimum and p[w][mask].mean() >= max(
                0.9, probability
            ):
                # An isolated object must be separated from all existing IDs.
                out[w][mask] = next_id
                next_id += 1
                isolated += 1
            continue
        if len(owners) != 1 or owners[0] >= len(areas):
            rejected += 1
            continue
        owner = int(owners[0])
        count = int(mask.sum())
        if (
            not (near[w][mask] <= cap + 1e-9).all()
            or expanded[owner] + count > relative_limit * areas[owner]
        ):
            rejected += 1
            continue
        # Evaluate topology in complete bounding box of the owner and addition.
        # Padding ensures exterior connectivity is represented.
        old = owner_windows[owner - 1]
        full = tuple(
            slice(
                max(0, min(a.start, b.start) - 1),
                min(n, max(a.stop, b.stop) + 1),
            )
            for a, b, n in zip(old, w, primary.shape)
        )
        own = out[full] == owner
        proposal = own.copy()
        target = tuple(
            slice(a.start - b.start, a.stop - b.start) for a, b in zip(w, full)
        )
        proposal[target] |= mask

        def topo(a):
            _, components = ndi.label(a)
            _, holes = ndi.label(~np.pad(a, 1), structure=np.ones((3, 3), bool))
            return components, holes - 1

        if topo(own) != topo(proposal):
            rejected += 1
            continue
        out[w][mask] = owner
        expanded[owner] += count
        extension += count
        owner_windows[owner - 1] = full
    if not np.array_equal(out[primary > 0], primary[primary > 0]) or np.any(
        (out > 0) & ~valid
    ):
        raise ValueError("Completion violated original ownership or support.")
    return out, {
        "expanded_pixels": extension,
        "isolated_additions": isolated,
        "rejected_components": rejected,
        "primary_preserved": True,
    }
