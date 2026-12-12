"""Instance-aware selection and joint shared-wall alternatives.

No reference IDs are available to the inference functions. The objective is
area-aware and uses independent model families, not a count of hypotheses.
"""

from collections import Counter
import heapq
import numpy as np
from scipy import ndimage as ndi
from .building_candidate_pool import (
    candidate,
    mask,
    window,
    validate_pool,
    features,
    pair_iou,
    optimize_conflicts,
)
from .building_four_model import append_unique
from .building_vector_reconstruction import image_edges
from .building_urban_fusion import topology, hole_mask

POLICY = {
    "pair_checks": 30000,
    "max_partitions": 48,
    "max_domain_pixels": 65536,
    "min_exclusive_seed": 9,
    "min_interface_pixels": 4,
    "min_wall_evidence": 0.12,
}


def seeded_partition(domain, seeds, wall):
    """Multi-source geodesic partition on an observed foreground domain.

    Fixed exclusive cores keep the two identities separate. The queue expands
    along four-neighbour paths; the interface favors high wall costs.
    """
    if domain.shape != seeds.shape or wall.shape != domain.shape:
        raise ValueError("Partition grid differs.")
    h, w = domain.shape
    if (
        domain.size > POLICY["max_domain_pixels"]
        or not np.isfinite(wall).all()
        or np.any((seeds > 0) & ~domain)
    ):
        raise ValueError("Invalid partition domain.")
    dist = np.full(domain.shape, np.inf)
    owner = seeds.astype(np.int32).copy()
    queue = []
    for y, x in np.argwhere(seeds > 0):
        y, x = int(y), int(x)
        dist[y, x] = 0
        heapq.heappush(queue, (0.0, int(owner[y, x]), y, x))
    while queue:
        d, i, y, x = heapq.heappop(queue)
        if d != dist[y, x] or i != owner[y, x]:
            continue
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (
                not (0 <= yy < h and 0 <= xx < w)
                or not domain[yy, xx]
                or seeds[yy, xx] > 0
            ):
                continue
            cost = d + 1.0 + 8.0 * max(float(wall[y, x]), float(wall[yy, xx]))
            if cost < dist[yy, xx] - 1e-10 or (
                abs(cost - dist[yy, xx]) <= 1e-10 and i < owner[yy, xx]
            ):
                dist[yy, xx] = cost
                owner[yy, xx] = i
                heapq.heappush(queue, (cost, i, yy, xx))
    return owner


def shared_wall_alternatives(pool, uni, lora, boundary, valid, rgb):
    """Partition a supported union of two partially overlapping roof proposals."""
    validate_pool(pool, valid.shape)
    _, _, edge = image_edges(rgb)
    p = np.where(
        valid, 0.8 * np.maximum(uni, 0) + 0.2 * np.maximum(lora, 0), 0.0
    )
    wall = np.clip(
        0.65 * np.clip(edge * 3, 0, 1) + 0.35 * np.clip(boundary, 0, 1), 0, 1
    )
    bins = {}
    unique = set()
    checks = 0
    new = []
    diagnostic = Counter()
    for i, c in enumerate(pool):
        key = (tuple(c["box"]), tuple(c["runs"]))
        if key in unique:
            continue
        unique.add(key)
        y, x, h, w = c["box"]
        keys = [
            (a, b)
            for a in range(y // 96, (y + h - 1) // 96 + 1)
            for b in range(x // 96, (x + w - 1) // 96 + 1)
        ]
        neighbors = {j for k in keys for j in bins.get(k, ())}
        for j in sorted(neighbors):
            checks += 1
            if (
                checks > POLICY["pair_checks"]
                or len(new) >= 2 * POLICY["max_partitions"]
            ):
                return new, {
                    "pair_checks": checks,
                    "budget_reached": True,
                    "diagnostics": dict(diagnostic),
                }
            other = pool[j]
            if c["family"] == other["family"]:
                continue
            iou = pair_iou(c, other)
            if not 0.05 <= iou <= 0.60:
                continue
            cy, cx, ch, cw = other["box"]
            yy, xx = min(y, cy), min(x, cx)
            ey, ex = max(y + h, cy + ch), max(x + w, cx + cw)
            if (ey - yy) * (ex - xx) > POLICY["max_domain_pixels"]:
                continue
            win = (slice(yy, ey), slice(xx, ex))
            a = np.zeros((ey - yy, ex - xx), bool)
            b = a.copy()
            a[y - yy : y - yy + h, x - xx : x - xx + w] = mask(c)
            b[cy - yy : cy - yy + ch, cx - xx : cx - xx + cw] = mask(other)
            if topology(a)[0] != 1 or topology(b)[0] != 1:
                continue
            # Do not manufacture a second identity from a contained duplicate.
            ea = a & ~b
            eb = b & ~a
            if ea.sum() < 0.25 * a.sum() or eb.sum() < 0.25 * b.sum():
                continue
            if p[win][ea].mean() < 0.45 or p[win][eb].mean() < 0.45:
                continue
            domain = (a | b) & valid[win]
            sa = ndi.binary_erosion(ea)
            sb = ndi.binary_erosion(eb)
            if min(sa.sum(), sb.sum()) < POLICY["min_exclusive_seed"]:
                continue

            # Restrict seeds to the largest connected exclusive cores.
            def largest(m):
                l, n = ndi.label(m)
                sizes = np.bincount(l.ravel())
                sizes[0] = 0
                return l == sizes.argmax() if n else m

            sa, sb = largest(sa), largest(sb)
            seeds = sa.astype(np.int32) + 2 * sb.astype(np.int32)
            ids = seeded_partition(domain, seeds, wall[win])
            if not np.array_equal(ids > 0, domain):
                continue
            aa, bb = ids == 1, ids == 2
            interface = (aa & ndi.binary_dilation(bb)) | (
                bb & ndi.binary_dilation(aa)
            )
            if (
                interface.sum() < 4
                or wall[win][interface].mean() < POLICY["min_wall_evidence"]
            ):
                diagnostic["weak_wall"] += 1
                continue
            if (
                topology(aa) != topology(a)
                or topology(bb) != topology(b)
                or (aa & hole_mask(a)).any()
                or (bb & hole_mask(b)).any()
                or min(aa.sum(), bb.sum()) < 9
            ):
                continue
            if (aa ^ a).sum() > 0.45 * a.sum() or (
                bb ^ b
            ).sum() > 0.45 * b.sum():
                continue
            # Both masks are independent proposals; final competition enforces
            # pixel exclusivity with every other candidate in the pool.
            for m, parent, source in ((aa, i, c), (bb, j, other)):
                alt = candidate(
                    m,
                    offset=(yy, xx),
                    family=source["family"],
                    source="shared-wall-partition",
                    representation="generated",
                    metadata={
                        "parents": [i, j],
                        "parent": parent,
                        "interface_pixels": int(interface.sum()),
                        "wall_support": float(wall[win][interface].mean()),
                    },
                )
                new.append(alt)
            diagnostic["supported_partitions"] += 1
        for k in keys:
            bins.setdefault(k, []).append(i)
    return new, {
        "pair_checks": checks,
        "budget_reached": False,
        "diagnostics": dict(diagnostic),
    }


def choose(pool, uni, lora, valid, rgb, gsd, *, learned=None):
    """Whole-roof competition: calibrated ranker optional, area-aware utility.

    Exact duplicates are one alternative for competition, never extra votes.
    Old-family geometric evidence dominates uncorroborated LoRA candidates.
    """
    validate_pool(pool, valid.shape)
    _, _, edge = image_edges(rgb)
    q = np.where(
        valid, 0.8 * np.maximum(uni, 0) + 0.2 * np.maximum(lora, 0), 0.0
    )
    x = features(pool, q, valid, rgb, gsd)
    by_geometry = {}
    members = {}
    for i, c in enumerate(pool):
        k = (tuple(c["box"]), tuple(c["runs"]))
        members.setdefault(k, []).append(i)
        by_geometry.setdefault(k, i)
    raw = np.zeros(len(pool), float)
    rows = []
    reject = {}
    eligible = []
    for k, i in by_geometry.items():
        c = pool[i]
        w = window(c)
        m = mask(c)
        n = int(m.sum())
        if n < 9 or (m & ~valid[w]).any() or topology(m)[0] != 1:
            reject[i] = "invalid"
            continue
        y, z, h, b = c["box"]
        yy, xx = max(0, y - 3), max(0, z - 3)
        ey, ex = min(valid.shape[0], y + h + 3), min(valid.shape[1], z + b + 3)
        win = (slice(yy, ey), slice(xx, ex))
        local = np.zeros((ey - yy, ex - xx), bool)
        local[y - yy : y - yy + h, z - xx : z - xx + b] = m
        ring = ndi.binary_dilation(local, iterations=3) & ~local & valid[win]
        border = local & ~ndi.binary_erosion(local)
        fg = float(q[w][m].mean())
        bg = float(q[win][ring].mean()) if ring.any() else fg
        contour = float(np.clip(edge[win][border].mean() * 4, 0, 1))
        families = sorted({pool[j]["family"] for j in members[k]})
        peer = max(float(x[j, 7]) for j in members[k])
        support = max(float(x[j, 8]) for j in members[k])
        hole = hole_mask(m)
        hole_score = float((1 - q[w][hole]).mean()) if hole.any() else 0.0
        # A weak new source cannot replace a corroborated roof simply because
        # it generates many threshold variants or overlapping fragments.
        if fg < 0.38 or (
            families == ["lora"]
            and float(uni[w][m].mean()) < 0.40
            and peer < 0.5
        ):
            reject[i] = "weak_or_uncorroborated"
            continue
        if n * gsd[0] * gsd[1] < 15 and (peer < 0.5 and contour < 0.45):
            reject[i] = "tiny_weak"
            continue
        quality = (
            0.42 * fg
            + 0.24 * peer
            + 0.16 * contour
            + 0.13 * max(0, fg - bg)
            + 0.05 * hole_score
        )
        if quality < 0.32:
            reject[i] = "low_quality"
            continue
        raw[i] = quality
        rows.append(
            {
                "candidate_index": i,
                "quality": quality,
                "area_m2": float(n * gsd[0] * gsd[1]),
                "families": families,
                "family_support": support,
                "contour": contour,
                "inside": fg,
                "outside": bg,
            }
        )
        eligible.append(i)
    # Weight by area instead of number of objects. The per-object fixed cost
    # discourages arbitrary splitting without favoring unsupported big masks.
    # Confidence remains bounded; exact overlap constraints remain unchanged.
    if learned is not None:
        from .building_candidate_quality import predict_quality

        raw = predict_quality(learned, x, raw)
    weights = np.zeros(len(pool), float)
    for item in rows:
        i = item["candidate_index"]
        area = item["area_m2"]
        quality = float(raw[i])
        # A roof contributes net supported area plus an edge-quality bonus.
        # Sublinear area weighting reduces the incentive to merge whole blocks.
        utility = (
            max(0.0, quality - 0.30) * np.sqrt(max(area, 1.0) / 30.0) - 0.08
        )
        if utility <= 0:
            reject[i] = "negative_utility"
            continue
        weights[i] = 0.25 + utility
        item["utility"] = float(utility)
        item["quality_used"] = quality
    eligible = [i for i in eligible if weights[i] > 0.25]
    chosen, opt = optimize_conflicts(pool, eligible, weights, exact_nodes=16)
    out = np.zeros(valid.shape, np.int32)
    for j, i in enumerate(chosen, 1):
        w = window(pool[i])
        m = mask(pool[i])
        if (out[w][m] > 0).any():
            raise ValueError("Nonexclusive result.")
        out[w][m] = j
    detail = []
    selected = set(chosen)
    for i, c in enumerate(pool):
        k = (tuple(c["box"]), tuple(c["runs"]))
        rep = by_geometry[k]
        reason = (
            "duplicate_geometry"
            if rep != i
            else reject.get(
                i, "selected" if i in selected else "whole_object_conflict"
            )
        )
        blockers = (
            [j for j in chosen if pair_iou(c, pool[j]) > 0]
            if reason == "whole_object_conflict"
            else []
        )
        detail.append(
            {
                "candidate_index": i,
                "reason": reason,
                "score": float(raw[rep]),
                "blocking_candidates": blockers,
            }
        )
    return out, {
        "selected_indices": chosen,
        "candidate_evidence": rows,
        "dispositions": detail,
        "rejected": dict(
            Counter(d["reason"] for d in detail if d["reason"] != "selected")
        ),
        "optimization": opt,
        "qualified": False,
    }
