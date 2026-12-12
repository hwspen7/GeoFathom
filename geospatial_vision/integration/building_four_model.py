"""Four-family complementary evidence; no labels enter proposal generation.

All masks remain independently available to the oracle. LoRA is a supplemental
source, not an unconditional replacement for the prior geometry models.
"""

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from .building_candidate_pool import (
    candidate,
    mask,
    window,
    from_ids,
    validate_pool,
    pair_iou,
    features,
    optimize_conflicts,
    MAX_CANDIDATES,
    MAX_MASK_PIXELS,
)
from .building_instances import separate_components
from .building_urban_fusion import hole_mask, topology

POLICY = {
    "thresholds": [0.35, 0.5, 0.65],
    "minimum_pixels": 9,
    "small_area_m2": [15.0, 100.0],
    "lora_max_weight": 0.30,
    "max_new": 512,
    "max_overlap_repairs": 128,
    "max_repair_fraction": 0.04,
    "seed_distance": 6,
}


def evidence(uni, lora, valid):
    if valid.ndim != 2 or valid.dtype != np.bool_:
        raise ValueError("Expected boolean native support.")
    for p in (uni, lora):
        if (
            p.shape != valid.shape
            or not np.isfinite(p[valid]).all()
            or np.any((p[valid] < 0) | (p[valid] > 1))
        ):
            raise ValueError("Invalid semantic evidence on native support.")
    a = np.where(valid, uni, 0).astype(np.float32)
    b = np.where(valid, lora, 0).astype(np.float32)
    delta = np.abs(a - b)
    # Use the supplemental model conservatively; disagreements remain visible.
    w = POLICY["lora_max_weight"] * (1 - delta)
    return np.where(valid, a + w * (b - a), 0), delta


def append_unique(pool, new, shape, limit=512):
    """Deduplicate identical masks only within a source; retain attribution."""
    used = validate_pool(pool, shape)
    keys = {(c["source"], tuple(c["box"]), tuple(c["runs"])) for c in pool}
    accepted = []
    rejected = Counter()
    for c in new:
        key = (c["source"], tuple(c["box"]), tuple(c["runs"]))
        if key in keys:
            rejected["duplicate"] += 1
            continue
        n = c["box"][2] * c["box"][3]
        if (
            len(accepted) >= limit
            or len(pool) + len(accepted) >= MAX_CANDIDATES
            or used + n > MAX_MASK_PIXELS
        ):
            rejected["capacity"] += 1
            continue
        keys.add(key)
        used += n
        accepted.append(c)
    return accepted, dict(rejected)


def proposals(base, uni, lora, valid, gsd):
    """Independent dense partitions, plus corroborated small-object hypotheses.

    No minimum overlap with the existing union: an inaccurate covering roof
    must not suppress a viable small object. Existing candidates are unchanged.
    """
    q = lora["probability"]
    fused, delta = evidence(uni, q, valid)
    if min(gsd) <= 0 or not np.isfinite(gsd).all():
        raise ValueError("Known positive native GSD required.")
    if valid.size > 1_048_576:
        raise ValueError("Proposal experiment exceeds native ROI budget.")
    boundary = lora["boundary"]
    distance = lora["distance"]
    if any(
        a.shape != valid.shape or not np.isfinite(a[valid]).all()
        for a in (boundary, distance)
    ):
        raise ValueError("Invalid LoRA auxiliary heads.")
    new = []
    for threshold in POLICY["thresholds"]:
        # Preserve independently generated components and watershed alternatives.
        observed = valid & (q >= threshold)
        for mode in ("connected", "adaptive"):
            ids = (
                ndi.label(observed)[0]
                if mode == "connected"
                else separate_components(
                    observed,
                    q,
                    boundary,
                    distance,
                    seed_distance=6,
                    adaptive=True,
                )
            )
            for c in from_ids(ids, "lora", f"lora-{mode}-{threshold:.2f}"):
                if mask(c).sum() >= 9:
                    new.append(c)
    # Native-grid small candidates: independently supported threshold islands.
    # Semantic consensus is used for admission, not for shifting masks.
    for threshold in (0.50, 0.65, 0.80):
        ids = ndi.label(valid & (q >= threshold))[0]
        for c in from_ids(ids, "lora", f"lora-small-{threshold:.2f}"):
            w = window(c)
            m = mask(c)
            area = m.sum() * gsd[0] * gsd[1]
            if (
                15 <= area < 100
                and m.sum() >= 9
                and q[w][m].mean() >= 0.65
                and uni[w][m].mean() >= 0.35
            ):
                new.append(c)

    # Allocate capacity to small buildings and diverse thresholds before larger
    # redundant masks. No reference-dependent ranking.
    def rank(c):
        m = mask(c)
        w = window(c)
        return (
            not c["source"].startswith("lora-small"),
            -float(q[w][m].mean()),
            c["source"],
            tuple(c["box"]),
        )

    accepted, limits = append_unique(
        base, sorted(new, key=rank), valid.shape, POLICY["max_new"]
    )
    return (
        accepted,
        fused,
        delta,
        {
            "proposed": len(new),
            "accepted": len(accepted),
            "limits": limits,
            "sources": dict(Counter(c["source"] for c in accepted)),
        },
    )


def conflict_alternatives(pool, uni, lora, valid):
    """Offer bounded, topology-preserving repairs for slight mask overlaps.

    Original alternatives remain in the pool. Never cut a courtyard, split an
    object, or erase a large fraction just to fit a neighboring candidate.
    """
    new = []
    seen = set()
    bins = {}
    checks = 0
    for i, c in enumerate(pool):
        y, x, h, w = c["box"]
        keys = [
            (a, b)
            for a in range(y // 128, (y + h - 1) // 128 + 1)
            for b in range(x // 128, (x + w - 1) // 128 + 1)
        ]
        neighbors = {j for k in keys for j in bins.get(k, ())}
        for j in sorted(neighbors):
            checks += 1
            if checks > 50000 or len(new) >= POLICY["max_overlap_repairs"]:
                return new, {"pair_checks": checks, "budget_reached": True}
            if c["family"] == pool[j]["family"]:
                continue
            if pair_iou(c, pool[j]) == 0:
                continue
            for a, b in ((i, j), (j, i)):
                ca, cb = pool[a], pool[b]
                ma = mask(ca)
                mb = mask(cb)
                ay, ax, ah, aw = ca["box"]
                by, bx, bh, bw = cb["box"]
                y0, x0 = max(ay, by), max(ax, bx)
                y1, x1 = min(ay + ah, by + bh), min(ax + aw, bx + bw)
                sa = (slice(y0 - ay, y1 - ay), slice(x0 - ax, x1 - ax))
                sb = (slice(y0 - by, y1 - by), slice(x0 - bx, x1 - bx))
                overlap = np.zeros(ma.shape, bool)
                overlap[sa] = ma[sa] & mb[sb]
                n = int(overlap.sum())
                if not n or n > POLICY["max_repair_fraction"] * ma.sum():
                    continue
                edge = ma & ~ndi.binary_erosion(ma)
                if (overlap & ~edge).any():
                    continue
                # Keep all existing hole interiors and their enclosing rings.
                old_holes = hole_mask(ma)
                if (overlap & ndi.binary_dilation(old_holes)).any():
                    continue
                repaired = ma & ~overlap
                if (
                    repaired.sum() < 9
                    or topology(repaired) != topology(ma)
                    or not np.array_equal(hole_mask(repaired), old_holes)
                ):
                    continue
                win = window(ca)
                p = np.maximum(uni[win], lora[win])
                if p[overlap].mean() > p[repaired].mean() + 0.05:
                    continue
                alt = candidate(
                    repaired,
                    offset=(ay, ax),
                    family=ca["family"],
                    source=ca["source"] + "-edge-repair",
                    representation="generated",
                    metadata={"parent": a, "neighbor": b, "removed_pixels": n},
                )
                key = (alt["source"], tuple(alt["box"]), tuple(alt["runs"]))
                if key not in seen:
                    new.append(alt)
                    seen.add(key)
                if len(new) >= POLICY["max_overlap_repairs"]:
                    break
            if len(new) >= POLICY["max_overlap_repairs"]:
                break
        for k in keys:
            bins.setdefault(k, []).append(i)
        if len(new) >= POLICY["max_overlap_repairs"]:
            break
    return new, {
        "pair_checks": checks,
        "budget_reached": len(new) >= POLICY["max_overlap_repairs"],
    }


def select(pool, uni, lora, valid, rgb, gsd, *, dual=True):
    """Whole-object competition using independent support, local contrast and topology."""
    fused, delta = evidence(uni, lora, valid)
    p = fused if dual else np.where(valid, uni, 0)
    x = features(pool, p, valid, rgb, gsd)
    scores = np.zeros(len(pool), float)
    eligible = []
    rejected = Counter()
    details = []
    for i, c in enumerate(pool):
        w = window(c)
        m = mask(c)
        n = int(m.sum())
        if n < 9 or (m & ~valid[w]).any() or topology(m)[0] != 1:
            rejected["invalid_or_tiny"] += 1
            continue
        y, z, h, b = c["box"]
        yy, xx = max(0, y - 2), max(0, z - 2)
        ey, ex = min(valid.shape[0], y + h + 2), min(valid.shape[1], z + b + 2)
        local = np.zeros((ey - yy, ex - xx), bool)
        local[y - yy : y - yy + h, z - xx : z - xx + b] = m
        ext = (slice(yy, ey), slice(xx, ex))
        ring = ndi.binary_dilation(local, iterations=2) & ~local & valid[ext]
        u = float(uni[w][m].mean())
        l = float(lora[w][m].mean()) if dual else u
        # Maximum evidence is only used for admission with minimum cross-source
        # support; score retains the conservative fusion and peer agreement.
        q = float(p[w][m].mean())
        peer = float(x[i, 7])
        contrast = q - float(p[ext][ring].mean()) if ring.any() else 0.0
        holes = hole_mask(m)
        hole_support = float((1 - p[w][holes]).mean()) if holes.any() else 0.0
        agreement = float((1 - delta[w][m]).mean()) if dual else 1.0
        if q < 0.35 or (x[i, 2] > 0.6 and peer < 0.5):
            rejected["weak_evidence"] += 1
            continue
        if c["family"] == "lora" and (u < 0.30 or l < 0.55) and peer < 0.5:
            rejected["uncorroborated_lora"] += 1
            continue
        # Preserve genuinely small candidates with corroboration; avoid rewarding
        # mere quantity of low-quality fragments in the conflict objective.
        if n * gsd[0] * gsd[1] < 15 and peer < 0.5:
            rejected["tiny_unconfirmed"] += 1
            continue
        score = (
            0.38 * q
            + 0.32 * peer
            + 0.10 * x[i, 4]
            + 0.12 * np.clip(contrast, 0, 1)
            + 0.05 * agreement
            + 0.03 * hole_support
        )
        if c["source"].endswith("-edge-repair"):
            score -= 0.015
        if score < 0.30:
            rejected["low_utility"] += 1
            continue
        scores[i] = float(score)
        eligible.append(i)
        details.append(
            {
                "candidate_index": i,
                "score": float(score),
                "unibuild": u,
                "lora": l if dual else None,
                "peer_iou": peer,
                "local_contrast": contrast,
                "hole_support": hole_support,
            }
        )
    chosen, optimization = optimize_conflicts(
        pool, eligible, scores, exact_nodes=16
    )
    out = np.zeros(valid.shape, np.int32)
    for j, i in enumerate(chosen, 1):
        w = window(pool[i])
        m = mask(pool[i])
        if (out[w][m] > 0).any():
            raise ValueError("Overlapping selected instances.")
        out[w][m] = j
    return out, {
        "selected_indices": chosen,
        "rejected": dict(rejected),
        "optimization": optimization,
        "candidate_evidence": details,
        "qualified": False,
    }
