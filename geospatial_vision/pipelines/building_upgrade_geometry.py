"""Image-evidence reconstruction, courtyard recovery and bounded risk routing."""

import numpy as np
from scipy import ndimage as ndi

from .building_identity_metrics import compact
from .building_scale_adaptive import guided_partition
from .building_urban_fusion import (
    topology,
    hole_mask,
    local_iou,
    selective_geometry,
    region_box,
)


def checked(ids, probability, valid, gsd):
    if (
        ids.dtype != np.int32
        or valid.dtype != np.bool_
        or ids.shape != valid.shape
        or probability.shape != valid.shape
        or np.any(ids < 0)
        or int(ids.max(initial=0)) > 100000
        or np.any(ids[~valid])
        or not np.isfinite(probability[valid]).all()
        or np.any((probability[valid] < 0) | (probability[valid] > 1))
        or len(gsd) != 2
        or None in gsd
        or not np.isfinite(gsd).all()
        or min(gsd) <= 0
    ):
        raise ValueError("Invalid native-grid geometry evidence.")


def model_health(ids, probability, valid):
    """Reference-free semantic agreement; not measured accuracy or calibration.

    Strong positive and negative evidence is scored separately, so dominant
    background cannot hide a collapsed foreground. Unknowns are excluded.
    """
    fg = (ids > 0) & valid
    hi = valid & (probability >= 0.65)
    lo = valid & (probability <= 0.25)
    n = int(valid.sum())
    area = int(fg.sum())
    high = int(hi.sum())
    low = int(lo.sum())
    recall = float((fg & hi).sum() / high) if high else None
    specificity = float((~fg & lo).sum() / low) if low else None
    pieces = np.bincount(ids[valid].ravel())
    biggest = int(pieces[1:].max(initial=0))
    positive = high >= max(64, 0.03 * n)
    negative = low >= max(64, 0.03 * n)
    flags = []
    if positive and (recall is None or recall < 0.25):
        flags.append("severe_semantic_undercoverage")
    if negative and specificity is not None and specificity < 0.40:
        flags.append("severe_semantic_overcoverage")
    if (
        negative
        and n
        and area / n >= 0.90
        and biggest / max(area, 1) >= 0.85
        and low / n >= 0.10
    ):
        flags.append("near_full_scene_single_object")
    if not positive and high == 0 and negative and area / max(n, 1) > 0.15:
        flags.append("unsupported_background_foreground")
    terms = [
        v
        for v, adequate in ((recall, positive), (specificity, negative))
        if adequate and v is not None
    ]
    score = float(np.mean(terms)) if terms else None
    return {
        "semantic_high_pixels": high,
        "semantic_low_pixels": low,
        "foreground_pixels": area,
        "foreground_fraction": area / max(n, 1),
        "semantic_high_recall": recall,
        "semantic_low_specificity": specificity,
        "largest_instance_fraction": biggest / max(area, 1),
        "instances": int(np.count_nonzero(pieces[1:])),
        "evidence_score": score,
        "severe_flags": flags,
        "usable": not flags,
        "reference_labels_used": False,
        "qualified": False,
    }


def adaptive_sources(pix, sam, context, fast, probability, valid):
    """Choose a viable instance anchor; quarantine strongly contradictory views."""
    sources = {"pix": pix, "sam": sam, "context": context, "semantic": fast}
    health = {
        name: model_health(ids, probability, valid)
        for name, ids in sources.items()
    }
    # Semantic partitions are the last resort when both vector models fail.
    viable = [name for name in ("pix", "sam") if health[name]["usable"]]

    def score(name):
        value = health[name]["evidence_score"]
        return -1.0 if value is None else value

    if viable:
        anchor = viable[0]
        if len(viable) == 2 and score("sam") > score("pix") + 0.08:
            anchor = "sam"
    else:
        anchor = "semantic"
    other = "sam" if anchor == "pix" else "pix"
    secondary = (
        sources[other] if health[other]["usable"] else np.zeros_like(pix)
    )
    coarse = context if health["context"]["usable"] else np.zeros_like(context)
    return (
        sources[anchor],
        secondary,
        coarse,
        {
            "anchor": anchor,
            "health": health,
            "quarantined": [
                name
                for name in ("pix", "sam", "context")
                if not health[name]["usable"]
            ],
            "selection_basis": "reference-free strong semantic evidence; not calibrated accuracy",
        },
    )


def preserve_coverage(
    incumbent, proposal, probability, valid, *, maximum_loss=0.03
):
    """Reject gross semantic regression without using labels or filling old holes."""
    a = model_health(incumbent, probability, valid)
    b = model_health(proposal, probability, valid)
    lost_hole = bool(np.any((proposal > 0) & hole_mask(incumbent > 0)))
    delta = (
        None
        if a["evidence_score"] is None or b["evidence_score"] is None
        else b["evidence_score"] - a["evidence_score"]
    )
    reject = a["usable"] and (
        not b["usable"]
        or (delta is not None and delta < -maximum_loss)
        or lost_hole
    )
    return (incumbent.copy() if reject else proposal), {
        "reverted": bool(reject),
        "incumbent": a,
        "proposal": b,
        "evidence_delta": delta,
        "filled_existing_hole": lost_hole,
    }


def add_supported(primary, secondary, probability, valid, gsd):
    """Keep primary objects; use area and local contrast to admit additions."""
    checked(primary, probability, valid, gsd)
    checked(secondary, probability, valid, gsd)
    result = primary.copy()
    next_id = int(result.max(initial=0)) + 1
    counts = {"added": 0, "overlap_rejected": 0, "support_rejected": 0}
    for j, w in enumerate(ndi.find_objects(secondary), 1):
        if w is None:
            continue
        full = region_box([w], valid.shape, pad=2)
        mask = secondary[full] == j
        if np.any(result[full][mask]):
            counts["overlap_rejected"] += 1
            continue
        area = mask.sum() * gsd[0] * gsd[1]
        ring = ndi.binary_dilation(mask, iterations=2) & ~mask & valid[full]
        mean = float(probability[full][mask].mean())
        contrast = (
            mean - float(probability[full][ring].mean()) if ring.any() else 0.0
        )
        threshold = 0.40 if area < 100 else 0.55
        if (
            mask.sum() < 9
            or mean < threshold
            or contrast < 0.10
            or topology(mask)[0] != 1
            or np.any(mask & hole_mask(primary[full] > 0))
        ):
            counts["support_rejected"] += 1
            continue
        result[full][mask] = next_id
        next_id += 1
        counts["added"] += 1
    return compact(result), counts


def reconstruct_context(
    primary, context, corroborator, probability, valid, gsd, *, minimum_iou=0.72
):
    """Join seam fragments only when a second instance source agrees.

    Neither proximity nor semantic connectivity alone proves building identity.
    Require full-object coverage, bounded foreground change, strong semantic
    support, and a whole-object match from an independent model source.
    """
    for ids in (primary, context, corroborator):
        checked(ids, probability, valid, gsd)
    if not 0.6 <= minimum_iou <= 0.95:
        raise ValueError("Invalid whole-object context agreement.")
    result = primary.copy()
    windows = ndi.find_objects(primary)
    evidence_counts = np.bincount(corroborator.ravel())
    counts = {"reconstructed": 0, "rejected": 0}
    changed = set()
    for j, w in enumerate(ndi.find_objects(context), 1):
        if w is None:
            continue
        mask = context[w] == j
        owners = np.unique(result[w][mask])
        owners = owners[owners > 0]
        if not 2 <= len(owners) <= 32 or any(int(i) in changed for i in owners):
            continue
        full = region_box(
            [w, *[windows[i - 1] for i in owners]], valid.shape, pad=2
        )
        proposal = context[full] == j
        old = np.isin(result[full], owners)
        other = (result[full] > 0) & ~old
        ok = not np.any(proposal & (other | ~valid[full]))
        ok &= (
            topology(proposal)[0] == 1
            and local_iou(old, proposal) >= minimum_iou
        )
        ok &= not np.any(proposal & hole_mask(old))
        ok &= int((old & ~proposal).sum()) <= 0.12 * int(old.sum())
        ok &= int((proposal & ~old).sum()) <= 0.20 * int(old.sum())
        ok &= float(probability[full][proposal].mean()) >= 0.65
        votes = np.unique(corroborator[full][proposal])
        votes = votes[votes > 0]
        agreement = False
        for k in votes:
            # The complete corroborating object must fit inside this window.
            if evidence_counts[k] == (corroborator[full] == k).sum():
                agreement |= (
                    local_iou(proposal, corroborator[full] == k) >= 0.65
                )
        ok &= agreement
        for i in owners:
            obj = result[full] == i
            ok &= int((obj & proposal).sum()) >= 0.85 * int(obj.sum())
        if not ok:
            counts["rejected"] += 1
            continue
        owner = int(owners[0])
        view = result[full]
        view[old] = 0
        view[proposal] = owner
        changed.update(map(int, owners))
        counts["reconstructed"] += 1
    return compact(result), counts


def recover_courtyards(
    ids, probability, valid, rgb, gsd, *, evidence=(), minimum_area_m2=2.0
):
    """Carve enclosed observed low-building regions with independent evidence.

    An interior low score alone is insufficient: require an already open hole
    from another instance view, or a clear image contrast and a strong roof
    ring. Unknown pixels and exterior recesses can never establish a courtyard.
    """
    checked(ids, probability, valid, gsd)
    if (
        rgb.shape != (*valid.shape, 3)
        or rgb.dtype != np.uint8
        or minimum_area_m2 <= 0
    ):
        raise ValueError("Invalid courtyard RGB or minimum area.")
    for source in evidence:
        checked(source, probability, valid, gsd)
    result = ids.copy()
    stats = {
        "candidates": 0,
        "recovered": 0,
        "removed_pixels": 0,
        "rejected": 0,
        "shadow_rejected": 0,
        "corroborated_dark_courtyards": 0,
    }
    minimum = max(9, int(np.ceil(minimum_area_m2 / (gsd[0] * gsd[1]))))
    for j, w in enumerate(ndi.find_objects(ids), 1):
        if w is None:
            continue
        full = region_box([w], valid.shape, pad=1)
        mask = result[full] == j
        # Keep a complete foreground ring and retain all existing holes.
        interior = ndi.binary_erosion(mask) & valid[full]
        low, n = ndi.label(interior & (probability[full] <= 0.20))
        for k in range(1, n + 1):
            candidate = low == k
            size = int(candidate.sum())
            if size < minimum:
                continue
            stats["candidates"] += 1
            ring = (
                ndi.binary_dilation(candidate, iterations=2) & mask & ~candidate
            )
            opened = mask & ~candidate
            old_topology, new_topology = topology(mask), topology(opened)
            ok = (
                ring.any()
                and topology(opened)[0] == 1
                and new_topology[1] == old_topology[1] + 1
                and size <= 0.35 * int(mask.sum())
                and not np.any(ndi.binary_dilation(candidate) & ~valid[full])
                and float(probability[full][ring].mean()) >= 0.65
            )
            votes = sum(
                np.mean(hole_mask(source[full] > 0)[candidate]) >= 0.8
                for source in evidence
            )
            colors = rgb[full].astype(np.float32) / 255.0
            inner = np.median(colors[candidate], axis=0)
            outer = (
                np.median(colors[ring], axis=0) if ring.any() else np.ones(3)
            )
            chroma = lambda color: color / max(float(color.sum()), 0.03)
            chromatic_difference = float(
                np.linalg.norm(chroma(inner) - chroma(outer))
            )
            ratio = inner / np.maximum(outer, 0.03)
            illumination_consistent = (
                float(np.std(ratio) / max(float(np.mean(ratio)), 0.03)) <= 0.15
            )
            shadow_like = (
                float(inner.mean()) < 0.75 * float(outer.mean())
                and illumination_consistent
                and chromatic_difference < 0.06
            )
            # Multiplicative darkening preserves roof chromaticity. A single
            # dark patch or one model hole is insufficient to carve that roof.
            if shadow_like and votes < 2:
                stats["shadow_rejected"] += 1
                ok = False
            contrast = float(np.linalg.norm(inner - outer))
            ok &= votes >= 2 or (
                chromatic_difference >= 0.06
                and (votes >= 1 or contrast >= 0.12)
            )
            if not ok:
                stats["rejected"] += 1
                continue
            result[full][candidate] = 0
            mask = opened
            stats["recovered"] += 1
            stats["corroborated_dark_courtyards"] += int(shadow_like)
            stats["removed_pixels"] += size
    return compact(result), stats


def refine_boundaries(ids, probability, valid, rgb, gsd):
    """Refine only a narrow uncertain band; preserve identity and hole topology."""
    checked(ids, probability, valid, gsd)
    if rgb.dtype != np.uint8 or rgb.shape != (*valid.shape, 3):
        raise ValueError("Invalid boundary RGB.")
    result = ids.copy()
    radius = min(2, max(1, int(np.ceil(0.4 / min(gsd)))))
    gray = rgb.astype(np.float32).mean(2) / 255.0
    gradient = np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 8.0
    stats = {"accepted": 0, "added_pixels": 0, "removed_pixels": 0}
    for j, w in enumerate(ndi.find_objects(ids), 1):
        if w is None:
            continue
        full = region_box([w], valid.shape, pad=radius + 2)
        mask = result[full] == j
        other = (result[full] > 0) & ~mask
        edge = mask & ~ndi.binary_erosion(mask)
        grown = ndi.binary_dilation(mask, iterations=radius)
        addition = (
            grown
            & ~mask
            & valid[full]
            & (probability[full] >= 0.75)
            & ~ndi.binary_dilation(other)
            & ~hole_mask(mask)
            & (gradient[full] < 0.15)
        )
        removal = edge & (probability[full] <= 0.15) & (gradient[full] >= 0.03)
        proposal = (mask | addition) & ~removal
        if (
            not np.any(addition | removal)
            or topology(proposal) != topology(mask)
            or (mask ^ proposal).sum() > 0.12 * mask.sum()
            or np.any(proposal & ~valid[full])
        ):
            continue
        view = result[full]
        view[mask] = 0
        view[proposal] = j
        stats["accepted"] += 1
        stats["added_pixels"] += int(addition.sum())
        stats["removed_pixels"] += int(removal.sum())
    return compact(result), stats


def risk_regions(
    ids,
    other,
    probability,
    valid,
    gsd,
    *,
    maximum_regions=8,
    pixel_budget=None,
    router=None,
    others=None,
):
    """Rank uncertain windows within a hard sum-of-ROI-pixels compute budget."""
    checked(ids, probability, valid, gsd)
    checked(other, probability, valid, gsd)
    if maximum_regions < 0:
        raise ValueError("Negative risk-region allowance.")
    budget = (
        int(valid.size * 0.25) if pixel_budget is None else int(pixel_budget)
    )
    if budget < 0:
        raise ValueError("Negative risk pixel budget.")
    candidates = []
    learned = {}
    if router is not None:
        from .building_risk_model import descriptors, rank_objects

        sources = (
            others
            if others is not None
            else (
                ids,
                other,
                np.zeros_like(ids),
                np.zeros_like(ids),
                np.zeros_like(ids),
            )
        )
        learned = {
            r["instance_id"]: r
            for r in rank_objects(
                descriptors(ids, probability, valid, gsd, sources), router
            )
        }
    other_counts = np.bincount(other.ravel())
    for j, w in enumerate(ndi.find_objects(ids), 1):
        if w is None:
            continue
        full = region_box(
            [w], valid.shape, pad=max(2, min(32, int(np.ceil(3 / min(gsd)))))
        )
        mask = ids[full] == j
        edge = mask & ~ndi.binary_erosion(mask)
        agreement = 0.0
        for k in np.unique(other[full][mask]):
            if k:
                intersection = int((mask & (other[full] == k)).sum())
                agreement = max(
                    agreement,
                    intersection
                    / (int(mask.sum()) + int(other_counts[k]) - intersection),
                )
        weak = float(np.mean(probability[full][edge] < 0.5))
        unknown = bool(np.any(ndi.binary_dilation(mask) & ~valid[full]))
        rank = 0.65 * (1 - agreement) + 0.35 * weak
        prediction = learned.get(j)
        use_model = prediction is not None and prediction["usable"]
        if use_model:
            rank = prediction["failure_probability"]
        if rank < (0.05 if use_model else 0.25):
            continue
        y, x = full[0].start, full[1].start
        h, w0 = full[0].stop - y, full[1].stop - x
        candidates.append(
            {
                "instance_id": j,
                "window": [y, x, h, w0],
                "priority": rank,
                "model_iou": agreement,
                "weak_boundary_fraction": weak,
                "unknown_adjacent": unknown,
                "probability_calibrated": False,
                "routing_method": "region_trained_failure_model"
                if use_model
                else "heuristic_fallback",
                "failure_probability": prediction["failure_probability"]
                if use_model
                else None,
            }
        )
    selected = []
    used = np.zeros(valid.shape, bool)
    consumed = 0
    for item in sorted(
        candidates, key=lambda r: (-r["priority"], r["instance_id"])
    ):
        y, x, h, w = item["window"]
        cost = h * w
        if consumed + cost > budget or len(selected) >= maximum_regions:
            continue
        used[y : y + h, x : x + w] = True
        consumed += cost
        selected.append(item)
    return {
        "regions": selected,
        "selected_pixels": consumed,
        "unique_pixels": int(used.sum()),
        "pixel_budget": budget,
        "candidate_objects": len(candidates),
        "learned_ranked_objects": sum(r["usable"] for r in learned.values()),
        "router_sha256": router["sha256"] if router is not None else None,
        "qualified": False,
    }


def reconstruct(
    pix, sam, context, semantic, rgb, gsd, *, policy=None, router=None
):
    """One shared native-grid pipeline for pilot and full-scene evaluation."""
    valid, p = semantic["valid"], semantic["probability"]
    policy = policy or {}
    if set(policy) - {"context_min_iou", "courtyard_min_area_m2"}:
        raise ValueError("Unknown reconstruction policy parameter.")
    for source in (pix, sam, context):
        checked(source, p, valid, gsd)
    from .building_instances import separate_components

    fast = separate_components(
        valid & (p >= 0.5),
        np.maximum(p, 0),
        seed_distance=max(2, int(round(2 / min(gsd)))),
        graph=True,
    ).astype(np.int32)
    anchor, secondary, coarse, health = adaptive_sources(
        pix, sam, context, fast, p, valid
    )
    base, additions = add_supported(anchor, secondary, p, valid, gsd)
    separated, splits = guided_partition(base, secondary, semantic, support=0.6)
    globally, merges = reconstruct_context(
        separated,
        coarse,
        secondary,
        p,
        valid,
        gsd,
        minimum_iou=policy.get("context_min_iou", 0.72),
    )
    selected, graph = selective_geometry(
        globally, secondary, fast, semantic, gsd, mode="split"
    )
    # Semantic instance boundaries can corroborate separation, but never
    # manufacture unsupported merges from a quarantined vector model.
    selected, semantic_graph = selective_geometry(
        selected, fast, secondary, semantic, gsd, mode="split"
    )
    completed, coverage = add_supported(selected, fast, p, valid, gsd)
    outlined, boundary = refine_boundaries(completed, p, valid, rgb, gsd)
    courtyards, holes = recover_courtyards(
        outlined,
        p,
        valid,
        rgb,
        gsd,
        evidence=(secondary, coarse),
        minimum_area_m2=policy.get("courtyard_min_area_m2", 2.0),
    )
    courtyards, guard = preserve_coverage(anchor, courtyards, p, valid)
    risks = risk_regions(
        courtyards,
        sam,
        p,
        valid,
        gsd,
        router=router,
        others=(pix, sam, context, np.zeros_like(pix), np.zeros_like(pix)),
    )
    checked(courtyards, p, valid, gsd)
    return courtyards, {
        "additions": additions,
        "partition": splits,
        "context": merges,
        "graph": graph,
        "semantic_graph": semantic_graph,
        "source_selection": health,
        "coverage_guard": guard,
        "coverage": coverage,
        "boundary": boundary,
        "courtyards": holes,
        "risk": risks,
        "qualified": False,
    }
