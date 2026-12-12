"""Bounded local proposals and independent-evidence active reconstruction.

A strong-overlap neighborhood is proposed from one source at a time. Every
actually intersected incumbent is included whole at commit time. Weak links
therefore cannot force an entire city block into one optimization, or permit
an ownership collision. Reference labels are never inputs.
"""

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from .building_identity_metrics import compact
from .building_urban_fusion import conflict_groups, region_box, topology, hole_mask, local_iou
from .building_upgrade_geometry import checked
from .building_object_competition import clean_candidates, evidence_score


def physical_scale_targets(probability, valid, gsd, *, context_floor=0.60):
    """Experimental roof-size routing; never create finer-than-source detail."""
    if probability.shape != valid.shape or min(gsd) <= 0 or context_floor <= 0:
        raise ValueError("Invalid scale routing fields.")
    native = float(np.sqrt(gsd[0] * gsd[1]))
    labels, _ = ndi.label(valid & (probability >= 0.65))
    spans = []
    for i, w in enumerate(ndi.find_objects(labels), 1):
        if w is None:
            continue
        if (labels[w] == i).sum() < 9:
            continue
        spans.append(
            max(
                (w[0].stop - w[0].start) * gsd[1],
                (w[1].stop - w[1].start) * gsd[0],
            )
        )
    median = float(np.median(spans)) if spans else 0.0
    upper = float(np.percentile(spans, 90)) if spans else 0.0
    largest = float(max(spans, default=0.0))
    detail = max(native, min(2 * native, median / 112.0))
    context = max(
        detail, context_floor, min(3.0, max(upper / 112.0, largest / 180.0))
    )
    return {
        "detail": float(detail),
        "context": float(context),
        "native_gsd_m": native,
        "roof_span_median_m": median,
        "roof_span_p90_m": upper,
        "roof_span_max_m": largest,
        "semantic_components": len(spans),
        "reference_labels_used": False,
    }


def local_views(arrays, families, boxes, w, focus, *, limit=12):
    """Only complete corroborating objects, never truncated synthetic votes."""
    evidence = {}
    for name, source in arrays.items():
        view = source[w]
        ids = np.unique(view[focus & (view > 0)])
        if not len(ids) or len(ids) > limit:
            continue
        keep = []
        for j in ids:
            box = boxes[name][j - 1]
            if all(
                z.start >= q.start and z.stop <= q.stop for z, q in zip(box, w)
            ):
                keep.append(j)
        if len(keep) != len(ids):
            continue
        evidence.setdefault(families[name], []).append(
            compact(np.where(np.isin(view, keep), view, 0))
        )
    return evidence


def scale_fit(span, target):
    """Weak routing preference, not an independent model or accuracy score."""
    if target is None or target <= 0 or span <= 0:
        return 0.0
    px = span / target
    return float(max(0.0, min(1.0, px / 12.0, 180.0 / max(px, 1.0))))


def seeded_partition(
    mask, evidence, probability, gradient, *, minimum_pixels=9
):
    """Synthesize an unseen partition from corroborated seeds and image edges.

    Two independent families must support distinct, spatially matching
    markers. Preserve exactly the incumbent foreground and all its holes.
    """
    families = sorted(evidence)
    candidates = []
    for i, a in enumerate(families):
        for b in families[i + 1 :]:
            for first in evidence[a]:
                for second in evidence[b]:
                    if not 2 <= first.max() <= 8 or not 2 <= second.max() <= 8:
                        continue
                    markers = np.zeros(mask.shape, np.int32)
                    used = set()
                    for j in range(1, int(first.max()) + 1):
                        obj = (first == j) & mask
                        if obj.sum() < minimum_pixels:
                            continue
                        votes = np.unique(second[obj])
                        votes = votes[votes > 0]
                        if not len(votes):
                            continue
                        k = max(
                            votes,
                            key=lambda k: local_iou(obj, (second == k) & mask),
                        )
                        other = (second == k) & mask
                        if int(k) in used or local_iou(obj, other) < 0.50:
                            continue
                        seed = ndi.binary_erosion(obj & other)
                        if seed.sum() < minimum_pixels:
                            seed = obj & other
                        cc, n = ndi.label(seed)
                        if not n:
                            continue
                        areas = np.bincount(cc.ravel())
                        areas[0] = 0
                        seed = cc == int(areas.argmax())
                        if seed.sum() < minimum_pixels or np.any(markers[seed]):
                            continue
                        markers[seed] = len(used) + 1
                        used.add(int(k))
                    if len(used) < 2:
                        continue
                    dist = ndi.distance_transform_edt(mask)
                    cost = (
                        (1.0 - np.clip(probability, 0, 1))
                        + 0.55 * gradient
                        - 0.35 * dist / max(1.0, float(dist.max()))
                    )
                    new = watershed(
                        cost, markers, mask=mask, connectivity=1
                    ).astype(np.int32)
                    if np.array_equal(new > 0, mask) and all(
                        (new == j).sum() >= minimum_pixels
                        and topology(new == j)[0] == 1
                        for j in range(1, int(new.max()) + 1)
                    ):
                        candidates.append(new)
                    if len(candidates) >= 12:
                        return candidates
    return candidates


def local_reconstruct(
    incumbent,
    views,
    fields,
    rgb,
    gsd,
    *,
    view_scales=None,
    max_transactions=2048,
    max_pixels=262144,
    max_objects=12,
):
    """Whole-object atomic edits with bounded strong-subgraph proposals.

    Each proposal receives leave-source-family-out evidence. Weak links are
    allowed to defer a conflicting proposal, but never unrelated components.
    No global model score excludes an otherwise plausible local candidate.
    """
    p, v = fields["probability"], fields["valid"]
    checked(incumbent, p, v, gsd)
    if (
        rgb.shape != (*v.shape, 3)
        or rgb.dtype != np.uint8
        or max_objects > 16
        or max_objects < 2
        or max_transactions < 1
        or max_pixels < 1
    ):
        raise ValueError("Invalid local reconstruction budget.")
    if len(views) > 12:
        raise ValueError("Too many local model views.")
    arrays = {}
    families = {}
    boxes = {}
    filtered = {}
    for name, (family, ids) in sorted(views.items()):
        checked(ids, p, v, gsd)
        # A scene-wide near-full object is not automatically discarded here:
        # use whole local geometry, semantic contradiction and peer evidence.
        cleaned = compact(ids)
        cleaned, reject = clean_candidates(
            cleaned, p, v, gsd, reject_scene_giant=False
        )
        arrays[name] = cleaned
        families[name] = family
        boxes[name] = ndi.find_objects(cleaned)
        filtered[name] = reject
    base = compact(incumbent)
    result = base.copy()
    next_id = int(base.max()) + 1
    gray = rgb.astype(np.float32).mean(2) / 255.0
    gradient = np.clip(
        np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 2.0, 0, 1
    )
    edge = v & ~ndi.binary_erosion(v, border_value=0)
    live_boxes = {
        i: w for i, w in enumerate(ndi.find_objects(base), 1) if w is not None
    }
    proposals = []
    oversize_source_groups = 0
    # Generate local groups using strong associations, and include isolated
    # candidate objects. Re-check ALL weak overlaps against the live partition.
    for name, source in arrays.items():
        seen = set()
        for _, ids in conflict_groups(base, source, fraction=0.25, minimum=9):
            seen.update(ids)
            if len(ids) <= max_objects:
                proposals.append((name, ids))
            else:
                # Keep individual complete proposals; live ownership closure
                # still prevents a partial edit of a large incumbent.
                oversize_source_groups += 1
                proposals.extend((name, (j,)) for j in ids)
        proposals.extend(
            (name, (j,))
            for j, w in enumerate(boxes[name], 1)
            if w is not None and j not in seen
        )
    # Deterministic bounded priority: larger support first within equal groups.
    proposals.sort(key=lambda item: (len(item[1]), item[0], item[1]))
    reject = Counter()
    accept = Counter()
    chosen = Counter()
    events = []
    visited = 0
    deferred = max(0, len(proposals) - max_transactions)
    view_scales = view_scales or {}
    for name, ids in proposals[:max_transactions]:
        visited += 1
        source = arrays[name]
        w0 = region_box([boxes[name][j - 1] for j in ids], v.shape, pad=0)
        nm0 = np.isin(source[w0], ids)
        old_ids = np.unique(result[w0][nm0])
        old_ids = old_ids[old_ids > 0]
        if len(old_ids) > max_objects:
            reject["incumbent_budget"] += 1
            continue
        # Use current full ownership, including previous successful edits.
        # All committed IDs have bounded windows stored below.
        old_boxes = (
            [live_boxes[int(i)] for i in old_ids] if old_ids.size else []
        )
        w = region_box([w0, *old_boxes], v.shape, pad=3)
        if np.prod([q.stop - q.start for q in w]) > max_pixels:
            reject["pixel_budget"] += 1
            continue
        old = compact(np.where(np.isin(result[w], old_ids), result[w], 0))
        proposal = compact(np.where(np.isin(source[w], ids), source[w], 0))
        om = old > 0
        nm = proposal > 0
        if np.array_equal(old, proposal):
            continue
        others = (result[w] > 0) & ~om
        focus = om | nm
        support = v[w] & ndi.binary_dilation(focus, iterations=3) & ~others
        if (focus & edge[w]).any() or (nm & others).any():
            reject["cut_or_collision"] += 1
            continue
        evidence = local_views(
            arrays, families, boxes, w, focus, limit=max_objects
        )
        if len(evidence) < 2 or families[name] not in evidence:
            reject["insufficient_families"] += 1
            continue
        before = evidence_score(old, evidence, p[w], support, gradient[w])
        choices = [("direct", proposal, families[name])]
        if om.any() and old.max() == 1:
            choices.extend(
                ("seeded", a, None)
                for a in seeded_partition(om, evidence, p[w], gradient[w])
            )
        best = None
        for kind, new, origin in choices:
            mask = new > 0
            if np.array_equal(old, new) or np.any(mask & others):
                continue
            if any(
                (mask & hole_mask(old == j)).any()
                for j in range(1, int(old.max()) + 1)
            ):
                reject["existing_hole"] += 1
                continue
            if om.any() and (
                local_iou(om, mask) < 0.58
                or (om & ~mask).sum() > 0.18 * om.sum()
                or any(
                    ((old == j) & mask).sum() < 0.70 * (old == j).sum()
                    for j in range(1, int(old.max()) + 1)
                )
            ):
                reject["foreground_loss"] += 1
                continue
            if any(
                topology(new == j)[0] != 1 for j in range(1, int(new.max()) + 1)
            ):
                reject["disconnected"] += 1
                continue
            after = evidence_score(new, evidence, p[w], support, gradient[w])
            peer = [k for k in after["family_agreement"] if k != origin]
            change = new.max() != old.max()
            required = 0.70 if change else 0.58
            votes = [
                k
                for k in peer
                if after["family_agreement"][k] >= required
                and after["family_agreement"][k]
                >= before["family_agreement"].get(k, 0.0)
                + (0.05 if change else 0.015)
            ]
            if len(votes) < (2 if origin is None else 1):
                reject["identity_evidence"] += 1
                continue
            if after["semantic"] < before["semantic"] - 0.025:
                reject["semantic_regression"] += 1
                continue
            span = max(
                (w[0].stop - w[0].start) * gsd[1],
                (w[1].stop - w[1].start) * gsd[0],
            )
            fit = scale_fit(span, view_scales.get(name))
            gain = after["score"] - before["score"]
            if gain < 0.025:
                reject["score_gain"] += 1
                continue
            rank = gain + 0.01 * fit
            if best is None or rank > best[0]:
                best = (rank, kind, new, gain, votes, fit)
        if best is None:
            continue
        _, kind, new, gain, votes, fit = best
        target = result[w]
        target[om] = 0
        for j, b in enumerate(ndi.find_objects(new), 1):
            if b is None:
                continue
            target[new == j] = next_id
            live_boxes[next_id] = tuple(
                slice(q.start + z.start, q.start + z.stop) for q, z in zip(w, b)
            )
            next_id += 1
        accept[kind] += 1
        chosen[name] += 1
        if len(events) < 256:
            events.append(
                {
                    "source": name,
                    "kind": kind,
                    "gain": gain,
                    "before": int(old.max()),
                    "after": int(new.max()),
                    "independent_votes": votes,
                    "scale_fit": fit,
                }
            )
    result = compact(result)
    checked(result, p, v, gsd)
    return result, {
        "proposals": len(proposals),
        "visited": visited,
        "deferred_budget": deferred,
        "accepted": dict(accept),
        "rejected": dict(reject),
        "selected_sources": dict(chosen),
        "oversize_source_groups_decomposed": oversize_source_groups,
        "input_rejections": filtered,
        "transactions": events,
        "reference_labels_used": False,
        "qualified": False,
    }


def optimize_local_geometry(
    ids, views, fields, rgb, gsd, *, max_pixels=262144, minimum_hole_m2=2.0
):
    """Bounded boundary search and family-local enclosed-hole proposals.

    Geometry changes use raw semantic and image evidence, never labels.
    A hole from two resolutions of the same family is only one vote.
    """
    p, v = fields["probability"], fields["valid"]
    checked(ids, p, v, gsd)
    if (
        rgb.shape != (*v.shape, 3)
        or rgb.dtype != np.uint8
        or minimum_hole_m2 <= 0
    ):
        raise ValueError("Invalid local geometry fields.")
    result = compact(ids)
    original = result.copy()
    gray = rgb.astype(np.float32).mean(2) / 255.0
    grad = np.clip(
        np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 2.0, 0, 1
    )
    edge = v & ~ndi.binary_erosion(v, border_value=0)
    radius = min(3, max(1, int(np.ceil(0.6 / min(gsd)))))
    bd = Counter()

    def energy(mask, q, g):
        outer = mask & ~ndi.binary_erosion(mask)
        return float((2 * q[mask] - 1).sum()) + 0.25 * float(g[outer].sum())

    for j, w0 in enumerate(ndi.find_objects(original), 1):
        if w0 is None:
            continue
        w = region_box([w0], v.shape, pad=radius + 3)
        if np.prod([z.stop - z.start for z in w]) > max_pixels:
            bd["budget"] += 1
            continue
        old = result[w] == j
        if (old & edge[w]).any():
            bd["cut"] += 1
            continue
        others = (result[w] > 0) & ~old
        band = (
            ndi.binary_dilation(old, iterations=radius)
            & v[w]
            & ~others
            & ~hole_mask(old)
        )
        inner = ndi.binary_erosion(old, iterations=radius)
        q = p[w]
        g = grad[w]
        baseline = energy(old, q, g)
        best = old
        gain = 0.0
        for threshold in (0.35, 0.50, 0.65, 0.80):
            new = (inner | (band & (q >= threshold))) & ~others
            if ((new | old) & edge[w]).any() or topology(new) != topology(old):
                continue
            if (
                local_iou(new, old) < 0.88
                or (new ^ old).sum() > 0.12 * old.sum()
            ):
                continue
            # Preserve every old hole pixel, not merely the number of holes.
            if np.any(new & hole_mask(old)):
                continue
            semantic = float(
                (2 * q[new & ~old] - 1).sum() - (2 * q[old & ~new] - 1).sum()
            )
            improvement = energy(new, q, g) - baseline
            if semantic >= 0 and improvement > gain + 1e-6:
                best = new
                gain = improvement
        if gain > 0:
            result[w][old] = 0
            result[w][best] = j
            bd["accepted"] += 1
        else:
            bd["retained"] += 1
    boundary = result.copy()
    arrays = {}
    boxes = {}
    families = {}
    for name, (family, source) in views.items():
        checked(source, p, v, gsd)
        arrays[name] = compact(source)
        boxes[name] = ndi.find_objects(arrays[name])
        families[name] = family
    minimum = max(9, int(np.ceil(minimum_hole_m2 / (gsd[0] * gsd[1]))))
    court = Counter()
    for j, w0 in enumerate(ndi.find_objects(boundary), 1):
        if w0 is None:
            continue
        w = region_box([w0], v.shape, pad=3)
        if np.prod([z.stop - z.start for z in w]) > max_pixels:
            court["budget"] += 1
            continue
        old = result[w] == j
        if (old & edge[w]).any():
            court["cut"] += 1
            continue
        evidence = local_views(arrays, families, boxes, w, old, limit=12)
        family_holes = {}
        for family, alternatives in evidence.items():
            holes = np.zeros(old.shape, bool)
            for alt in alternatives:
                for k in range(1, int(alt.max()) + 1):
                    obj = alt == k
                    if local_iou(obj, old) < 0.40:
                        continue
                    holes |= hole_mask(obj)
            family_holes[family] = holes
        votes = np.zeros(old.shape, np.uint8)
        for h in family_holes.values():
            votes += h
        # Propose both semantic holes and corroborated instance holes; require
        # observed enclosure and a roof ring. Do not fill existing holes.
        interior = ndi.binary_erosion(old) & v[w]
        labels, n = ndi.label(
            interior & ((p[w] <= 0.20) | ((votes >= 2) & (p[w] <= 0.40)))
        )
        for k in range(1, n + 1):
            h = labels == k
            if h.sum() < minimum:
                continue
            court["candidates"] += 1
            ring = ndi.binary_dilation(h, iterations=2) & old & ~h
            opened = old & ~h
            count = sum(
                float(a[h].mean()) >= 0.80 for a in family_holes.values()
            )
            if (
                not ring.any()
                or topology(opened) != (topology(old)[0], topology(old)[1] + 1)
                or h.sum() > 0.35 * old.sum()
                or np.any(ndi.binary_dilation(h) & ~v[w])
                or float(p[w][ring].mean()) < 0.65
            ):
                court["topology_or_support"] += 1
                continue
            colors = rgb[w].astype(np.float32) / 255.0
            inner = np.median(colors[h], axis=0)
            outer = np.median(colors[ring], axis=0)
            chroma = lambda x: x / max(0.03, float(x.sum()))
            contrast = float(np.linalg.norm(inner - outer))
            chromatic = float(np.linalg.norm(chroma(inner) - chroma(outer)))
            ratio = inner / np.maximum(outer, 0.03)
            shadow = (
                inner.mean() < 0.75 * outer.mean()
                and np.std(ratio) / max(0.03, float(ratio.mean())) <= 0.15
                and chromatic < 0.06
            )
            if (shadow and count < 2) or not (
                count >= 2
                or (
                    chromatic >= 0.06
                    and contrast >= 0.12
                    and float(p[w][h].mean()) <= 0.20
                )
            ):
                court["shadow_or_evidence"] += 1
                continue
            result[w][h] = 0
            old = opened
            court["recovered"] += 1
            court["removed_pixels"] += int(h.sum())
    checked(result, p, v, gsd)
    return (
        boundary,
        compact(result),
        {
            "boundary": dict(bd),
            "courtyards": dict(court),
            "reference_labels_used": False,
            "qualified": False,
        },
    )
