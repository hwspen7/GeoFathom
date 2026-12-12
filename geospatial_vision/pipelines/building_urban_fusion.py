"""Conservative local conflict-graph editing of a stable geometry partition.

All decisions use prediction evidence only; physical area is optional. Never
force a Manhattan shape, erase a courtyard, or replace a whole scene's model.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from .building_object_fusion import validate_fields
from .building_identity_metrics import compact


def topology(mask):
    padded = np.pad(mask, 1)
    return (
        int(ndi.label(padded)[1]),
        int(ndi.label(~padded, structure=np.ones((3, 3), bool))[1] - 1),
    )


def region_box(windows, shape, pad=1):
    return tuple(
        slice(
            max(0, min(w[d].start for w in windows) - pad),
            min(shape[d], max(w[d].stop for w in windows) + pad),
        )
        for d in range(2)
    )


def conflict_groups(a, b, *, fraction=0.12, minimum=3):
    """Bipartite components using intersection relative to either object.

    Thin accidental contacts are not evidence of identity. All actual overlap
    is still checked at commit time, including contacts below this threshold.
    """
    aa = np.bincount(a.ravel())
    bb = np.bincount(b.ravel())
    both = (a > 0) & (b > 0)
    pairs, n = np.unique(
        np.column_stack((a[both], b[both])), axis=0, return_counts=True
    )
    adj = {}
    for (i, j), k in zip(pairs, n):
        if k < minimum or k / min(aa[i], bb[j]) < fraction:
            continue
        u = (0, int(i))
        v = (1, int(j))
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    groups = []
    seen = set()
    for node in sorted(adj):
        if node in seen:
            continue
        stack = [node]
        seen.add(node)
        parts = [[], []]
        while stack:
            u = stack.pop()
            parts[u[0]].append(u[1])
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        groups.append(tuple(tuple(sorted(p)) for p in parts))
    return groups


def hole_mask(mask):
    # Match foreground 4-connectivity with background 8-connectivity.
    return ndi.binary_fill_holes(mask, structure=np.ones((3, 3), bool)) & ~mask


def partition_energy(a, b, p):
    gain = (b > 0) & (a == 0)
    loss = (a > 0) & (b == 0)
    return (
        float((2 * p[gain] - 1).sum() - (2 * p[loss] - 1).sum()),
        int(gain.sum()),
        int(loss.sum()),
    )


def local_iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def boundary_support(mask, p):
    edge = mask & ~ndi.binary_erosion(mask)
    outside = ndi.binary_dilation(mask) & ~mask
    return (
        float(p[edge].mean() - (p[outside].mean() if outside.any() else 0.0))
        if edge.any()
        else 0.0
    )


def selective_geometry(
    base, pix, fast, fields, gsd=(None, None), *, mode="balanced"
):
    """Transactional 1:1 replacement and guarded split/merge of local conflicts.

    Geometric proposals are complete objects, not clipped to an incumbent.
    Distinct semantic instances can corroborate a split, but an unsupported
    many-to-one merge is never allowed. Reference geometry is not an input.
    """
    valid, p = validate_fields([base, pix, fast], fields)
    if mode not in ("strict", "balanced", "split"):
        raise ValueError("Unknown urban fusion policy.")
    if len(gsd) != 2 or (
        None not in gsd and (not np.isfinite(gsd).all() or min(gsd) <= 0)
    ):
        raise ValueError("Invalid GSD.")
    a = compact(base)
    b = compact(pix)
    s = compact(fast)
    out = a.copy()
    next_id = int(a.max()) + 1
    aw, bw = ndi.find_objects(a), ndi.find_objects(b)
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    stats = {
        "accepted_one_to_one": 0,
        "accepted_split": 0,
        "accepted_merge": 0,
        "rejected": {},
        "lost_pixels": 0,
        "gained_pixels": 0,
    }

    def reject(reason):
        stats["rejected"][reason] = stats["rejected"].get(reason, 0) + 1

    for ai, bi in conflict_groups(a, b):
        if max(len(ai), len(bi)) > 8 or len(ai) > 1 and len(bi) > 1:
            reject("ambiguous_graph")
            continue
        w = region_box(
            [aw[i - 1] for i in ai] + [bw[j - 1] for j in bi], valid.shape
        )
        old = np.where(np.isin(a[w], ai), a[w], 0)
        new = np.where(np.isin(b[w], bi), b[w], 0)
        om = old > 0
        nm = new > 0
        if len(ai) == len(bi) == 1 and np.array_equal(om, nm):
            continue
        if not om.any() or not nm.any():
            reject("empty")
            continue
        if np.any(nm & (out[w] > 0) & ~np.isin(out[w], ai)):
            reject("external_collision")
            continue
        # Guard any courtyard, even when a different hole might replace it.
        if np.any(nm & hole_mask(om)) or np.any(om & hole_mask(nm)):
            reject("courtyard_change")
            continue
        if any(topology(new == j)[0] != 1 for j in bi):
            reject("disconnected_proposal")
            continue
        iou = local_iou(om, nm)
        energy, gain, loss = partition_energy(old, new, p[w])
        total = int(om.sum())
        minimum_iou = 0.72 if mode == "strict" else 0.58
        if iou < minimum_iou or loss > total * (
            0.12 if mode == "strict" else 0.22
        ):
            reject("coverage")
            continue
        if (
            energy < -(0.008 if mode == "strict" else 0.025) * total
            or p[w][nm].mean() < 0.5
        ):
            reject("semantic_energy")
            continue
        if np.any((om ^ nm) & ~valid[w]):
            reject("unknown")
            continue
        # Avoid modifying shapes clipped by image or unknown support: there
        # is no complete shape evidence in these pixels.
        if np.any((om | nm) & edge[w]):
            reject("edge_or_unknown")
            continue
        if len(ai) == len(bi) == 1:
            if topology(om) != topology(nm):
                reject("topology")
                continue
            # Boundary evidence must not substantially deteriorate.
            if boundary_support(nm, p[w]) + (
                0.02 if mode == "strict" else 0.06
            ) < boundary_support(om, p[w]):
                reject("boundary")
                continue
            kind = "one_to_one"
        elif mode != "split":
            reject("non_bijective")
            continue
        elif len(ai) == 1:
            # Require a distinct strong semantic-instance match for every
            # split child; a small shard cannot become a new building.
            used = set()
            ok = True
            for j in bi:
                child = new == j
                if child.sum() < max(9, 0.12 * total):
                    ok = False
                    break
                ids, counts = np.unique(s[w][child], return_counts=True)
                positives = ids > 0
                if not positives.any():
                    ok = False
                    break
                k = int(ids[positives][np.argmax(counts[positives])])
                support = local_iou(child, s[w] == k)
                if k in used or support < 0.50:
                    ok = False
                    break
                used.add(k)
            if not ok:
                reject("unsupported_split")
                continue
            kind = "split"
        else:
            # Merge only when one semantic object covers the proposal AND
            # the incumbent fragments are disconnected with a genuine gap.
            # Touching neighboring buildings are never merged.
            if topology(om)[0] != len(ai):
                reject("touching_merge")
                continue
            ids, counts = np.unique(s[w][nm], return_counts=True)
            positives = ids > 0
            if not positives.any():
                reject("unsupported_merge")
                continue
            k = int(ids[positives][np.argmax(counts[positives])])
            if local_iou(nm, s[w] == k) < 0.75 or iou < 0.80 or energy < 0:
                reject("unsupported_merge")
                continue
            kind = "merge"
        # Atomic replacement: no change on rejection, no collision.
        target = out[w]
        target[np.isin(target, ai)] = 0
        for index, j in enumerate(bi):
            owner = ai[0] if index == 0 else next_id
            if index:
                next_id += 1
            target[new == j] = owner
        stats["accepted_" + kind] += 1
        stats["lost_pixels"] += loss
        stats["gained_pixels"] += gain
    if np.any((out > 0) & ~valid):
        raise ValueError("Urban fusion exceeded valid image support.")
    return compact(out), stats


def recover_coverage(primary, fast, fields, gsd=(None, None), *, support=0.85):
    """Add full disjoint semantic objects; bounded topology-safe local additions.

    Preserve all primary ownership, including tiny objects. Do not equate
    visible area with full building area at a crop boundary.
    """
    valid, p = validate_fields([primary, fast], fields)
    if not 0.5 <= support <= 1:
        raise ValueError("Invalid recovery support.")
    out = primary.copy()
    added = 0
    extended = 0
    rejected = 0
    next_id = int(out.max()) + 1
    areas = np.bincount(out.ravel())
    if len(gsd) != 2 or (
        None not in gsd and (not np.isfinite(gsd).all() or min(gsd) <= 0)
    ):
        raise ValueError("Invalid physical scale.")
    physical = None not in gsd
    protected = hole_mask(primary > 0)
    owner_windows = ndi.find_objects(primary)
    # Large complete buildings are prioritized, not tiny high-confidence specks.
    items = ndi.find_objects(fast)
    candidates = []
    for j, w in enumerate(items, 1):
        if w is None:
            continue
        m = fast[w] == j
        candidates.append((int(m.sum()), j, w))
    for size, j, w0 in sorted(candidates, key=lambda x: (-x[0], x[1])):
        w = region_box([w0], out.shape, pad=1)
        m = fast[w] == j
        remaining = m & (out[w] == 0) & (p[w] >= support)
        if not remaining.any():
            continue
        owners = np.unique(out[w][m])
        owners = owners[owners > 0]
        if not len(owners):
            if (
                size >= 9
                and p[w][m].mean() >= support
                and topology(m)[0] == 1
                and not np.any(m & protected[w])
            ):
                out[w][m] = next_id
                next_id += 1
                added += 1
            continue
        if len(owners) != 1 or owners[0] >= len(areas):
            rejected += 1
            continue
        owner = int(owners[0])
        # Work in whole owner bounding box and allow only adjacent additions.
        own_window = owner_windows[owner - 1]
        full = region_box([own_window, w], out.shape, pad=1)
        own = out[full] == owner
        patch = fast[full] == j
        candidate = (
            patch & (out[full] == 0) & (p[full] >= support) & valid[full]
        )
        distance = ndi.distance_transform_edt(
            ~own, sampling=(gsd[1], gsd[0]) if physical else None
        )
        candidate &= distance <= (0.5 if physical else 2.0)
        # Reject expansions adjacent to any other owner and preserve courtyard.
        other = (out[full] > 0) & ~own
        candidate &= (
            ~ndi.binary_dilation(other) & ~hole_mask(own) & ~protected[full]
        )
        cc, n = ndi.label(candidate)
        for k in range(1, n + 1):
            q = cc == k
            if not np.any(ndi.binary_dilation(q) & own):
                continue
            if q.sum() + own.sum() > 0.12 * areas[owner] + areas[owner]:
                continue
            if topology(own | q) != topology(own):
                continue
            out[full][q] = owner
            own |= q
            extended += int(q.sum())
            owner_windows[owner - 1] = full
    if not np.array_equal(out[primary > 0], primary[primary > 0]):
        raise ValueError("Recovery altered original ownership.")
    return out, {
        "isolated_additions": added,
        "extended_pixels": extended,
        "rejected": rejected,
    }
