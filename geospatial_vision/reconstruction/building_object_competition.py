"""Bounded object-level competition, conservative transactions and diagnostics.

No reference arrays are accepted. A stable incumbent is never discarded merely
because another model has higher scene-wide semantic agreement. Each connected
overlap component is evaluated against independent model families.
"""

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from .building_identity_metrics import compact
from .building_urban_fusion import hole_mask, topology, region_box, local_iou
from .building_upgrade_geometry import checked, recover_courtyards, refine_boundaries


def partition_agreement(a, b):
    """Soft symmetric one-to-one IoU score: penalizes both merges and splits."""
    x = compact(a)
    y = compact(b)
    na = int(x.max())
    nb = int(y.max())
    if not na or not nb:
        return float(na == nb)
    if max(na, nb) > 64:
        raise ValueError("Local assignment exceeds object budget.")
    ac = np.bincount(x.ravel())
    bc = np.bincount(y.ravel())
    both = (x > 0) & (y > 0)
    overlap = np.bincount(
        (x[both] - 1) * nb + y[both] - 1, minlength=na * nb
    ).reshape(na, nb)
    iou = overlap / np.maximum(
        1, ac[1 : na + 1, None] + bc[None, 1 : nb + 1] - overlap
    )
    i, j = linear_sum_assignment(-iou)
    return float(2 * iou[i, j].sum() / (na + nb))


def instance_edges(ids):
    edge = np.zeros(ids.shape, bool)
    diff = ids[1:] != ids[:-1]
    edge[1:] |= diff & (ids[1:] > 0)
    edge[:-1] |= diff & (ids[:-1] > 0)
    diff = ids[:, 1:] != ids[:, :-1]
    edge[:, 1:] |= diff & (ids[:, 1:] > 0)
    edge[:, :-1] |= diff & (ids[:, :-1] > 0)
    return edge


def evidence_score(ids, families, p, valid, gradient):
    """Score identity consistency, strong semantic support and image edges.

    Multiple resolutions of a model contribute at most one family vote.
    Scores are engineering surrogates, not probabilities or measured IoU.
    """
    fg = ids > 0
    high = valid & (p >= 0.65)
    low = valid & (p <= 0.25)
    terms = []
    if high.any():
        terms.append(float((fg & high).sum() / high.sum()))
    if low.any():
        terms.append(float((~fg & low).sum() / low.sum()))
    semantic = float(np.mean(terms)) if terms else 0.5
    votes = {
        k: max(partition_agreement(ids, v) for v in views)
        for k, views in families.items()
        if views
    }
    agreement = float(np.mean(list(votes.values()))) if votes else 0.0
    edge = instance_edges(ids) & valid
    boundary = float(gradient[edge].mean()) if edge.any() else 0.0
    return {
        "score": 0.65 * agreement + 0.25 * semantic + 0.10 * boundary,
        "family_agreement": votes,
        "semantic": semantic,
        "boundary": boundary,
    }


def overlap_components(arrays):
    """Every overlapping object participates; no low-overlap ownership leak."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        a, b = find(x), find(y)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for k, a in enumerate(arrays):
        for i in np.unique(a[a > 0]):
            find((k, int(i)))
        for j, b in enumerate(arrays[:k]):
            m = (a > 0) & (b > 0)
            if m.any():
                for u, v in np.unique(np.column_stack((a[m], b[m])), axis=0):
                    union((k, int(u)), (j, int(v)))
    groups = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    return sorted(groups.values(), key=lambda nodes: min(nodes))


def clean_candidates(ids, p, valid, gsd, *, reject_scene_giant=True):
    """Remove only strongly contradicted proposals; never modify incumbent."""
    out = ids.copy()
    reject = Counter()
    observed = max(1, int(valid.sum()))
    for j, w in enumerate(ndi.find_objects(ids), 1):
        if w is None:
            continue
        m = ids[w] == j
        n = int(m.sum())
        if n < 9:
            reason = "tiny"
        elif (
            reject_scene_giant
            and n >= 0.90 * observed
            and float((p[w][m] <= 0.25).mean()) >= 0.10
        ):
            reason = "near_full_scene_object"
        elif (
            float(p[w][m].mean()) < 0.35
            or float((p[w][m] <= 0.25).mean()) > 0.60
        ):
            reason = "semantic_contradiction"
        elif topology(m)[0] != 1:
            reason = "disconnected"
        else:
            continue
        out[w][m] = 0
        reject[reason] += 1
    return compact(out), dict(reject)


def compete(
    incumbent,
    views,
    fields,
    rgb,
    gsd,
    *,
    margin=0.035,
    max_nodes=48,
    max_pixels=1_048_576,
):
    """Local whole-object alternatives, not global model replacement.

    views maps a unique name to (independent family, native int32 array).
    All proposals are immutable full objects. Ambiguous, cut, oversized,
    weakly corroborated, or colliding groups retain their incumbent.
    """
    valid, p = fields["valid"], fields["probability"]
    checked(incumbent, p, valid, gsd)
    if (
        rgb.shape != (*valid.shape, 3)
        or rgb.dtype != np.uint8
        or not 0 < margin < 0.5
    ):
        raise ValueError("Invalid object competition inputs.")
    if len(views) > 12 or max_nodes > 64 or max_nodes < 2 or max_pixels < 1:
        raise ValueError("Object competition budget exceeded.")
    keys = ["incumbent", *views]
    families = [None, *[v[0] for v in views.values()]]
    arrays = [compact(incumbent)]
    rejected_inputs = {}
    for name, (_, ids) in views.items():
        checked(ids, p, valid, gsd)
        cleaned, rejected = clean_candidates(ids, p, valid, gsd)
        arrays.append(cleaned)
        rejected_inputs[name] = rejected
    boxes = [ndi.find_objects(a) for a in arrays]
    gray = rgb.astype(np.float32).mean(2) / 255.0
    gradient = np.clip(
        np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 2.0, 0, 1
    )
    cut_edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    result = arrays[0].copy()
    next_id = int(result.max()) + 1
    rejected = Counter()
    accepted = Counter()
    source_counts = Counter()
    diagnostics = []
    groups = overlap_components(arrays)
    for nodes in groups:
        if len(nodes) > max_nodes:
            rejected["component_budget"] += 1
            continue
        w = region_box([boxes[k][i - 1] for k, i in nodes], valid.shape, pad=3)
        if np.prod([z.stop - z.start for z in w]) > max_pixels:
            rejected["pixel_budget"] += 1
            continue
        members = {}
        for k, i in nodes:
            members.setdefault(k, []).append(i)
        local = {
            k: compact(np.where(np.isin(arrays[k][w], ids), arrays[k][w], 0))
            for k, ids in members.items()
        }
        old = local.get(0, np.zeros(p[w].shape, np.int32))
        oldmask = old > 0
        others = (result[w] > 0) & ~np.isin(result[w], members.get(0, []))
        evidence = {}
        for k, a in local.items():
            if k:
                evidence.setdefault(families[k], []).append(a)
        # Restrict semantic/edge scoring to the actual conflict neighborhood.
        union = np.logical_or.reduce([a > 0 for a in local.values()])
        support = valid[w] & ndi.binary_dilation(union, iterations=3) & ~others
        if not support.any():
            rejected["empty_support"] += 1
            continue
        initial = evidence_score(old, evidence, p[w], support, gradient[w])
        choices = []
        for k, new in local.items():
            if k == 0 or not new.any() or np.array_equal(old, new):
                continue
            nm = new > 0
            if (nm & others).any():
                rejected["collision"] += 1
                continue
            if ((oldmask | nm) & cut_edge[w]).any():
                rejected["cut_or_unknown"] += 1
                continue
            if (nm & hole_mask(oldmask)).any() or any(
                (nm & hole_mask(old == i)).any()
                for i in range(1, int(old.max()) + 1)
            ):
                rejected["existing_hole"] += 1
                continue
            if oldmask.any():
                if (
                    local_iou(oldmask, nm) < 0.55
                    or (oldmask & ~nm).sum() > 0.18 * oldmask.sum()
                ):
                    rejected["foreground_loss"] += 1
                    continue
                # Never erase an incumbent object entirely without identity evidence.
                if any(
                    ((old == i) & nm).sum() < 0.70 * (old == i).sum()
                    for i in range(1, int(old.max()) + 1)
                ):
                    rejected["lost_incumbent"] += 1
                    continue
            if any(
                topology(new == j)[0] != 1 for j in range(1, int(new.max()) + 1)
            ):
                rejected["disconnected"] += 1
                continue
            score = evidence_score(new, evidence, p[w], support, gradient[w])
            independent = [
                v
                for family, v in score["family_agreement"].items()
                if family != families[k]
            ]
            if not independent or max(independent) < (
                0.70 if new.max() != old.max() else 0.60
            ):
                rejected["independent_identity"] += 1
                continue
            # For split/merge, require independent one-to-one agreement AND
            # better partition support, not mere improvement in pixel coverage.
            if new.max() != old.max():
                improvement = max(
                    score["family_agreement"][family]
                    - initial["family_agreement"].get(family, 0.0)
                    for family in score["family_agreement"]
                    if family != families[k]
                )
                if improvement < 0.08:
                    rejected["identity_change_not_supported"] += 1
                    continue
            if score["semantic"] < initial["semantic"] - 0.025:
                rejected["semantic_regression"] += 1
                continue
            if score["score"] < initial["score"] + margin:
                rejected["insufficient_gain"] += 1
                continue
            choices.append((score["score"], k, new, score))
        if not choices:
            rejected["retain_incumbent"] += 1
            continue
        choices.sort(key=lambda q: (-q[0], keys[q[1]]))
        value, k, new, score = choices[0]
        # Two distinct near-tied shapes are ambiguity, not an excuse to switch.
        if (
            len(choices) > 1
            and value - choices[1][0] < 0.01
            and partition_agreement(new, choices[1][2]) < 0.85
        ):
            rejected["ambiguous_alternatives"] += 1
            continue
        target = result[w]
        target[np.isin(target, members.get(0, []))] = 0
        for j in range(1, int(new.max()) + 1):
            target[new == j] = next_id
            next_id += 1
        kind = (
            "addition"
            if not oldmask.any()
            else "split"
            if new.max() > old.max()
            else "merge"
            if new.max() < old.max()
            else "replacement"
        )
        accepted[kind] += 1
        source_counts[keys[k]] += 1
        if len(diagnostics) < 256:
            diagnostics.append(
                {
                    "source": keys[k],
                    "kind": kind,
                    "before": int(old.max()),
                    "after": int(new.max()),
                    "score_gain": value - initial["score"],
                    "family_agreement": score["family_agreement"],
                }
            )
    result = compact(result)
    checked(result, p, valid, gsd)
    return result, {
        "components": len(groups),
        "accepted": dict(accepted),
        "rejected": dict(rejected),
        "accepted_sources": dict(source_counts),
        "input_rejections": rejected_inputs,
        "transactions": diagnostics,
        "reference_labels_used": False,
        "qualified": False,
    }


def refine_objects(ids, views, fields, rgb, gsd):
    """Separate boundary and courtyard stages; retain identity and support."""
    p, v = fields["probability"], fields["valid"]
    boundary, bd = refine_boundaries(ids, p, v, rgb, gsd)
    # Compare each actual instance and revert boundary edits independently.
    result = ids.copy()
    accepted = rejected = 0
    # refine_boundaries compacts, so match via overlap rather than ID value.
    boxes = ndi.find_objects(ids)
    for j, w in enumerate(boxes, 1):
        if w is None:
            continue
        full = region_box([w], v.shape, pad=4)
        old = ids[full] == j
        candidates = np.unique(boundary[full][old])
        candidates = candidates[candidates > 0]
        if len(candidates) != 1:
            rejected += 1
            continue
        new = boundary[full] == candidates[0]
        if np.array_equal(old, new):
            continue
        if (
            (new & (result[full] > 0) & ~old).any()
            or topology(new) != topology(old)
            or local_iou(old, new) < 0.90
        ):
            rejected += 1
            continue
        gain = new & ~old
        loss = old & ~new
        if (
            float((2 * p[full][gain] - 1).sum() - (2 * p[full][loss] - 1).sum())
            <= 0
        ):
            rejected += 1
            continue
        result[full][old] = 0
        result[full][new] = j
        accepted += 1
    # Only one view per independent family may vote on a shadow-like hole.
    from .building_upgrade_geometry import model_health

    family = {}
    scores = {}
    for _, (name, source) in views.items():
        cleaned, _ = clean_candidates(source, p, v, gsd)
        health = model_health(cleaned, p, v)
        score = health["evidence_score"]
        if (
            health["usable"]
            and score is not None
            and score > scores.get(name, -1.0)
        ):
            family[name] = cleaned
            scores[name] = score
    court, cd = recover_courtyards(
        result, p, v, rgb, gsd, evidence=tuple(family.values())
    )
    return (
        result,
        court,
        {
            "boundary": {
                "proposed": bd,
                "accepted_objects": accepted,
                "rejected_objects": rejected,
            },
            "courtyards": cd,
            "independent_families": list(family),
        },
    )
