"""Loss-preserving, bounded independent candidate masks and oracle diagnostics.

Candidate ownership is not resolved at ingestion. Reference labels only enter
the explicit offline oracle/training functions, never inference or selection.
"""

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from rasterio.features import rasterize
from shapely.geometry import Polygon
from .building_identity_metrics import compact
from .building_urban_fusion import hole_mask, topology

MAX_CANDIDATES = 20000
MAX_MASK_PIXELS = 64_000_000
FEATURES = (
    "log_area_m2",
    "semantic_mean",
    "semantic_low_fraction",
    "fill_ratio",
    "edge_gradient",
    "native_score",
    "score_known",
    "peer_iou",
    "peer_family_count",
    "cut",
    "holes",
    "pix",
    "sam",
    "semantic",
    "mask_representation",
)


def encode_mask(mask):
    m = np.asarray(mask, dtype=bool).ravel()
    if not len(m):
        raise ValueError("Empty mask grid.")
    changes = np.flatnonzero(np.diff(np.r_[False, m, False].astype(np.int8)))
    return changes.astype(int).tolist()


def decode_mask(runs, shape):
    if (
        len(shape) != 2
        or min(shape) < 1
        or int(np.prod(shape)) > MAX_MASK_PIXELS
    ):
        raise ValueError("Invalid candidate mask grid.")
    n = int(np.prod(shape))
    a = np.asarray(runs)
    if len(a) % 2 or (
        len(a)
        and (
            a.dtype.kind not in "iu"
            or a[0] < 0
            or a[-1] > n
            or np.any(np.diff(a) <= 0)
        )
    ):
        raise ValueError("Invalid mask runs.")
    out = np.zeros(n, bool)
    for start, stop in zip(a[::2], a[1::2]):
        out[start:stop] = True
    return out.reshape(shape)


def candidate(
    mask,
    *,
    offset=(0, 0),
    family,
    source,
    representation,
    score=None,
    metadata=None,
):
    mask = np.asarray(mask, bool)
    w = ndi.find_objects(mask.astype(np.uint8))
    if not w:
        return None
    y, x = w[0]
    if score is not None and (not np.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Invalid native candidate confidence.")
    return {
        "box": [
            int(y.start + offset[0]),
            int(x.start + offset[1]),
            int(y.stop - y.start),
            int(x.stop - x.start),
        ],
        "runs": encode_mask(mask[y, x]),
        "family": family,
        "source": source,
        "representation": representation,
        "native_score": None if score is None else float(score),
        "metadata": metadata or {},
    }


def window(c):
    y, x, h, w = c["box"]
    return slice(y, y + h), slice(x, x + w)


def mask(c):
    return decode_mask(c["runs"], c["box"][2:])


def validate_pool(pool, shape):
    if len(pool) > MAX_CANDIDATES:
        raise ValueError("Candidate count budget exceeded.")
    total = 0
    for c in pool:
        y, x, h, w = c["box"]
        if (
            min(y, x) < 0
            or min(h, w) < 1
            or y + h > shape[0]
            or x + w > shape[1]
        ):
            raise ValueError("Candidate outside native source grid.")
        total += h * w
        if total > MAX_MASK_PIXELS:
            raise ValueError("Candidate mask budget exceeded.")
        if c["family"] not in (
            "pix",
            "sam",
            "semantic",
            "baseline",
            "lora",
            "hisup",
            "sam3",
            "acpv",
            "loft",
            "hot-dino-large",
            "rsprompter",
            "polyworld",
            "polyrcnn",
            "roipoly",
            "polyfootnet",
            "mrpolybuild",
            "satlas-building",
        ):
            raise ValueError("Unknown model family.")
        if not mask(c).any():
            raise ValueError("Empty candidate.")
    return total


def from_ids(ids, family, source):
    ids = compact(ids)
    out = []
    for j, w in enumerate(ndi.find_objects(ids), 1):
        if w is not None:
            c = candidate(
                ids[w] == j,
                offset=(w[0].start, w[1].start),
                family=family,
                source=source,
                representation="resolved_raster",
                metadata={
                    "original_instance_id": j,
                    "raw_overlap_available": False,
                },
            )
            if c is not None:
                out.append(c)
    return out


def records_to_candidates(records, shape, *, family, source, offset=(0, 0)):
    """Keep polygon and mask alternatives separately; no NMS or ownership."""
    out = []
    bad = 0
    for i, rec in enumerate(records):
        meta = {"record_index": i, **rec.get("metadata", {})}
        if rec.get("mask_runs") is not None:
            m = decode_mask(rec["mask_runs"], rec["mask_shape"])
            if m.shape[0] < shape[0] or m.shape[1] < shape[1]:
                raise ValueError("Raw mask does not cover requested tile.")
            c = candidate(
                m[: shape[0], : shape[1]],
                offset=offset,
                family=family,
                source=source,
                representation="mask",
                score=rec.get("mask_score", rec.get("score")),
                metadata=meta,
            )
            if c:
                out.append(c)
        polys = []
        for ring in rec.get("rings", []):
            pts = np.asarray(ring, float)
            if pts.size < 6 or pts.size % 2 or not np.isfinite(pts).all():
                bad += 1
                continue
            poly = Polygon(pts.reshape(-1, 2))
            if not poly.is_valid or poly.area <= 0:
                bad += 1
                continue
            polys.append(poly)
        if polys:
            m = rasterize(
                [(poly, 1) for poly in polys], out_shape=shape, dtype="uint8"
            ).astype(bool)
            c = candidate(
                m,
                offset=offset,
                family=family,
                source=source,
                representation="polygon",
                score=rec.get("score"),
                metadata=meta,
            )
            if c:
                out.append(c)
    return out, {
        "invalid_rings": bad,
        "records": len(records),
        "retained_candidates": len(out),
    }


def clip_candidate(c, roi, valid):
    y, x, h, w = roi
    cy, cx, ch, cw = c["box"]
    y0, x0 = max(y, cy), max(x, cx)
    y1, x1 = min(y + h, cy + ch), min(x + w, cx + cw)
    if y1 <= y0 or x1 <= x0:
        return None
    m = mask(c)[y0 - cy : y1 - cy, x0 - cx : x1 - cx]
    support = valid[y0 - y : y1 - y, x0 - x : x1 - x]
    return candidate(
        m & support,
        offset=(y0 - y, x0 - x),
        family=c["family"],
        source=c["source"],
        representation=c["representation"],
        score=c["native_score"],
        metadata=c["metadata"],
    )


def pair_iou(a, b):
    ay, ax, ah, aw = a["box"]
    by, bx, bh, bw = b["box"]
    y0, x0 = max(ay, by), max(ax, bx)
    y1, x1 = min(ay + ah, by + bh), min(ax + aw, bx + bw)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    am, bm = mask(a), mask(b)
    n = int(
        (
            am[y0 - ay : y1 - ay, x0 - ax : x1 - ax]
            & bm[y0 - by : y1 - by, x0 - bx : x1 - bx]
        ).sum()
    )
    return float(n / max(1, int(am.sum() + bm.sum()) - n))


def oracle(pool, truth, valid, gsd, *, core_area_m2=15):
    """Maximum cardinality at each IoU, ignoring mutual prediction overlap.

    This is a relaxed candidate-selection ceiling, not measured performance
    or a ceiling on new masks generated by a different model.
    """
    validate_pool(pool, truth.shape)
    if (
        valid.shape != truth.shape
        or valid.dtype != np.bool_
        or len(gsd) != 2
        or min(gsd) <= 0
        or np.any(truth < 0)
    ):
        raise ValueError("Invalid oracle reference support.")
    original = np.where(valid, truth, 0)
    values = np.unique(original)
    id_map = {
        i + (0 if values[0] == 0 else 1): int(value)
        for i, value in enumerate(values)
    }
    t = compact(original)
    areas = np.bincount(t.ravel())
    cut = set(np.unique(t[valid & ~ndi.binary_erosion(valid, border_value=0)]))
    eligible = [
        j
        for j in range(1, len(areas))
        if j not in cut and areas[j] * gsd[0] * gsd[1] >= core_area_m2
    ]
    lookup = {j: i for i, j in enumerate(eligible)}
    by_ref = {j: [] for j in eligible}
    edges = []
    best = []
    for i, c in enumerate(pool):
        w = window(c)
        m = mask(c) & valid[w]
        ids, n = np.unique(t[w][m], return_counts=True)
        maximum = 0.0
        for j, k in zip(ids, n):
            if j not in lookup:
                continue
            iou = float(k / (int(m.sum()) + areas[j] - k))
            maximum = max(maximum, iou)
            edges.append((i, lookup[j], iou))
            by_ref[int(j)].append((iou, i))
        best.append(maximum)
    reports = {}
    for threshold in (0.25, 0.50, 0.75, 0.90):
        pairs = [(i, j) for i, j, q in edges if q >= threshold]
        graph = csr_matrix(
            (
                np.ones(len(pairs), np.uint8),
                ([i for i, j in pairs], [j for i, j in pairs]),
            ),
            shape=(len(pool), len(eligible)),
        )
        matches = (
            maximum_bipartite_matching(graph, perm_type="column")
            if len(pool) and eligible
            else np.array([], int)
        )
        hit = int((matches >= 0).sum())
        reports[str(threshold)] = {
            "matched": hit,
            "reference": len(eligible),
            "recall_ceiling": hit / len(eligible) if eligible else None,
            "optimistic_f1_ceiling": 2 * hit / (hit + len(eligible))
            if eligible
            else None,
        }
    ref_rows = []
    boxes = ndi.find_objects(t)
    for j in eligible:
        options = sorted(by_ref[j], reverse=True)
        best_iou = options[0][0] if options else 0.0
        w = boxes[j - 1]
        target = t[w] == j
        has_hole = bool(hole_mask(target).any())
        preserved = False
        for q, i in options:
            if q < 0.75:
                break
            c = pool[i]
            cw = window(c)
            union = tuple(
                slice(min(a.start, b.start), max(a.stop, b.stop))
                for a, b in zip(w, cw)
            )
            pred = np.zeros(t[union].shape, bool)
            yy, xx = c["box"][:2]
            m = mask(c)
            pred[
                yy - union[0].start : yy - union[0].start + m.shape[0],
                xx - union[1].start : xx - union[1].start + m.shape[1],
            ] = m
            ref = t[union] == j
            if (
                has_hole
                and topology(ref) == topology(pred)
                and not (pred & hole_mask(ref)).any()
            ):
                preserved = True
                break
        source_best = {}
        for q, i in options:
            key = pool[i]["source"] + ":" + pool[i]["representation"]
            source_best[key] = max(source_best.get(key, 0.0), q)
        ref_rows.append(
            {
                "reference_id": id_map[j],
                "best_iou": best_iou,
                "best_source": pool[options[0][1]]["source"]
                if options
                else None,
                "best_iou_by_source_and_representation": source_best,
                "courtyard": has_hole,
                "courtyard_oracle75": preserved,
                "area_m2": float(areas[j] * gsd[0] * gsd[1]),
            }
        )
    return {
        "thresholds": reports,
        "references": ref_rows,
        "candidate_count": len(pool),
        "relaxes_mutual_overlap": True,
        "reference_labels_used_for_diagnosis_only": True,
        "qualified": False,
    }, best


def features(pool, p, valid, rgb, gsd):
    validate_pool(pool, valid.shape)
    gray = rgb.astype(np.float32).mean(2) / 255.0
    grad = np.clip(
        np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 2.0, 0, 1
    )
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    rows = []
    # Spatial bins bound comparisons to nearby boxes. Cap dense neighbors,
    # with explicit abstention via missing peer support, not invented votes.
    bins = {}
    for i, c in enumerate(pool):
        y, x, h, w = c["box"]
        for yy in range(y // 128, (y + h - 1) // 128 + 1):
            for xx in range(x // 128, (x + w - 1) // 128 + 1):
                bins.setdefault((yy, xx), []).append(i)
    for i, c in enumerate(pool):
        w = window(c)
        m = mask(c)
        n = int(m.sum())
        y, x, h, width = c["box"]
        neighbors = set()
        for yy in range(y // 128, (y + h - 1) // 128 + 1):
            for xx in range(x // 128, (x + width - 1) // 128 + 1):
                neighbors.update(bins[(yy, xx)])
        peer = {}
        for j in sorted(
            neighbors,
            key=lambda j: (
                abs(pool[j]["box"][0] - y) + abs(pool[j]["box"][1] - x),
                j,
            ),
        )[:512]:
            b = pool[j]
            if i == j or b["family"] in (c["family"], "baseline"):
                continue
            peer[b["family"]] = max(peer.get(b["family"], 0.0), pair_iou(c, b))
        q = p[w][m]
        border = m & ~ndi.binary_erosion(m)
        score = c["native_score"]
        rows.append(
            [
                float(np.log1p(n * gsd[0] * gsd[1])),
                float(q.mean()),
                float((q < 0.25).mean()),
                n / m.size,
                float(grad[w][border].mean()),
                0.5 if score is None else score,
                float(score is not None),
                max(peer.values(), default=0.0),
                float(sum(a >= 0.5 for a in peer.values())),
                float((m & edge[w]).any()),
                float(topology(m)[1]),
                float(c["family"] == "pix"),
                float(c["family"] == "sam"),
                float(c["family"] == "semantic"),
                float(c["representation"] == "mask"),
            ]
        )
    return np.asarray(rows, dtype=float).reshape(-1, len(FEATURES))


def select_candidates(
    pool, x, valid, *, quality=None, minimum_pixels=9, trace=False
):
    """Whole masks, no residual fragments. Experimental selection, no labels."""
    from .building_candidate_quality import predict_quality

    validate_pool(pool, valid.shape)
    if x.shape != (len(pool), len(FEATURES)):
        raise ValueError("Candidate feature layout differs.")
    raw = (
        0.40 * x[:, 1]
        + 0.45 * x[:, 7]
        + 0.10 * x[:, 4]
        + 0.05 * np.where(x[:, 6] > 0, x[:, 5], 0.5)
    )
    scores = raw if quality is None else predict_quality(quality, x, raw)
    ids = np.zeros(valid.shape, np.int32)
    reject = Counter()
    selected = []
    eligible = []
    dispositions = {}
    for i in range(len(pool)):
        c = pool[i]
        w = window(c)
        m = mask(c)
        n = int(m.sum())
        if n < minimum_pixels or x[i, 1] < 0.35 or x[i, 2] > 0.6:
            reject["weak_or_tiny"] += 1
            dispositions[i] = "weak_or_tiny"
            continue
        if (m & ~valid[w]).any() or topology(m)[0] != 1:
            reject["unknown_or_disconnected"] += 1
            dispositions[i] = "unknown_or_disconnected"
            continue
        eligible.append(i)
    chosen, optimization = optimize_conflicts(pool, eligible, scores)
    reject["whole_object_conflict"] += len(eligible) - len(chosen)
    for i in chosen:
        c = pool[i]
        w = window(c)
        m = mask(c)
        if (ids[w][m] > 0).any():
            raise ValueError("Conflict optimizer returned overlapping masks.")
        ids[w][m] = len(selected) + 1
        selected.append(
            {
                "candidate_index": i,
                "source": c["source"],
                "score": float(scores[i]),
            }
        )
    detail = []
    if trace:
        accepted = set(chosen)
        for i, c in enumerate(pool):
            reason = dispositions.get(
                i, "selected" if i in accepted else "whole_object_conflict"
            )
            blocking = []
            if reason == "whole_object_conflict":
                blocking = [j for j in chosen if pair_iou(c, pool[j]) > 0]
            detail.append(
                {
                    "candidate_index": i,
                    "reason": reason,
                    "score": float(scores[i]),
                    "blocking_candidates": blocking,
                }
            )
    return ids, {
        "selected": selected,
        "rejected": dict(reject),
        "learned": quality is not None,
        "optimization": optimization,
        **({"dispositions": detail} if trace else {}),
        "qualified": False,
    }


def optimize_conflicts(
    pool, eligible, scores, *, exact_nodes=16, max_edges=200000
):
    """Bounded maximum-weight independent set over whole-object conflicts.

    Small connected components solved exactly; dense components use a
    deterministic greedy incumbent plus local swaps. No label-based objective.
    """
    bins = {}
    adj = {i: set() for i in eligible}
    edges = 0
    overflow = False
    for i in eligible:
        c = pool[i]
        y, x, h, w = c["box"]
        neighbors = set()
        keys = []
        for yy in range(y // 128, (y + h - 1) // 128 + 1):
            for xx in range(x // 128, (x + w - 1) // 128 + 1):
                key = (yy, xx)
                keys.append(key)
                neighbors.update(bins.get(key, ()))
        for j in sorted(neighbors):
            if pair_iou(c, pool[j]) > 0:
                adj[i].add(j)
                adj[j].add(i)
                edges += 1
                if edges > max_edges:
                    overflow = True
                    break
        if overflow:
            break
        for key in keys:
            bins.setdefault(key, []).append(i)
    if overflow:
        # Explicit budget fallback with pixel ownership, never ignore edges.
        chosen = []
        owners = {}
        for i in sorted(eligible, key=lambda i: (-scores[i], i)):
            c = pool[i]
            y, x, h, w = c["box"]
            keys = [
                (yy, xx)
                for yy in range(y // 128, (y + h - 1) // 128 + 1)
                for xx in range(x // 128, (x + w - 1) // 128 + 1)
            ]
            neighbors = {j for k in keys for j in owners.get(k, ())}
            if any(pair_iou(c, pool[j]) > 0 for j in neighbors):
                continue
            chosen.append(i)
            for k in keys:
                owners.setdefault(k, []).append(i)
        return chosen, {
            "edge_budget_fallback": True,
            "exact_components": 0,
            "greedy_components": None,
        }
    pending = set(eligible)
    chosen = []
    exact = greedy = 0
    # Quality weights have a positive floor; score is not an accuracy claim.
    weights = {i: max(0.01, float(scores[i]) - 0.25) for i in eligible}
    while pending:
        stack = [min(pending)]
        group = set()
        while stack:
            i = stack.pop()
            if i in group:
                continue
            group.add(i)
            stack.extend(adj[i] - group)
        pending -= group
        order = sorted(group, key=lambda i: (-weights[i], i))
        incumbent = set()
        for i in order:
            if not adj[i] & incumbent:
                incumbent.add(i)
        if len(group) <= exact_nodes:
            exact += 1
            best = [sum(weights[i] for i in incumbent), incumbent.copy()]

            def search(remaining, taken, value):
                if (
                    value + sum(weights[i] for i in remaining)
                    <= best[0] + 1e-12
                ):
                    return
                if not remaining:
                    if value > best[0]:
                        best[:] = [value, taken.copy()]
                    return
                i = max(
                    remaining,
                    key=lambda i: (len(adj[i] & remaining), weights[i], -i),
                )
                search(
                    remaining - {i} - adj[i], taken | {i}, value + weights[i]
                )
                search(remaining - {i}, taken, value)

            search(group, set(), 0.0)
            incumbent = best[1]
        else:
            greedy += 1
            for i in order:
                if i in incumbent:
                    continue
                conflicts = adj[i] & incumbent
                if weights[i] > sum(weights[j] for j in conflicts) + 1e-12:
                    incumbent = (incumbent - conflicts) | {i}
        chosen.extend(sorted(incumbent))
    return sorted(chosen), {
        "edge_budget_fallback": False,
        "exact_components": exact,
        "greedy_components": greedy,
        "edges": edges,
    }
