"""Bounded, label-free SAM3 geometry alternatives and independent selection.

Keep original masks; alternatives are SAM3-derived, never independent votes.
The study compares them on frozen validation data, not production promotion.
"""

import numpy as np
from scipy import ndimage as ndi
from rasterio.features import shapes, rasterize
from shapely.geometry import shape, mapping
from skimage.segmentation import watershed

from .building_candidate_pool import (
    candidate,
    mask,
    window,
    pair_iou,
    validate_pool,
    optimize_conflicts,
    MAX_CANDIDATES,
    MAX_MASK_PIXELS,
)
from .building_urban_fusion import topology, hole_mask


def _key(c):
    return tuple(c["box"]), tuple(c["runs"])


def _edge_score(m, gradient):
    edge = m & ~ndi.binary_erosion(m)
    return float(gradient[edge].mean()) if edge.any() else 0.0


def alternatives(
    pool, peers, rgb, valid, *, max_new=1200, max_pixels=12_000_000
):
    """Preserve originals; add topology-safe boundaries and optional splits.

    Only physical image pixels and unlabelled candidate masks are inputs.
    Budget and order deterministic. Peers must be from other families.
    """
    if rgb.shape != (*valid.shape, 3) or any(
        c["family"] != "sam3" for c in pool
    ):
        raise ValueError("Expected native SAM3 candidates")
    validate_pool(pool, valid.shape)
    validate_pool(peers, valid.shape)
    gray = rgb.astype(np.float32).mean(2) / 255.0
    gradient = np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 8.0
    edge = valid & ~ndi.binary_erosion(valid)
    seen = {_key(c) for c in pool}
    extra = []
    pixels = 0
    counts = {}
    # Spatial index to avoid quadratic comparisons with unrelated objects.
    bins = {}
    for j, p in enumerate(peers):
        if p["family"] == "sam3":
            continue
        y, x, h, w = p["box"]
        for yy in range(y // 64, (y + h - 1) // 64 + 1):
            for xx in range(x // 64, (x + w - 1) // 64 + 1):
                bins.setdefault((yy, xx), []).append(j)

    def add(m, off, source, parent, method, **meta):
        nonlocal pixels
        if len(extra) >= max_new or m.sum() < 9:
            return
        c = candidate(
            m,
            offset=off,
            family="sam3",
            source=source + "@" + method,
            representation="derived_mask",
            score=parent["native_score"],
            metadata={
                **parent["metadata"],
                "derived": True,
                "method": method,
                "parent_box": parent["box"],
                **meta,
            },
        )
        if c is None or _key(c) in seen:
            return
        n = c["box"][2] * c["box"][3]
        if pixels + n > max_pixels:
            return
        seen.add(_key(c))
        extra.append(c)
        pixels += n
        counts[method] = counts.get(method, 0) + 1

    processed = set()
    for c in sorted(pool, key=lambda p: -(p["native_score"] or 0.0)):
        if len(extra) >= max_new or pixels >= max_pixels:
            break
        key = _key(c)
        if key in processed:
            continue
        processed.add(key)
        y, x, h, w = c["box"]
        y0, x0 = max(0, y - 3), max(0, x - 3)
        y1, x1 = min(valid.shape[0], y + h + 3), min(valid.shape[1], x + w + 3)
        v = valid[y0:y1, x0:x1]
        g = gradient[y0:y1, x0:x1]
        m = np.zeros(v.shape, bool)
        m[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = mask(c)
        if (
            (m & ~v).any()
            or (m & edge[y0:y1, x0:x1]).any()
            or c["metadata"].get("tile_edge", False)
        ):
            continue
        n = int(m.sum())
        if n < 16:
            continue
        topo = topology(m)
        holes = hole_mask(m)

        def boundary(proposed, method, **meta):
            p = np.asarray(proposed, bool)
            if (
                (p & ~v).any()
                or (p & edge[y0:y1, x0:x1]).any()
                or topology(p) != topo
            ):
                return
            if (p & holes).any() or (m & hole_mask(p)).any():
                return
            iou = (m & p).sum() / max(1, (m | p).sum())
            if iou < 0.78 or _edge_score(p, g) + 0.015 < _edge_score(m, g):
                return
            add(p, (y0, x0), c["source"], c, method, **meta)

        if topo[0] == 1:
            for name, p in (
                ("open1", ndi.binary_opening(m)),
                ("close1", ndi.binary_closing(m)),
                ("erode1", ndi.binary_erosion(m)),
                ("dilate1", ndi.binary_dilation(m)),
            ):
                boundary(p, name)
            for geom, value in shapes(m.astype(np.uint8), mask=m):
                if value != 1:
                    continue
                polygon = shape(geom)
                for tol in (0.75, 1.5):
                    p = polygon.simplify(tol, preserve_topology=True)
                    if p.is_valid and not p.is_empty:
                        boundary(
                            rasterize(
                                [(mapping(p), 1)],
                                out_shape=m.shape,
                                dtype="uint8",
                            ).astype(bool),
                            "simplify" + str(tol),
                        )
        # Disjoint components or a narrow neck are hypotheses, not a forced split.
        markers, k = ndi.label(
            m if topo[0] > 1 else ndi.binary_opening(m, iterations=2)
        )
        sizes = np.bincount(markers.ravel())
        good = [
            i for i in range(1, len(sizes)) if sizes[i] >= max(16, 0.12 * n)
        ]
        if (
            2 <= len(good) <= 4
            and sum(sizes[i] for i in good) >= 0.55 * n
            and not holes.any()
        ):
            labels = np.zeros(m.shape, np.int32)
            for j, i in enumerate(good, 1):
                labels[markers == i] = j
            parts = watershed(
                -ndi.distance_transform_edt(m) + 2 * g, labels, mask=m
            )
            if all(
                (parts == j).sum() >= max(16, 0.12 * n)
                for j in range(1, len(good) + 1)
            ):
                for j in range(1, len(good) + 1):
                    add(
                        parts == j,
                        (y0, x0),
                        c["source"],
                        c,
                        "split",
                        part=j,
                        parts=len(good),
                    )
        # Nearby independent geometries may improve a boundary, never vote twice.
        neighbors = {
            j
            for yy in range(y // 64, (y + h - 1) // 64 + 1)
            for xx in range(x // 64, (x + w - 1) // 64 + 1)
            for j in bins.get((yy, xx), ())
        }
        ranked = sorted(
            ((pair_iou(c, peers[j]), j) for j in neighbors), reverse=True
        )
        for overlap, j in ranked[:2]:
            p = peers[j]
            if not 0.55 <= overlap < 0.98 or p["metadata"].get(
                "tile_edge", False
            ):
                continue
            py, px, ph, pw = p["box"]
            if py < y0 or px < x0 or py + ph > y1 or px + pw > x1:
                continue
            local = np.zeros_like(m)
            local[py - y0 : py - y0 + ph, px - x0 : px - x0 + pw] = mask(p)
            boundary(m & local, "peer-intersection", peer_family=p["family"])
            boundary(m | local, "peer-union", peer_family=p["family"])
            boundary(local, "peer-boundary", peer_family=p["family"])
    return extra, {
        "derived": len(extra),
        "methods": counts,
        "mask_pixels": pixels,
        "budget_reached": len(extra) >= max_new or pixels >= max_pixels,
    }


def select(pool, rgb, valid):
    """Non-overlapping label-free SAM3 selection; not calibrated confidence."""
    validate_pool(pool, valid.shape)
    gray = rgb.astype(np.float32).mean(2) / 255.0
    gradient = np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 8.0
    chosen_by_mask = {}
    scores = np.zeros(len(pool))
    for i, c in enumerate(pool):
        m = mask(c)
        w = window(c)
        if m.sum() < 9 or (m & ~valid[w]).any() or ndi.label(m)[1] != 1:
            continue
        confidence = c["native_score"] if c["native_score"] is not None else 0.5
        if confidence < 0.30:
            continue
        scores[i] = (
            confidence
            + 0.12 * _edge_score(m, gradient[w])
            - 0.05 * bool(c["metadata"].get("tile_edge"))
            - 0.03 * bool(c["metadata"].get("derived"))
        )
        k = _key(c)
        if k not in chosen_by_mask or scores[i] > scores[chosen_by_mask[k]]:
            chosen_by_mask[k] = i
    selected, trace = optimize_conflicts(
        pool, list(chosen_by_mask.values()), scores
    )
    out = np.zeros(valid.shape, np.int32)
    for j, i in enumerate(selected, 1):
        c = pool[i]
        out[window(c)][mask(c)] = j
    return out, {
        "selected": len(selected),
        "unique_eligible": len(chosen_by_mask),
        "optimization": trace,
    }
