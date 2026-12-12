"""Geospatial error attribution and image-only candidate expansion.

All truth-derived diagnostics are separate from proposal generation. No
estimated reference shift is applied to predictions or official scoring.
"""

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from rasterio.transform import Affine
from rasterio.features import rasterize, shapes
from pyproj import Transformer, Geod
from .building_candidate_pool import candidate, mask, window, validate_pool, MAX_CANDIDATES, MAX_MASK_PIXELS
from .building_urban_fusion import topology, hole_mask


def grid_contract(image, labels, instances, roi):
    """Audit exact native grid, pixel centers and categorical raster roundtrip."""
    if not image.crs or abs(image.transform.determinant) < 1e-15:
        raise ValueError("Missing or degenerate image georeferencing.")
    for ds in (labels, instances):
        if (ds.shape, ds.crs, ds.transform) != (
            image.shape,
            image.crs,
            image.transform,
        ):
            raise ValueError("Reference and imagery grids differ.")
    y, x, h, w = roi
    if (
        min(y, x) < 0
        or min(h, w) < 1
        or y + h > image.height
        or x + w > image.width
    ):
        raise ValueError("ROI outside source.")
    a = image.transform * Affine.translation(x, y)
    points = [(0.5, 0.5), (w - 0.5, h - 0.5), (w / 2, h / 2)]
    error = max(
        float(np.linalg.norm(np.asarray((~a) * (a * p)) - p)) for p in points
    )
    test = np.zeros((17, 23), np.int32)
    test[2:12, 3:13] = 1
    test[5:8, 6:9] = 0
    test[3:14, 15:21] = 2
    records = list(shapes(test, mask=test > 0, transform=a))
    result = rasterize(
        records, out_shape=test.shape, transform=a, dtype="int32"
    )
    if error > 1e-6 or not np.array_equal(result, test):
        raise ValueError("Pixel-center or polygon raster roundtrip failed.")
    return {
        "crs": str(image.crs),
        "roi_affine": list(a)[:6],
        "shape": [h, w],
        "pixel_center_roundtrip_error_px": error,
        "categorical_raster_roundtrip": True,
        "reference_grid_equal": True,
        "physical_alignment_verified": False,
        "note": "Identical raster grids do not verify the accuracy of source vector geometry.",
    }


def offset_metres(transform, crs, shape, dy, dx):
    """Signed east/north displacement via geodesic inverse, including rotated grids."""
    x, y = shape[1] / 2, shape[0] / 2
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(
        *zip(transform * (x, y), transform * (x + dx, y + dy))
    )
    az, _, distance = Geod(ellps="WGS84").inv(lon[0], lat[0], lon[1], lat[1])
    angle = np.deg2rad(az)
    return [float(distance * np.sin(angle)), float(distance * np.cos(angle))]


def shift_surface(pred, truth, valid, *, radius=12):
    """Fixed interior support, extended integer search and half-pixel soft diagnostic."""
    if (
        pred.shape != truth.shape
        or pred.shape != valid.shape
        or valid.dtype != np.bool_
        or pred.size > 1_048_576
        or not 1 <= radius <= 16
    ):
        raise ValueError("Invalid registration diagnostics.")
    p = (pred > 0).astype(np.float32)
    t = truth > 0
    v = ndi.binary_erosion(valid, iterations=radius + 1, border_value=0)
    if not (t & v).any() or not (p[v] > 0).any():
        return {"evaluated": False, "reason": "No common interior foreground."}
    yy, xx = np.where(v)
    tv = t[yy, xx].astype(np.float32)
    total = float(tv.sum())

    def score(dy, dx):
        if float(dy).is_integer() and float(dx).is_integer():
            m = p[yy - int(dy), xx - int(dx)]
        else:
            m = ndi.map_coordinates(
                p,
                [yy - dy, xx - dx],
                order=1,
                mode="constant",
                cval=0,
                prefilter=False,
            )
        return float(2 * np.dot(m, tv) / max(1.0, float(m.sum()) + total))

    base = score(0, 0)
    offsets = [
        (score(dy, dx), dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    ]
    best, dy, dx = max(
        offsets,
        key=lambda a: (a[0], -abs(a[1]) - abs(a[2]), -abs(a[1]), -abs(a[2])),
    )
    sub = [
        (score(dy + oy, dx + ox), dy + oy, dx + ox)
        for oy in (-0.5, 0, 0.5)
        for ox in (-0.5, 0, 0.5)
        if abs(dy + oy) <= radius and abs(dx + ox) <= radius
    ]
    soft, sy, sx = max(sub, key=lambda a: (a[0], -abs(a[1]) - abs(a[2])))
    return {
        "evaluated": True,
        "baseline_fixed_support": base,
        "integer_best": best,
        "integer_shift_yx": [dy, dx],
        "soft_best": soft,
        "subpixel_shift_yx": [sy, sx],
        "search_boundary": abs(dy) == radius or abs(dx) == radius,
        "support_pixels": int(v.sum()),
        "gain": best - base,
        "score_modified": False,
    }


def registration_audit(views, truth, valid, transform, crs, *, radius=12):
    reports = {}
    for name, ids in views:
        d = shift_surface(ids, truth, valid, radius=radius)
        if d["evaluated"]:
            d["east_north_metres"] = offset_metres(
                transform, crs, truth.shape, *d["subpixel_shift_yx"]
            )
        reports[name] = d
    # Nonoverlapping blocks reveal whether a global translation is plausible.
    local = []
    primary = views[0][1]
    h, w = truth.shape
    for y in range(0, h, 96):
        for x in range(0, w, 96):
            cut = (slice(y, min(y + 96, h)), slice(x, min(x + 96, w)))
            if min(truth[cut].shape) < 40:
                continue
            d = shift_surface(
                primary[cut], truth[cut], valid[cut], radius=min(radius, 6)
            )
            local.append({"window": [y, x, *truth[cut].shape], **d})
    offsets = [
        d["integer_shift_yx"] for d in reports.values() if d["evaluated"]
    ]
    return {
        "models": reports,
        "local_blocks": local,
        "model_median_shift_yx": np.median(offsets, axis=0).tolist()
        if offsets
        else None,
        "truth_used_only_for_diagnostics": True,
        "score_modified": False,
        "absolute_registration_verified": False,
    }


def reference_trace(pool, truth, valid, gsd, selection, *, minimum_area=15):
    """Attribute misses to candidate generation, shape, selection and topology."""
    chosen = {a["candidate_index"]: a for a in selection["selected"]}
    dispositions = {
        d["candidate_index"]: d for d in selection.get("dispositions", [])
    }
    t = np.where(valid, truth, 0)
    cut = set(np.unique(t[valid & ~ndi.binary_erosion(valid, border_value=0)]))
    rows = []
    for ref in np.unique(t[t > 0]):
        if ref in cut:
            continue
        target = t == ref
        n = int(target.sum())
        if n * gsd[0] * gsd[1] < minimum_area:
            continue
        yy, xx = np.where(target)
        cy, cx = float(yy.mean()), float(xx.mean())
        options = []
        for i, c in enumerate(pool):
            w = window(c)
            m = mask(c) & valid[w]
            inter = int((m & target[w]).sum())
            if not inter:
                continue
            area = int(m.sum())
            iou = inter / (area + n - inter)
            py, px = np.where(m)
            options.append(
                {
                    "candidate_index": i,
                    "source": c["source"],
                    "representation": c["representation"],
                    "iou": iou,
                    "coverage": inter / n,
                    "purity": inter / area,
                    "centroid_delta_yx": [
                        float(py.mean() + w[0].start - cy),
                        float(px.mean() + w[1].start - cx),
                    ],
                    "selected": i in chosen,
                    "decision": dispositions.get(i, {}).get(
                        "reason", "selected" if i in chosen else "not_selected"
                    ),
                    "blocking_candidates": dispositions.get(i, {}).get(
                        "blocking_candidates", []
                    ),
                    "score": dispositions.get(i, {}).get("score"),
                }
            )
        options.sort(key=lambda a: (-a["iou"], a["candidate_index"]))
        best = options[0]["iou"] if options else 0.0
        selected = max(
            (a["iou"] for a in options if a["selected"]), default=0.0
        )
        reason = (
            "no_overlap"
            if not options
            else "candidate_geometry"
            if best < 0.75
            else "selection"
            if selected < 0.75
            else "matched_candidate"
        )
        rows.append(
            {
                "reference_id": int(ref),
                "area_m2": n * gsd[0] * gsd[1],
                "best_iou": best,
                "selected_best_iou": selected,
                "attribution": reason,
                "top_candidates": options[:8],
            }
        )
    return rows


def expand_candidates(pool, p, valid, rgb, gsd, *, max_new=512):
    """Generate image-only continuous level-set, courtyard and small-object alternatives.

    Keep incumbent candidates intact. New masks are independent alternatives,
    not destructive edits. This is not a learned model or super-resolution.
    """
    initial_pixels = validate_pool(pool, valid.shape)
    if (
        not 1 <= max_new <= 2048
        or p.shape != valid.shape
        or rgb.shape != (*valid.shape, 3)
    ):
        raise ValueError("Invalid expansion inputs.")
    gray = rgb.astype(np.float32).mean(2) / 255.0
    gradient = np.clip(
        np.hypot(ndi.sobel(gray, 0), ndi.sobel(gray, 1)) / 2, 0, 1
    )
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    new = []
    stats = Counter()
    seen = set()
    used_pixels = initial_pixels

    def add(m, w, c, kind):
        nonlocal used_pixels
        if len(new) >= max_new or len(pool) + len(new) >= MAX_CANDIDATES:
            stats["candidate_budget"] += 1
            return
        if not m.any() or (m & ~valid[w]).any() or topology(m)[0] != 1:
            return
        q = candidate(
            m,
            offset=(w[0].start, w[1].start),
            family=c["family"],
            source="expanded-" + kind,
            representation="generated",
            score=None,
            metadata={"parent_source": c["source"], "method": kind},
        )
        if not q:
            return
        key = (tuple(q["box"]), tuple(q["runs"]))
        if key in seen:
            return
        pixels = q["box"][2] * q["box"][3]
        if used_pixels + pixels > MAX_MASK_PIXELS:
            stats["mask_budget"] += 1
            return
        used_pixels += pixels
        seen.add(key)
        new.append(q)
        stats[kind] += 1

    # Small native components at several thresholds; not invented image detail.
    coverage = np.zeros(valid.shape, bool)
    for c in pool:
        w = window(c)
        coverage[w] |= mask(c)
    for threshold in (0.45, 0.55, 0.70):
        labels, n = ndi.label(valid & (p >= threshold))
        for i, w in enumerate(ndi.find_objects(labels), 1):
            if len(new) >= max_new:
                break
            m = labels[w] == i
            area = m.sum() * gsd[0] * gsd[1]
            if (
                not 8 <= area <= 150
                or (m & edge[w]).any()
                or (m & coverage[w]).sum() > 0.25 * m.sum()
            ):
                continue
            if p[w][m].mean() < 0.60:
                continue
            add(
                m,
                w,
                {"family": "semantic", "source": "semantic-probability"},
                "small",
            )
    # Limit expansion per input, rank only image evidence, not reference IoU.
    for c in sorted(
        pool,
        key=lambda c: (
            c["representation"] == "resolved_raster",
            -int(mask(c).sum()),
        ),
    ):
        if len(new) >= max_new:
            break
        y, x, h, w = c["box"]
        w = (
            slice(max(0, y - 4), min(valid.shape[0], y + h + 4)),
            slice(max(0, x - 4), min(valid.shape[1], x + w + 4)),
        )
        if np.prod([z.stop - z.start for z in w]) > 131072:
            stats["budget"] += 1
            continue
        old = np.zeros(p[w].shape, bool)
        m = mask(c)
        old[
            y - w[0].start : y - w[0].start + m.shape[0],
            x - w[1].start : x - w[1].start + m.shape[1],
        ] = m
        if old.sum() < 9 or (old & edge[w]).any() or topology(old)[0] != 1:
            continue
        q = p[w]
        g = gradient[w]
        holes = hole_mask(old)
        signed = ndi.distance_transform_edt(old) - ndi.distance_transform_edt(
            ~old
        )
        signed -= np.where(old, 0.5, -0.5)
        yy, xx = np.indices(old.shape, dtype=float)

        def energy(a):
            border = a & ~ndi.binary_erosion(a)
            return float((2 * q[a] - 1).sum() + 0.35 * g[border].sum())

        base = energy(old)
        variants = []
        for dy, dx, delta in (
            (0, 0, 0.6),
            (0, 0, -0.6),
            (0.5, 0, 0),
            (-0.5, 0, 0),
            (0, 0.5, 0),
            (0, -0.5, 0),
            (0, 0, 1.1),
            (0, 0, -1.1),
        ):
            a = (
                ndi.map_coordinates(
                    signed,
                    [yy - dy, xx - dx],
                    order=1,
                    mode="constant",
                    cval=-10,
                )
                + delta
                + 0.45 * (q - 0.5)
            ) > 0
            a &= valid[w] & ~holes
            if (
                np.array_equal(a, old)
                or topology(a) != topology(old)
                or (a ^ old).sum() > 0.20 * old.sum()
            ):
                continue
            gain = energy(a) - base
            if gain > 0:
                variants.append((gain, a))
        for _, a in sorted(variants, key=lambda x: -x[0])[:2]:
            if len(new) >= max_new:
                break
            add(a, w, c, "level-set")
        if len(new) >= max_new:
            break
        # Distinct chromatic low-probability enclosed region, conservative shadow rejection.
        inner = ndi.binary_erosion(old) & (q <= 0.20) & valid[w]
        labels, n = ndi.label(inner)
        for k in range(1, n + 1):
            if len(new) >= max_new:
                break
            hole = labels == k
            if (
                hole.sum() * gsd[0] * gsd[1] < 2
                or hole.sum() > 0.35 * old.sum()
            ):
                continue
            ring = ndi.binary_dilation(hole, iterations=2) & old & ~hole
            if not ring.any() or q[ring].mean() < 0.65:
                continue
            a = old & ~hole
            if topology(a) != (1, topology(old)[1] + 1):
                continue
            colors = rgb[w].astype(float) / 255.0
            inside = np.median(colors[hole], axis=0)
            outside = np.median(colors[ring], axis=0)
            chroma = lambda z: z / max(0.03, z.sum())
            if (
                np.linalg.norm(chroma(inside) - chroma(outside)) < 0.06
                or np.linalg.norm(inside - outside) < 0.12
            ):
                continue
            add(a, w, c, "courtyard")
    validate_pool([*pool, *new], valid.shape)
    return new, {
        "generated": dict(stats),
        "total": len(new),
        "budget": max_new,
        "reference_labels_used": False,
        "qualified": False,
    }
