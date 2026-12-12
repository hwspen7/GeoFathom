"""Bounded native-grid reconstruction using image evidence and continuous rings.

The inference API accepts no references. Original masks remain alternatives.
Geometry is in pixel-edge coordinates, not a claim of subpixel survey accuracy.
"""

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from rasterio.features import shapes, rasterize
from rasterio.transform import Affine
from shapely.geometry import shape, Polygon, mapping
from .building_candidate_pool import candidate, mask, window, validate_pool
from .building_urban_fusion import topology, hole_mask
from .building_four_model import append_unique

POLICY = {
    "max_parents": 96,
    "max_new": 384,
    "max_local_pixels": 65536,
    "segment_offset_px": 2.0,
    "max_area_change": 0.30,
    "min_object_pixels": 9,
    "max_vertices": 64,
    "max_hole_candidates": 32,
    "max_small_candidates": 48,
}


def image_edges(rgb):
    # RGB channels, not grayscale alone (equal-luminance roofs can differ).
    a = ndi.gaussian_filter(
        rgb.astype(np.float32) / 255.0, sigma=(0.65, 0.65, 0)
    )
    gx = ndi.sobel(a, axis=1) / 8.0
    gy = ndi.sobel(a, axis=0) / 8.0
    return gx, gy, np.sqrt((gx * gx + gy * gy).sum(axis=2))


def sample(a, xy):
    # Raster samples have their centres at half-integer coordinates.
    return ndi.map_coordinates(
        a, [xy[:, 1] - 0.5, xy[:, 0] - 0.5], order=1, mode="nearest"
    )


def polygon_mask(poly, shape_):
    return rasterize(
        [(mapping(poly), 1)],
        out_shape=shape_,
        transform=Affine.identity(),
        dtype="uint8",
    ).astype(bool)


def polygon_of(m):
    items = [
        shape(g)
        for g, v in shapes(
            m.astype(np.uint8),
            mask=m,
            connectivity=4,
            transform=Affine.identity(),
        )
        if v == 1
    ]
    return (
        items[0]
        if len(items) == 1
        and items[0].geom_type == "Polygon"
        and items[0].is_valid
        else None
    )


def line_fit(ring, gx, gy, p, offset=2.0):
    """Fit each segment to oriented RGB gradients, then intersect adjacent lines.

    Independent normal offsets are sampled at half-pixel increments. Reject
    unstable intersections rather than forcing orthogonality onto curved roofs.
    """
    xy = np.asarray(ring.coords[:-1], float)
    if not 3 <= len(xy) <= POLICY["max_vertices"]:
        return None
    nxt = np.roll(xy, -1, axis=0)
    d = nxt - xy
    length = np.linalg.norm(d, axis=1)
    if np.any(length < 1.0):
        return None
    n = np.column_stack([-d[:, 1], d[:, 0]]) / length[:, None]
    constants = []
    gains = []
    for i in range(len(xy)):
        pts = (
            xy[i]
            + np.linspace(0.12, 0.88, min(48, max(4, int(length[i] * 2))))[
                :, None
            ]
            * d[i]
        )

        def strength(t):
            z = pts + t * n[i]
            if (
                (z[:, 0] < 0.5).any()
                or (z[:, 1] < 0.5).any()
                or (z[:, 0] > p.shape[1] - 0.5).any()
                or (z[:, 1] > p.shape[0] - 0.5).any()
            ):
                return -1.0
            g = np.stack(
                [
                    n[i, 0] * sample(gx[:, :, k], z)
                    + n[i, 1] * sample(gy[:, :, k], z)
                    for k in range(3)
                ],
                1,
            )
            semantic = np.abs(sample(p, z + n[i]) - sample(p, z - n[i]))
            return float(
                np.sqrt((g * g).sum(1)).mean()
                + 0.20 * semantic.mean()
                - 0.012 * abs(t)
            )

        grid = np.arange(-offset, offset + 0.01, 0.5)
        best = max(grid, key=lambda t: (strength(t), -abs(t), -t))
        gain = strength(best) - strength(0.0)
        if gain < 0.015:
            best = 0.0
            gain = 0.0
        constants.append(float(n[i] @ xy[i] + best))
        gains.append(gain)
    if max(gains, default=0.0) <= 0:
        return None
    out = []
    for i in range(len(xy)):
        mat = np.stack([n[i - 1], n[i]])
        if abs(np.linalg.det(mat)) < 0.15:
            return None
        z = np.linalg.solve(mat, [constants[i - 1], constants[i]])
        if np.linalg.norm(z - xy[i]) > offset * 2.5:
            return None
        out.append(z.tolist())
    return out


def graph_cut(m, p, rgb, valid, *, band=5):
    """Exact binary min-cut on a local trimap with color-sensitive pairwise costs."""
    h, w = m.shape
    if m.size > POLICY["max_local_pixels"]:
        return None
    inner = ndi.binary_erosion(m, iterations=band)
    outer = ndi.binary_dilation(m, iterations=band) & valid
    inner &= valid
    if not inner.any() and (m & valid).any():
        dist = ndi.distance_transform_edt(m & valid)
        inner.flat[int(dist.argmax())] = True
    if not inner.any() or not (outer & ~inner).any():
        return None
    q = np.clip(p, 0.001, 0.999)
    # Weak shape prior keeps narrow roof features from disappearing.
    unary_fg = -np.log(q) + 0.35 * (~m)
    unary_bg = -np.log1p(-q) + 0.35 * m
    # Robust local appearance likelihood: the seed and surrounding observed
    # background may support a roof whose semantic extent is incomplete.
    rgb = rgb.astype(np.float32) / 255.0
    outside = valid & ~outer
    if inner.sum() >= 4 and outside.sum() >= 8:
        fc = np.median(rgb[inner], axis=0)
        bc = np.median(rgb[outside], axis=0)
        fs = np.maximum(
            np.median(np.abs(rgb[inner] - fc), axis=0) * 1.4826, 0.06
        )
        bs = np.maximum(
            np.median(np.abs(rgb[outside] - bc), axis=0) * 1.4826, 0.06
        )
        df = np.minimum(8.0, np.mean(((rgb - fc) / fs) ** 2, axis=2))
        db = np.minimum(8.0, np.mean(((rgb - bc) / bs) ** 2, axis=2))
        if np.linalg.norm(fc - bc) > 0.08:
            unary_fg += 0.35 * df
            unary_bg += 0.35 * db
    index = np.arange(m.size, dtype=np.int32).reshape(m.shape)
    s = m.size
    t = s + 1
    ids = index.ravel()
    scale = 100
    fg = np.rint(unary_fg * scale).astype(np.int64).ravel()
    bg = np.rint(unary_bg * scale).astype(np.int64).ravel()
    # Source side is foreground: source->pixel cost BG; pixel->sink cost FG.
    bg[inner.ravel()] = 1_000_000
    fg[(~outer).ravel()] = 1_000_000
    rows = [np.full(m.size, s), ids]
    cols = [ids, np.full(m.size, t)]
    weights = [bg, fg]
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        cost = (
            np.maximum(
                1,
                np.rint(
                    85 * np.exp(-np.sum((rgb[a] - rgb[b]) ** 2, axis=2) / 0.025)
                ),
            )
            .astype(np.int64)
            .ravel()
        )
        x = index[a].ravel()
        y = index[b].ravel()
        rows.extend([x, y])
        cols.extend([y, x])
        weights.extend([cost, cost])
    cap = coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(m.size + 2, m.size + 2),
    ).tocsr()
    flow = maximum_flow(cap, s, t)
    residual = cap - flow.flow
    residual.data[residual.data <= 0] = 0
    residual.eliminate_zeros()
    seen = breadth_first_order(
        residual, s, directed=True, return_predecessors=False
    )
    out = np.zeros(m.size + 2, bool)
    out[seen] = True
    return out[: m.size].reshape(h, w) & valid


def objective(m, p, edge):
    # Region confidence + edge evidence. Evaluated on the same local domain.
    area = max(1, int(m.sum()))
    perimeter = m & ~ndi.binary_erosion(m)
    return (
        float(((2 * p - 1) * m).sum() / area + 0.45 * edge[perimeter].mean())
        if perimeter.any()
        else -1.0
    )


def reconstruction(pool, uni, lora, valid, rgb, gsd):
    validate_pool(pool, valid.shape)
    if valid.size > 1_048_576 or min(gsd) <= 0:
        raise ValueError("Bounded native grid required.")
    p = np.where(
        valid, 0.8 * np.maximum(uni, 0) + 0.2 * np.maximum(lora, 0), 0.0
    )
    gx, gy, edge = image_edges(rgb)
    # Deduplicate spatially identical masks across source families for fitting
    # only. Original source attribution and alternatives remain intact.
    unique = {}
    rejected = Counter()
    for i, c in enumerate(pool):
        k = (tuple(c["box"]), tuple(c["runs"]))
        unique.setdefault(k, i)

    def parent_rank(i):
        c = pool[i]
        m = mask(c)
        w = window(c)
        return (-float(p[w][m].mean()), -int(m.sum()), i)

    ranked = sorted(unique.values(), key=parent_rank)
    # Spatial diversity: cycle across bins instead of exhausting one roof.
    bins = {}
    for i in ranked:
        y, x, h, w = pool[i]["box"]
        bins.setdefault(((y + h // 2) // 96, (x + w // 2) // 96), []).append(i)
    order = []
    for level in range(max(map(len, bins.values()), default=0)):
        for key in sorted(bins):
            if level < len(bins[key]):
                order.append(bins[key][level])
        if len(order) >= POLICY["max_parents"]:
            break
    new = []
    for i in order[: POLICY["max_parents"]]:
        c = pool[i]
        y, x, h, w = c["box"]
        m = mask(c)
        if m.sum() < 9 or topology(m)[0] != 1:
            continue
        yy, xx = max(0, y - 6), max(0, x - 6)
        ey, ex = min(valid.shape[0], y + h + 6), min(valid.shape[1], x + w + 6)
        win = (slice(yy, ey), slice(xx, ex))
        local = np.zeros((ey - yy, ex - xx), bool)
        if local.size > POLICY["max_local_pixels"]:
            rejected["local_budget"] += 1
            continue
        local[y - yy : y - yy + h, x - xx : x - xx + w] = m
        v = valid[win]
        q = p[win]
        g = edge[win]
        if (local & ~v).any():
            continue
        base = polygon_of(local)
        if base is None:
            continue
        alternatives = []
        # Exact minimum-cut boundary reconstruction followed by vector fitting.
        cut = graph_cut(local, q, rgb[win], v, band=5)
        if cut is not None:
            alternatives.append(("cut", cut, None))
        for start in (
            base,
            polygon_of(cut) if cut is not None and cut.any() else None,
        ):
            if start is None:
                continue
            simple = start.simplify(0.8, preserve_topology=True)
            if simple.geom_type != "Polygon":
                continue
            outer = line_fit(simple.exterior, gx[win], gy[win], q)
            if outer is None:
                outer = list(simple.exterior.coords)
            holes = []
            for ring in simple.interiors:
                fitted = line_fit(ring, gx[win], gy[win], q)
                holes.append(
                    fitted if fitted is not None else list(ring.coords)
                )
            poly = Polygon(outer, holes)
            if not poly.is_valid or poly.is_empty:
                continue
            bx, by, exx, eyy = poly.bounds
            if min(bx, by) < 0 or exx > local.shape[1] or eyy > local.shape[0]:
                continue
            alternatives.append(
                ("vector", polygon_mask(poly, local.shape), poly)
            )
        old_holes = hole_mask(local)
        for kind, m2, poly in alternatives:
            if (
                not m2.any()
                or (m2 & ~v).any()
                or topology(m2) != topology(local)
            ):
                rejected["topology_or_support"] += 1
                continue
            if (m2 ^ local).sum() > 0.30 * local.sum() or np.array_equal(
                m2, local
            ):
                continue
            # Retain hole interiors even if their boundary is refined.
            if (m2 & ndi.binary_erosion(old_holes)).any():
                continue
            if objective(m2, q, g) < objective(local, q, g) - 0.025:
                rejected["image_objective"] += 1
                continue
            poly = poly if poly is not None else polygon_of(m2)
            if poly is None:
                continue
            # Retain genuine continuous vector rings and the native raster
            # used for competition, with reproducible coordinates.
            rings = [
                [[float(a + xx), float(b + yy)] for a, b in ring.coords]
                for ring in [poly.exterior, *poly.interiors]
            ]
            alt = candidate(
                m2,
                offset=(yy, xx),
                family=c["family"],
                source="reconstruct-" + kind,
                representation="generated",
                metadata={
                    "parent": i,
                    "rings_xy": rings,
                    "area_change_fraction": float(
                        (m2 ^ local).sum() / local.sum()
                    ),
                    "image_objective_gain": objective(m2, q, g)
                    - objective(local, q, g),
                },
            )
            if alt:
                new.append(alt)
    # Courtyard recovery is a separate hypothesis, requiring an enclosed low
    # probability island supported by both models and an observed RGB edge.
    holes_added = 0
    for i in order[: POLICY["max_parents"]]:
        c = pool[i]
        w = window(c)
        m = mask(c)
        if m.sum() < 64:
            continue
        interior = ndi.binary_erosion(m, iterations=2)
        low = interior & (uni[w] < 0.30) & (lora[w] < 0.35) & valid[w]
        ids, n = ndi.label(low)
        for j in range(1, n + 1):
            h = ids == j
            if h.sum() < 9 or h.sum() > 0.35 * m.sum():
                continue
            ring = ndi.binary_dilation(h) & ~h
            if (
                not ring.any()
                or p[w][ring].mean() < 0.55
                or edge[w][ring].mean() < 0.035
            ):
                continue
            m2 = m & ~h
            if topology(m2) != (1, topology(m)[1] + 1):
                continue
            alt = candidate(
                m2,
                offset=c["box"][:2],
                family=c["family"],
                source="reconstruct-courtyard",
                representation="generated",
                metadata={"parent": i, "new_hole_pixels": int(h.sum())},
            )
            if alt:
                new.append(alt)
                holes_added += 1
            if holes_added >= POLICY["max_hole_candidates"]:
                break
        if holes_added >= POLICY["max_hole_candidates"]:
            break
    # Independent small-roof reconstruction: weak semantic islands are seeds,
    # not an absolute mask. RGB cut can recover surrounding roof extent.
    labels, n = ndi.label(valid & (np.maximum(uni, lora) >= 0.30))
    small = 0
    for j, w in enumerate(ndi.find_objects(labels), 1):
        if w is None:
            continue
        seed = labels[w] == j
        area = seed.sum() * gsd[0] * gsd[1]
        if not 4 <= area <= 100 or seed.sum() < 9:
            continue
        if max(float(uni[w][seed].mean()), float(lora[w][seed].mean())) < 0.45:
            continue
        yy, xx = max(0, w[0].start - 6), max(0, w[1].start - 6)
        ey, ex = min(valid.shape[0], w[0].stop + 6), min(
            valid.shape[1], w[1].stop + 6
        )
        win = (slice(yy, ey), slice(xx, ex))
        m = np.zeros((ey - yy, ex - xx), bool)
        m[
            w[0].start - yy : w[0].stop - yy, w[1].start - xx : w[1].stop - xx
        ] = seed
        cut = graph_cut(
            m, np.maximum(uni[win], lora[win]), rgb[win], valid[win], band=2
        )
        if (
            cut is None
            or topology(cut)[0] != 1
            or not 9 <= cut.sum()
            or cut.sum() * gsd[0] * gsd[1] > 150
        ):
            continue
        if (m & cut).sum() < 0.6 * m.sum() or edge[win][
            cut & ~ndi.binary_erosion(cut)
        ].mean() < 0.025:
            continue
        alt = candidate(
            cut,
            offset=(yy, xx),
            family="semantic",
            source="reconstruct-small",
            representation="generated",
            metadata={"seed_area_m2": float(area)},
        )
        if alt:
            new.append(alt)
            small += 1
        if small >= POLICY["max_small_candidates"]:
            break
    accepted, limits = append_unique(pool, new, valid.shape, POLICY["max_new"])
    return accepted, {
        "parents": min(len(order), POLICY["max_parents"]),
        "unique_parents": len(unique),
        "generated": len(new),
        "accepted": len(accepted),
        "rejected": dict(rejected),
        "limits": limits,
        "sources": dict(Counter(c["source"] for c in accepted)),
    }
