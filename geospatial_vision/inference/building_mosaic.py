"""Bounded native-grid mosaicking for external building predictors.

Tile ownership is a complete, disjoint midpoint partition. Merge evidence is
restricted to shared observations, mutual best matches and distinct tile
membership. No proximity-only merges, label dilation or fabricated coverage.
"""

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from imagery.raster import RasterError
from .building_external import windows

MAX_PIXELS = 16_777_216
MAX_TILE_PIXELS = 33_554_432
MAX_TILES = 2048
MAX_INSTANCES = 100_000


@dataclass(frozen=True)
class InstanceTile:
    y: int
    x: int
    ids: np.ndarray


def layout(shape, size, stride):
    if (
        len(shape) != 2
        or min(shape) < 1
        or max(shape) > 20000
        or np.prod(shape) > MAX_PIXELS
    ):
        raise RasterError("AOI exceeds the 16.8-million-pixel mosaic budget.")
    if (
        type(size) is not int
        or type(stride) is not int
        or not 1 <= stride < size <= 1024
    ):
        raise RasterError("Choose a positive overlapping tile configuration.")

    # Reject pathological strides before materializing millions of windows.
    def count(n):
        last = max(0, n - size)
        return last // stride + 1 + int(last % stride != 0)

    rows, cols = (count(int(n)) for n in shape)
    if (
        rows * cols > MAX_TILES
        or rows * cols * min(size, shape[0]) * min(size, shape[1])
        > MAX_TILE_PIXELS
    ):
        raise RasterError("AOI tile count or retained overlap budget exceeded.")
    return windows(shape, size, stride)


def _cuts(starts, extents, n):
    centers = [s + extents[s] / 2 for s in starts]
    return [0] + [int((a + b) / 2) for a, b in zip(centers, centers[1:])] + [n]


def core_windows(tiles, shape):
    ys = sorted({y for y, x, h, w in tiles})
    xs = sorted({x for y, x, h, w in tiles})
    yc = _cuts(ys, {y: h for y, x, h, w in tiles}, shape[0])
    xc = _cuts(xs, {x: w for y, x, h, w in tiles}, shape[1])
    ymap = {v: i for i, v in enumerate(ys)}
    xmap = {v: i for i, v in enumerate(xs)}
    result = []
    for y, x, h, w in tiles:
        i, j = ymap[y], xmap[x]
        a, b, c, d = yc[i], yc[i + 1], xc[j], xc[j + 1]
        if not (y <= a < b <= y + h and x <= c < d <= x + w):
            raise RasterError("Tile cores do not cover their ownership cells.")
        result.append((a, c, b - a, d - c))
    return result


def overlap_matches(a, b, *, minimum_iou=0.5, minimum_pixels=9):
    y = max(a.y, b.y)
    x = max(a.x, b.x)
    bottom = min(a.y + a.ids.shape[0], b.y + b.ids.shape[0])
    right = min(a.x + a.ids.shape[1], b.x + b.ids.shape[1])
    if bottom <= y or right <= x:
        return [], 0
    p = a.ids[y - a.y : bottom - a.y, x - a.x : right - a.x]
    q = b.ids[y - b.y : bottom - b.y, x - b.x : right - b.x]
    joint = (p > 0) & (q > 0)
    if not joint.any():
        return [], 0
    aa = np.bincount(p.ravel())
    bb = np.bincount(q.ravel())
    pairs, counts = np.unique(
        np.column_stack((p[joint], q[joint])), axis=0, return_counts=True
    )
    candidates = []
    first = {}
    second = {}
    for (i, j), n in zip(pairs, counts):
        i, j, n = int(i), int(j), int(n)
        iou = n / (int(aa[i]) + int(bb[j]) - n)
        # Keep subthreshold competitors in the ambiguity ranking. Otherwise
        # a 0.51/0.49 split could incorrectly appear to be an unambiguous link.
        if n >= minimum_pixels:
            v = (iou, n, i, j)
            first.setdefault(i, []).append(v)
            second.setdefault(j, []).append(v)
            if iou >= minimum_iou:
                candidates.append(v)

    # Require unambiguous mutual best; close alternatives are reported, not merged.
    def unique_best(items, v):
        rank = sorted(items, reverse=True)
        return rank[0] == v and (
            len(rank) == 1 or rank[0][0] - rank[1][0] > 0.05
        )

    accepted = [
        v
        for v in candidates
        if unique_best(first[v[2]], v) and unique_best(second[v[3]], v)
    ]
    return accepted, len(candidates) - len(accepted)


def stitch(tiles, shape, size, stride, *, minimum_iou=0.5):
    expected = layout(shape, size, stride)
    if len(tiles) != len(expected) or not 0.5 <= minimum_iou <= 1:
        raise RasterError("Incomplete mosaic or invalid match threshold.")
    cores = core_windows(expected, shape)
    parents = {}
    members = {}
    for index, (tile, (y, x, h, w)) in enumerate(zip(tiles, expected)):
        if (
            (tile.y, tile.x, tile.ids.shape) != (y, x, (h, w))
            or tile.ids.dtype != np.int32
            or np.any(tile.ids < 0)
            or int(tile.ids.max()) > 20000
        ):
            raise RasterError("Invalid aligned tile instance grid.")
        for i in np.unique(tile.ids):
            if i:
                k = (index, int(i))
                parents[k] = k
                members[k] = {index}
        if len(parents) > MAX_INSTANCES:
            raise RasterError("Mosaic instance graph exceeds its allowance.")

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    edges = []
    ambiguous = 0
    for i, a in enumerate(tiles):
        for j in range(i + 1, len(tiles)):
            b = tiles[j]
            if b.y >= a.y + a.ids.shape[0]:
                break
            if b.x >= a.x + a.ids.shape[1] or b.x + b.ids.shape[1] <= a.x:
                continue
            matches, rejected = overlap_matches(a, b, minimum_iou=minimum_iou)
            ambiguous += rejected
            edges.extend((v[0], v[1], (i, v[2]), (j, v[3])) for v in matches)
            if len(edges) > 4 * MAX_INSTANCES:
                raise RasterError("Mosaic overlap graph exceeds its allowance.")
    joined = 0
    conflicts = 0
    for _, _, a, b in sorted(edges, key=lambda v: (-v[0], -v[1], v[2], v[3])):
        a, b = root(a), root(b)
        if a == b:
            continue
        if members[a] & members[b]:
            conflicts += 1
            continue
        if b < a:
            a, b = b, a
        parents[b] = a
        members[a].update(members.pop(b))
        joined += 1
    lookup = {}
    grid = np.zeros(shape, np.int32)
    for index, (tile, (y, x, h, w)) in enumerate(zip(tiles, cores)):
        values = tile.ids[
            y - tile.y : y - tile.y + h, x - tile.x : x - tile.x + w
        ]
        remap = np.zeros(int(tile.ids.max()) + 1, np.int32)
        for i in np.unique(values):
            if i:
                k = root((index, int(i)))
                remap[i] = lookup.setdefault(k, len(lookup) + 1)
        grid[y : y + h, x : x + w] = remap[values]
    # Connected labeling of equal-valued cells, not binary connectivity:
    # adjacent buildings remain distinct; disconnected fragments are explicit.
    result = label(grid, background=0, connectivity=1).astype(np.int32)
    if int(result.max()) > MAX_INSTANCES:
        raise RasterError("Mosaic output instance count exceeds its allowance.")
    if not np.array_equal(result > 0, grid > 0):
        raise RasterError("Mosaic lost owned foreground support.")
    return result, {
        "tiles": len(tiles),
        "local_instances": len(parents),
        "accepted_links": joined,
        "ambiguous_links": ambiguous,
        "conflicting_links": conflicts,
        "disconnected_fragments": int(result.max()) - len(lookup),
        "instances": int(result.max()),
        "foreground_pixels": int((result > 0).sum()),
        "ownership": "disjoint_midpoint_cores",
        "minimum_overlap_iou": minimum_iou,
        "limitation": "Unmatched seam fragments remain separate; no guarantee of perfect identity.",
    }


def semantic_mosaic(shape, predict, read, *, size=512, stride=384):
    """Blend observed probability tiles; masked pixels never receive output."""
    grid = layout(shape, size, stride)
    total = np.zeros(shape, np.float32)
    weight = np.zeros(shape, np.float32)
    taper = np.maximum(
        np.outer(np.hanning(size), np.hanning(size)), 1e-6
    ).astype(np.float32)
    predicted = 0
    skipped = 0
    for y, x, h, w in grid:
        rgb, valid = read(y, x, h, w)
        if valid.shape != (h, w) or valid.dtype != np.bool_:
            raise RasterError("Invalid semantic tile validity grid.")
        if not valid.any():
            skipped += 1
            continue
        p = np.asarray(predict(rgb), np.float32)
        predicted += 1
        if (
            p.shape != (h, w)
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise RasterError("Invalid semantic tile prediction.")
        local = taper[:h, :w] * valid
        total[y : y + h, x : x + w] += p * local
        weight[y : y + h, x : x + w] += local
    valid = weight > 0
    np.divide(total, weight, out=total, where=valid)
    total[~valid] = -1
    return {"probability": total, "valid": valid}, {
        "tiles": len(grid),
        "predicted_tiles": predicted,
        "skipped_unknown_tiles": skipped,
        "valid_pixels": int(valid.sum()),
    }
