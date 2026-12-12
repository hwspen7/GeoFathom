"""Alternative affinity/boundary instance partition for the existing ten heads."""

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.segmentation import watershed


def affinity_decode(
    raw, valid, *, offset_scale, threshold=0.5, affinity=0.55, min_pixels=4
):
    from .building_native_instance import decode_native

    raw = np.asarray(raw, np.float32)
    valid = np.asarray(valid)
    if (
        raw.shape != (10, *valid.shape)
        or valid.dtype != np.bool_
        or not np.isfinite(raw[:, valid]).all()
    ):
        raise ValueError("Invalid affinity fields")
    p = expit(raw)
    centers, _ = decode_native(
        raw,
        valid,
        offset_scale=offset_scale,
        threshold=threshold,
        min_pixels=min_pixels,
    )
    fg = valid & (p[0] >= threshold) & ~((p[6] > 0.7) & (p[0] < 0.8))
    index = np.full(valid.shape, -1, np.int32)
    index[fg] = np.arange(fg.sum(), dtype=np.int32)
    n = int(fg.sum())
    if not n:
        return np.zeros(valid.shape, np.int32), {
            "components": 0,
            "qualified": False,
        }
    if n > 1_048_576:
        raise ValueError("Affinity grid exceeds ROI budget")
    # Graph links require directional affinity and cannot cross a strong
    # learned boundary unless both endpoints vote for the same center ID.
    hr = fg[:, :-1] & fg[:, 1:] & (p[8, :, :-1] >= affinity)
    vr = fg[:-1, :] & fg[1:, :] & (p[9, :-1, :] >= affinity)
    same_h = (centers[:, :-1] == centers[:, 1:]) & (centers[:, :-1] > 0)
    same_v = (centers[:-1, :] == centers[1:, :]) & (centers[:-1, :] > 0)
    hr &= (np.maximum(p[1, :, :-1], p[1, :, 1:]) < 0.65) | same_h
    vr &= (np.maximum(p[1, :-1, :], p[1, 1:, :]) < 0.65) | same_v
    i = np.r_[index[:, :-1][hr], index[:-1, :][vr]]
    j = np.r_[index[:, 1:][hr], index[1:, :][vr]]
    graph = coo_matrix(
        (np.ones(len(i), np.uint8), (i, j)), shape=(n, n)
    ).tocsr()
    count, labels = connected_components(graph, directed=False)
    pieces = np.zeros(valid.shape, np.int32)
    pieces[fg] = labels + 1
    # Seed only sufficiently supported connected affinity pieces. Recover
    # disconnected weak-boundary pixels by a distance/boundary watershed.
    sizes = np.bincount(pieces.ravel())
    good = (pieces > 0) & (sizes[pieces] >= min_pixels)
    markers = np.where(good, pieces, 0)
    groups, _ = ndi.label(fg)
    for k, w in enumerate(ndi.find_objects(groups), 1):
        m = groups[w] == k
        if m.sum() >= min_pixels and not markers[w][m].any():
            y, x = np.nonzero(m)
            i = np.argmax(p[2][w][m] + p[3][w][m])
            count += 1
            markers[w][y[i], x[i]] = count
    # Corners raise local boundary cost only; they do not establish identity.
    cost = p[1] + 0.25 * p[7] - 0.5 * p[2]
    out = watershed(cost, markers, mask=fg, connectivity=1).astype(np.int32)
    from .building_identity_metrics import compact

    return compact(out).astype(np.int32), {
        "graph_components": int(count),
        "seeded_pixels": int((markers > 0).sum()),
        "qualified": False,
    }
