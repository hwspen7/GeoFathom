"""Directed native D8 channel graph evidence, independent of display sampling."""

import numpy as np
from .research_atlas import SpatialSupportError, _digest

# Offset index 1..8, zero is no directed channel edge.
OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def capture(dst, valid, edges):
    h, w = valid.shape
    flat = np.asarray(dst).ravel()
    ids = np.asarray(edges, dtype=np.int64)
    receivers = flat[ids]
    dr = receivers // w - ids // w
    dc = receivers % w - ids % w
    codes = np.where(valid, 0.0, np.nan).ravel()
    for code, (r, c) in enumerate(OFFSETS, 1):
        codes[ids[(dr == r) & (dc == c)]] = code
    if int(np.count_nonzero(codes[ids])) != len(ids):
        raise ValueError("Non-neighbor D8 channel receiver")
    return codes.reshape(h, w)


def graph(codes, grid, *, expected_edges=None, expected_length=None):
    a = np.asarray(codes, dtype=float)
    h, w = a.shape
    if (
        list(a.shape) != grid["shape"]
        or not np.isin(a[np.isfinite(a)], np.arange(9)).all()
    ):
        raise ValueError("Invalid channel direction codes")
    ids = np.flatnonzero(np.isfinite(a.ravel()) & (a.ravel() > 0))
    r, c = np.divmod(ids, w)
    offset = np.asarray(OFFSETS)[a.ravel()[ids].astype(int) - 1]
    rr, cc = r + offset[:, 0], c + offset[:, 1]
    if (
        np.any((rr < 0) | (rr >= h) | (cc < 0) | (cc >= w))
        or not np.isfinite(a[rr, cc]).all()
    ):
        raise ValueError("Channel edge leaves verified support")
    to = rr * w + cc
    f = grid["affine"]
    length = np.hypot(offset[:, 0] * f[4], offset[:, 1] * f[0])
    if expected_edges is not None and len(ids) != expected_edges:
        raise ValueError("Channel edge count differs")
    if expected_length is not None and not np.isclose(
        length.sum(), expected_length, rtol=1e-10, atol=1e-8
    ):
        raise ValueError("Channel length differs from verified metric")
    # Validate the directed acyclic graph and compute the longest connected
    # path by topological accumulation, with deterministic tie resolution.
    from collections import deque

    successor = np.full(h * w, -1, np.int64)
    successor[ids] = to
    degree = np.bincount(to, minlength=h * w)
    active = np.union1d(ids, to)
    queue = deque(int(i) for i in active if not degree[i])
    distance = np.zeros(h * w)
    parent = np.full(h * w, -1, np.int64)
    processed = 0
    while queue:
        i = queue.popleft()
        processed += 1
        j = successor[i]
        if j < 0:
            continue
        dy, dx = divmod(int(j), w)
        iy, ix = divmod(i, w)
        d = distance[i] + np.hypot((dy - iy) * f[4], (dx - ix) * f[0])
        if d > distance[j]:
            distance[j] = d
            parent[j] = i
        degree[j] -= 1
        if not degree[j]:
            queue.append(int(j))
    if processed != len(active):
        raise ValueError("Cyclic native channel graph")
    path = []
    if len(active):
        end = int(active[np.argmax(distance[active])])
        while end >= 0:
            path.append(end)
            end = int(parent[end])
        path.reverse()

    def xy(i):
        r, c = np.divmod(i, w)
        return np.column_stack(
            (f[2] + (c + 0.5) * f[0], f[5] + (r + 0.5) * f[4])
        )

    return (
        xy(ids),
        xy(to),
        xy(np.asarray(path, dtype=np.int64)),
        {
            "edges": len(ids),
            "length_m": float(length.sum()),
            "longest_path_m": float(distance.max()),
            "direction_digest": _digest(a),
        },
    )
