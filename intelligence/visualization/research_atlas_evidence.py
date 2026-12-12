"""Bounded supplementary native raster evidence; no resampling or fabricated dates."""

import numpy as np

MAX_EXTRA_BYTES = 8_000_000


def capture_frames(frames, grid, labels, *, times=None, unit, existing_bytes=0):
    from .research_figures import _pack, MAX_CELLS

    if not 2 <= len(frames) <= 4 or len(labels) != len(frames):
        raise ValueError("Invalid atlas frame count")
    if times is not None and (
        len(times) != len(frames)
        or not np.isfinite(times).all()
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("Invalid atlas observation times")
    support = np.logical_and.reduce([np.isfinite(a) for a in frames])
    if not support.any() or support.size > MAX_CELLS:
        return None
    packed = []
    total = 0
    for a in frames:
        if list(a.shape) != grid["shape"]:
            raise ValueError("Atlas frame grid differs")
        b = _pack(np.where(support, a, np.nan))
        total += len(b)
        if total > MAX_EXTRA_BYTES or existing_bytes + total > 24_000_000:
            return None
        packed.append(b)
    return {
        "protocol": "atlas_frames_v1",
        "grid": grid,
        "frames": packed,
        "labels": list(labels),
        "times": None if times is None else [float(t) for t in times],
        "unit": unit,
        "common_pixels": int(support.sum()),
    }


def read_frames(data, maximum_count):
    from .research_figures import _unpack

    if (
        data.get("protocol") != "atlas_frames_v1"
        or not 2 <= len(data["frames"]) <= 4
        or len(data["labels"]) != len(data["frames"])
    ):
        raise ValueError("Invalid temporal atlas evidence")
    if sum(len(b) for b in data["frames"]) > MAX_EXTRA_BYTES:
        raise ValueError("Temporal atlas byte cap exceeded")
    arrays = [_unpack(b, data["grid"]["shape"]) for b in data["frames"]]
    mask = np.isfinite(arrays[0])
    if not 0 < int(mask.sum()) == data["common_pixels"] <= maximum_count or any(
        not np.array_equal(np.isfinite(a), mask) for a in arrays
    ):
        raise ValueError("Temporal atlas common support differs")
    t = data["times"]
    if t is not None and (
        len(t) != len(arrays)
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("Temporal atlas time axis differs")
    return arrays, data["grid"]
