"""Bounded native-grid instance disagreement and split/merge evidence."""

import numpy as np

MAX_PIXELS = 16_777_216
MAX_EDGES = 1_000_000


def instance_disagreement(
    primary, other, valid, *, minimum_pixels=9, minimum_fraction=0.1
):
    """Compare object partitions, not just foreground masks.

    An edge requires minimum overlap and fractional coverage of both objects.
    Split/merge names are relative to the primary partition, not ground truth
    unless the caller supplies independent reference instances as primary.
    Raw no-overlap and weak-overlap counts are kept separate.
    """
    a, b, valid = np.asarray(primary), np.asarray(other), np.asarray(valid)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.shape != valid.shape
        or valid.dtype != np.bool_
        or not 0 < a.size <= MAX_PIXELS
        or not np.issubdtype(a.dtype, np.integer)
        or not np.issubdtype(b.dtype, np.integer)
        or np.any(a < 0)
        or np.any(b < 0)
        or np.any((a > 0) & ~valid)
        or np.any((b > 0) & ~valid)
        or type(minimum_pixels) is not int
        or minimum_pixels < 1
        or not 0 < minimum_fraction <= 1
    ):
        raise ValueError("Invalid aligned instance disagreement inputs.")
    # Compact arbitrary positive integer IDs without allocating by maximum ID.
    aa, ac = np.unique(a[a > 0], return_counts=True)
    bb, bc = np.unique(b[b > 0], return_counts=True)
    joint = (a > 0) & (b > 0)
    raw_a = np.zeros(len(aa), dtype=np.int64)
    raw_b = np.zeros(len(bb), dtype=np.int64)
    degree_a = raw_a.copy()
    degree_b = raw_b.copy()
    edge_count = 0
    if joint.any():
        ai = np.searchsorted(aa, a[joint]).astype(np.int64)
        bi = np.searchsorted(bb, b[joint]).astype(np.int64)
        keys, counts = np.unique(ai * len(bb) + bi, return_counts=True)
        if len(keys) > MAX_EDGES:
            raise ValueError("Instance disagreement graph exceeds edge budget.")
        i, j = keys // len(bb), keys % len(bb)
        raw_a = np.bincount(i, minlength=len(aa))
        raw_b = np.bincount(j, minlength=len(bb))
        keep = (
            (counts >= minimum_pixels)
            & (counts >= minimum_fraction * ac[i])
            & (counts >= minimum_fraction * bc[j])
        )
        degree_a = np.bincount(i[keep], minlength=len(aa))
        degree_b = np.bincount(j[keep], minlength=len(bb))
        edge_count = int(keep.sum())

    def summarize(raw, degree):
        return {
            "instances": int(len(raw)),
            "no_overlap": int((raw == 0).sum()),
            "weak_overlap_only": int(((raw > 0) & (degree == 0)).sum()),
            "multiple_overlaps": int((degree > 1).sum()),
        }

    return {
        "primary": summarize(raw_a, degree_a),
        "other": summarize(raw_b, degree_b),
        "split_candidates": int((degree_a > 1).sum()),
        "merge_candidates": int((degree_b > 1).sum()),
        "significant_edges": edge_count,
        "minimum_overlap_pixels": minimum_pixels,
        "minimum_fraction_each_object": minimum_fraction,
        "interpretation": "Partition differences; not confirmed mapping errors without reference labels.",
    }
