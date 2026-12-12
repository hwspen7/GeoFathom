"""Conservative whole-instance shape alternatives from aligned model partitions."""

import numpy as np
from scipy import ndimage as ndi
from imagery.raster import RasterError
from .building_external import match_instances, corroborated_additions


# Fixed development candidate, not a fitted or independently qualified model.
def refine_shapes(primary, secondary, semantic, *, agreement=0.75, margin=0.15):
    """Replace a matched footprint only with a complete, noncolliding alternative.

    Use probability evidence on the symmetric difference, not on the entire
    building (which would drown boundary errors in its interior). Reject
    unknown pixels, other ownership, disconnected shapes and hole changes.
    This is an experimental raster shape change, not exact-support vector fitting.
    """
    valid = np.asarray(semantic["valid"])
    p = np.asarray(semantic["probability"])
    if (
        valid.ndim != 2
        or valid.dtype != np.bool_
        or p.shape != valid.shape
        or not np.isfinite(p[valid]).all()
        or np.any((p[valid] < 0) | (p[valid] > 1))
        or not 0.5 < agreement <= 1
        or not 0 <= margin <= 1
        or any(
            a.shape != valid.shape
            or a.dtype != np.int32
            or np.any(a < 0)
            or int(a.max(initial=0)) > 100000
            or np.any((a > 0) & ~valid)
            for a in (primary, secondary)
        )
    ):
        raise RasterError("Invalid shape refinement evidence.")
    result = primary.copy()
    boxes_a = ndi.find_objects(primary)
    boxes_b = ndi.find_objects(secondary)
    accepted = 0
    conflicts = 0
    topology = 0
    weak = 0
    unchanged = 0
    for m in match_instances(primary, secondary, minimum_iou=agreement):
        i, j = m["primary"], m["secondary"]
        a, b = boxes_a[i - 1], boxes_b[j - 1]
        window = tuple(
            slice(min(x.start, y.start), max(x.stop, y.stop))
            for x, y in zip(a, b)
        )
        old = primary[window] == i
        new = secondary[window] == j
        dest = result[window]
        added = new & ~old
        removed = old & ~new
        changed = added | removed
        if not changed.any():
            unchanged += 1
            continue
        # Original and current ownership are both immutable for other IDs.
        if np.any(new & ((primary[window] > 0) & ~old)) or np.any(
            new & (dest > 0) & (dest != i)
        ):
            conflicts += 1
            continue

        def holes(mask):
            return ndi.label(ndi.binary_fill_holes(mask) & ~mask)[1]

        if (
            ndi.label(old)[1] != 1
            or ndi.label(new)[1] != 1
            or holes(old) != holes(new)
            or int(new.sum()) < 9
            or abs(int(new.sum()) - int(old.sum())) > 0.2 * int(old.sum())
        ):
            topology += 1
            continue
        prob = p[window]
        # Both directional edits must be supported on average. A gain in one
        # direction cannot pay for an unsupported edit in the other direction.
        if (added.any() and float(prob[added].mean()) < 0.5 + margin) or (
            removed.any() and float(prob[removed].mean()) > 0.5 - margin
        ):
            weak += 1
            continue
        dest[old] = 0
        dest[new] = i
        accepted += 1
    return result, {
        "shape_replacements": accepted,
        "shape_conflicts": conflicts,
        "shape_topology_rejected": topology,
        "shape_weak_evidence": weak,
        "shape_unchanged": unchanged,
        "shape_agreement": agreement,
        "boundary_evidence_margin": margin,
    }


def refined_corroboration(
    primary, fast, secondary, semantic, *, agreement=0.6, support=0.7
):
    # Keep the previously established additive result as the reference candidate.
    # Refinement cannot admit extra objects through pixels removed from Precision.
    base, diag = corroborated_additions(
        primary, fast, secondary, semantic, agreement=agreement, support=support
    )
    result, shape_diag = refine_shapes(base, secondary, semantic)
    return result, {
        **diag,
        **shape_diag,
        "primary_preserved_before_shape_refinement": diag["primary_preserved"],
        "primary_preserved": bool(
            np.array_equal(result[primary > 0], primary[primary > 0])
        ),
        "policy": "corroborated_additive_then_guarded_shape_alternative",
        "qualified": False,
    }
