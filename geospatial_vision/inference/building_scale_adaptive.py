"""Bounded physically scaled instance inference, evidence-guided partitioning."""

from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.transform import resize
from skimage.segmentation import watershed
from skimage.measure import label
from .building_external import native_instances, match_instances
from .building_stream_instances import stream_instances


def scale_shape(shape, gsd, target):
    if target is None or any(v is None for v in gsd):
        return tuple(shape)
    x, y = map(float, gsd)
    if not np.isfinite([x, y, target]).all() or min(x, y, target) <= 0:
        raise ValueError("Invalid physical scale.")
    # Avoid inventing subpixel detail and unbounded enlargement.
    factors = np.clip([y / target, x / target], 0.125, 2.0)
    result = tuple(max(32, int(round(n * f))) for n, f in zip(shape, factors))
    if max(result) > 4096 or np.prod(result) > 4_194_304:
        raise ValueError("Physical scale exceeds pilot grid budget.")
    return result


def resize_observed(rgb, valid, shape):
    if rgb.shape != (*valid.shape, 3) or valid.dtype != np.bool_:
        raise ValueError("Invalid RGB validity support.")
    if tuple(shape) == valid.shape:
        return np.where(valid[..., None], rgb, 0).astype(np.uint8), valid.copy()
    aa = any(a < b for a, b in zip(shape, valid.shape))
    weight = resize(
        valid.astype(np.float32),
        shape,
        order=1,
        preserve_range=True,
        anti_aliasing=aa,
        mode="edge",
    )
    observed = weight >= 0.99
    image = np.zeros((*shape, 3), np.uint8)
    for band in range(3):
        a = resize(
            np.where(valid, rgb[..., band], 0).astype(np.float32),
            shape,
            order=1,
            preserve_range=True,
            anti_aliasing=aa,
            mode="edge",
        )
        image[..., band] = np.where(
            observed, np.clip(np.rint(a / np.maximum(weight, 1e-6)), 0, 255), 0
        ).astype(np.uint8)
    return image, observed


def infer_at_scale(rgb, valid, gsd, target, predict, scratch):
    shape = scale_shape(valid.shape, gsd, target)
    image, observed = resize_observed(rgb, valid, shape)
    scaled = np.zeros(shape, np.int32)

    def read(y, x, h, w):
        return image[y : y + h, x : x + w], observed[y : y + h, x : x + w]

    def tile(patch):
        return native_instances(
            predict(patch), patch.shape[:2], minimum_pixels=1
        )[0]

    def write(y, ids, support):
        scaled[y : y + len(ids)] = np.where(support, ids, 0)

    diag = stream_instances(
        shape, tile, read, write, Path(scratch), size=224, stride=168
    )
    # Inverse pixel-centre mapping; preserve discrete labels rather than
    # interpolating IDs. Native validity remains authoritative.
    iy = np.minimum(
        shape[0] - 1,
        ((np.arange(valid.shape[0]) + 0.5) * shape[0] / valid.shape[0]).astype(
            int
        ),
    )
    ix = np.minimum(
        shape[1] - 1,
        ((np.arange(valid.shape[1]) + 0.5) * shape[1] / valid.shape[1]).astype(
            int
        ),
    )
    native = label(
        np.where(valid, scaled[np.ix_(iy, ix)], 0), background=0, connectivity=1
    ).astype(np.int32)
    return native, {
        "target_gsd_m": target,
        "input_shape": list(valid.shape),
        "inference_shape": list(shape),
        "effective_gsd_m": [
            gsd[0] * valid.shape[1] / shape[1],
            gsd[1] * valid.shape[0] / shape[0],
        ]
        if None not in gsd
        else None,
        "native_instances": int(native.max()),
        "stream": diag,
    }


def _checked(arrays, semantic):
    v = np.asarray(semantic["valid"])
    p = np.asarray(semantic["probability"])
    if (
        v.ndim != 2
        or v.dtype != np.bool_
        or p.shape != v.shape
        or not np.isfinite(p[v]).all()
        or np.any((p[v] < 0) | (p[v] > 1))
        or any(
            a.shape != v.shape
            or a.dtype != np.int32
            or np.any(a < 0)
            or np.any((a > 0) & ~v)
            or int(a.max()) > 100000
            for a in arrays
        )
    ):
        raise ValueError("Invalid instance evidence.")
    return v, np.where(v, p, 0)


def fuse_scales(primary, secondary, semantic, *, support=0.65, agreement=0.5):
    """Retain complete primary IDs; admit only disjoint supported objects."""
    v, p = _checked((primary, secondary), semantic)
    result = primary.copy()
    next_id = int(result.max()) + 1
    matched = {
        m["secondary"]
        for m in match_instances(primary, secondary, minimum_iou=agreement)
    }
    added = overlap = unsupported = 0
    for j, w in enumerate(ndi.find_objects(secondary), 1):
        if w is None or j in matched:
            continue
        m = secondary[w] == j
        if (result[w][m] > 0).any():
            overlap += 1
            continue
        if m.sum() < 3 or p[w][m].mean() < support:
            unsupported += 1
            continue
        result[w][m] = next_id
        next_id += 1
        added += 1
    return result, {
        "matched": len(matched),
        "added": added,
        "overlap_rejected": overlap,
        "unsupported": unsupported,
    }


def guided_partition(
    primary, secondary, semantic, *, support=0.65, seed_fraction=0.12
):
    """Split a primary instance only with multiple distinct supported vector seeds.

    Watershed covers exactly the primary foreground, not a dilation. Never use
    reference labels to construct a prediction. Reject unsupported or tiny splits.
    """
    v, p = _checked((primary, secondary), semantic)
    result = np.zeros_like(primary)
    total = 0
    splits = 0
    rejected = 0
    for j, w in enumerate(ndi.find_objects(primary), 1):
        if w is None:
            continue
        mask = primary[w] == j
        sec = secondary[w]
        markers = np.zeros(mask.shape, np.int32)
        marker_count = 0
        for k in np.unique(sec[mask]):
            if k == 0:
                continue
            seed = mask & (sec == k)
            if (
                seed.sum() < max(3, seed_fraction * mask.sum())
                or p[w][seed].mean() < support
            ):
                continue
            # One marker per secondary instance, avoid fragmented seed support.
            cc, n = ndi.label(seed)
            counts = np.bincount(cc.ravel())
            counts[0] = 0
            seed = cc == int(np.argmax(counts))
            if seed.sum() < 3:
                continue
            marker_count += 1
            markers[seed] = marker_count
        partition = None
        if marker_count >= 2:
            distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            cost = (1 - p[w]) - 0.5 * distance / max(float(distance.max()), 1.0)
            candidate = watershed(
                cost, markers, mask=mask, connectivity=1
            ).astype(np.int32)
            if (candidate[mask] > 0).all() and all(
                (candidate == k).sum() >= 3 for k in range(1, marker_count + 1)
            ):
                partition = candidate
                splits += 1
            else:
                rejected += 1
        if partition is None:
            partition = mask.astype(np.int32)
            marker_count = 1
        result[w][mask] = partition[mask] + total
        total += marker_count
    if not np.array_equal(result > 0, primary > 0):
        raise ValueError("Guided partition changed foreground.")
    return result, {
        "split_primary_instances": splits,
        "rejected_splits": rejected,
        "output_instances": total,
    }
