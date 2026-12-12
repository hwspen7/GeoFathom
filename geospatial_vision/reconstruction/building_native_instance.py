"""Experimental native instance identity, geometry and topology supervision.

The legacy three-channel ONNX contract is deliberately unchanged. This path
requires fresh supervised training; it cannot manufacture a trained head.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.special import expit
import torch
from torch import nn
import torch.nn.functional as F

from .building_dino import DinoBuilding
from .building_learning import instance_targets, instance_loss

HEADS = (
    "mask",
    "boundary",
    "distance",
    "center",
    "dy",
    "dx",
    "hole",
    "corner",
    "right_affinity",
    "down_affinity",
)


class NativeDino(DinoBuilding):
    """Keep native RGB detail and add independently supervised identity heads."""

    def __init__(self, encoder, width=64):
        super().__init__(encoder, width=width)
        self.identity_head = nn.Sequential(
            nn.Conv2d(width // 2, width // 2, 3, padding=1),
            nn.GroupNorm(8, width // 2),
            nn.GELU(),
            nn.Conv2d(width // 2, 7, 1),
        )

    def forward(self, x):
        features = self.features(x)
        return torch.cat(
            (self.segmentation_head(features), self.identity_head(features)),
            dim=1,
        )


def native_targets(ids):
    """Build supervision after spatial augmentation, in the native pixel grid.

    Center/offset/hole targets are ignored for clipped instances. Offsets are
    dimensionless relative to the tile's maximum dimension, not a fixed GSD.
    Reference IDs never participate in inference.
    """
    ids = np.asarray(ids)
    if (
        ids.ndim != 2
        or not np.issubdtype(ids.dtype, np.integer)
        or (ids < 0).any()
    ):
        raise ValueError("Expected nonnegative instance IDs")
    dense = instance_targets((ids > 0).astype(np.uint8), ids)
    h, w = ids.shape
    scale = max(h, w)
    center = np.zeros(ids.shape, np.float32)
    dy, dx, holes, corners = [np.zeros_like(center) for _ in range(4)]
    identity_valid = np.ones_like(center)
    complete = np.ones_like(center)
    # Compact IDs before find_objects to avoid allocating by arbitrary ID.
    unique, inverse = np.unique(ids, return_inverse=True)
    compact = inverse.reshape(ids.shape) + (0 if unique[0] == 0 else 1)
    border = set(np.r_[compact[0], compact[-1], compact[:, 0], compact[:, -1]])
    for i, box in enumerate(ndi.find_objects(compact), 1):
        if box is None:
            continue
        m = compact[box] == i
        if i in border:
            identity_valid[box][m] = 0
            complete[box][m] = 0
            continue
        distance = ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(np.argmax(distance), m.shape)
        yy, xx = np.indices(m.shape)
        sigma = max(1.0, min(4.0, np.sqrt(m.sum()) / 10))
        heat = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma * sigma))
        center[box][m] = heat[m]
        dy[box][m] = (y - yy[m]) / scale
        dx[box][m] = (x - xx[m]) / scale
        hole = ndi.binary_fill_holes(m) & ~m & (ids[box] == 0)
        holes[box][hole] = 1
        # Discrete orthogonal contour turns; not a subpixel vertex label.
        p = np.pad(m, 1)
        top, bottom = p[:-2, 1:-1], p[2:, 1:-1]
        left, right = p[1:-1, :-2], p[1:-1, 2:]
        corners[box][m & (~top | ~bottom) & (~left | ~right)] = 1
    ar, ad = np.zeros_like(center), np.zeros_like(center)
    vr, vd = np.zeros_like(center), np.zeros_like(center)
    ar[:, :-1] = (ids[:, :-1] == ids[:, 1:]) & (ids[:, :-1] > 0)
    ad[:-1, :] = (ids[:-1, :] == ids[1:, :]) & (ids[:-1, :] > 0)
    vr[:, :-1] = (ids[:, :-1] > 0) | (ids[:, 1:] > 0)
    vd[:-1, :] = (ids[:-1, :] > 0) | (ids[1:, :] > 0)
    return np.concatenate(
        [
            dense,
            np.stack(
                [
                    center,
                    dy,
                    dx,
                    holes,
                    corners,
                    ar,
                    ad,
                    identity_valid,
                    complete,
                    vr,
                    vd,
                ]
            ),
        ]
    )


def native_loss(raw, target):
    if raw.ndim != 4 or raw.shape[1] != len(HEADS) or target.shape[1] != 16:
        raise ValueError("Native head/target layout mismatch")
    raw, target = raw.float(), target.float()
    mask, _, _, weight = target[:, :4].unbind(1)
    center, dy, dx, hole, corner, ar, ad, iv, complete, vr, vd = target[
        :, 5:
    ].unbind(1)

    def mean(loss, support):
        return (loss * support).sum() / support.sum().clamp_min(1)

    def binary(index, truth, support, boost=1.0):
        return mean(
            F.binary_cross_entropy_with_logits(
                raw[:, index], truth, reduction="none"
            ),
            support * (1 + boost * truth),
        )

    offsets = mean(
        F.smooth_l1_loss(torch.tanh(raw[:, 4]), dy, reduction="none")
        + F.smooth_l1_loss(torch.tanh(raw[:, 5]), dx, reduction="none"),
        mask * iv * weight,
    )
    return (
        instance_loss(raw[:, :3], target[:, :5])
        + 1.0 * binary(3, center, iv * weight, 12.0)
        + 3.0 * offsets
        + 0.5 * binary(6, hole, complete, 8.0)
        + 0.3 * binary(7, corner, complete * weight, 6.0)
        + 0.5 * (binary(8, ar, vr) + binary(9, ad, vd))
    )


def decode_native(
    raw,
    valid,
    *,
    offset_scale,
    threshold=0.5,
    center_threshold=0.35,
    min_pixels=4,
    max_centers=4096,
):
    """Direct center-offset instance assignment, not semantic connected domains.

    Affinity and corner logits are supervised auxiliary evidence; this initial
    decoder uses center votes and hole evidence. Connected fallback is explicit. Output is
    a nonoverlapping integer instance grid on the original support.
    """
    raw = np.asarray(raw, np.float32)
    valid = np.asarray(valid)
    if (
        raw.shape != (len(HEADS), *valid.shape)
        or valid.dtype != np.bool_
        or valid.ndim != 2
        or not np.isfinite(raw[:, valid]).all()
        or not np.isfinite(offset_scale)
        or offset_scale <= 0
        or not 0 < threshold < 1
        or not 0 < center_threshold < 1
        or min_pixels < 1
        or max_centers < 1
    ):
        raise ValueError("Invalid native prediction contract")
    p = expit(raw)
    fg = valid & (p[0] >= threshold) & ~((p[6] > 0.7) & (p[0] < 0.8))
    heat = p[3]
    peak = (
        fg
        & (heat >= center_threshold)
        & (heat == ndi.maximum_filter(heat, size=3))
    )
    plateaus, _ = ndi.label(peak)
    seeds = []
    for i, box in enumerate(ndi.find_objects(plateaus), 1):
        y, x = np.nonzero(plateaus[box] == i)
        j = np.argmax(heat[box][y, x])
        seeds.append((int(y[j] + box[0].start), int(x[j] + box[1].start)))
    if len(seeds) > max_centers:
        raise ValueError("Native center budget exceeded")
    labels, _ = ndi.label(fg)
    out = np.zeros(valid.shape, np.int32)
    count = fallback = 0
    by_component = {}
    for y, x in seeds:
        by_component.setdefault(int(labels[y, x]), []).append((y, x))
    for i, box in enumerate(ndi.find_objects(labels), 1):
        y, x = np.nonzero(labels[box] == i)
        y, x = y + box[0].start, x + box[1].start
        if len(y) < min_pixels:
            continue
        s = by_component.get(i)
        if not s:
            fallback += 1
            s = [(int(y[np.argmax(heat[y, x])]), int(x[np.argmax(heat[y, x])]))]
        votes = np.column_stack(
            (
                y + np.tanh(raw[4, y, x]) * offset_scale,
                x + np.tanh(raw[5, y, x]) * offset_scale,
            )
        )
        nearest = cKDTree(s).query(votes)[1]
        # Keep each voted identity spatially connected. Never merge disconnected
        # fragments solely because they voted for the same center.
        local = np.zeros(labels[box].shape, np.int32)
        local[y - box[0].start, x - box[1].start] = nearest + 1
        # Connected components never fill background.
        for j in range(1, len(s) + 1):
            parts, _ = ndi.label(local == j)
            for k, sub in enumerate(ndi.find_objects(parts), 1):
                m = parts[sub] == k
                if m.sum() >= min_pixels:
                    count += 1
                    out[box][sub][m] = count
    return out, {
        "instances": count,
        "learned_centers": len(seeds),
        "fallback_components": fallback,
        "qualified": False,
    }


def native_candidates(
    raw, valid, *, offset_scale, threshold=0.5, center_threshold=0.35
):
    """Bridge to the existing independently attributed candidate/oracle machinery."""
    from .building_candidate_pool import from_ids
    # Same DINO family as the existing LoRA model: not independent corroboration.
    ids, trace = decode_native(
        raw,
        valid,
        offset_scale=offset_scale,
        threshold=threshold,
        center_threshold=center_threshold,
    )
    return from_ids(ids, "lora", "native-center-offset"), trace
