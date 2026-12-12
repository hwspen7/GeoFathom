"""Unverified-label development training, with immutable source labels.

Heuristic triage is a reliability prior, not a determination of correctness.
Validation is deliberately unchanged; no test data or inferred shifts enter
the objective. The strict reviewed-training path is a separate contract.
"""

import numpy as np
from scipy import ndimage as ndi
from .building_dataset import canonical_sha
from .building_urban_fusion import hole_mask

FLAGS = {
    "edge_shift_sensitivity",
    "sparse_edge_evidence",
    "visual_followup",
    "weak_edge_support",
}


def triage_policy(dataset, audit, triage):
    if (
        triage.get("schema") != "building-reference-triage-1"
        or triage.get("dataset") != dataset["fingerprint"]
        or triage.get("source_audit_sha256") != audit["sha256"]
        or audit.get("dataset") != dataset["fingerprint"]
        or audit.get("schema") != "adaptation-data-audit-1"
        or triage.get("audit_hash_verified") is not True
    ):
        raise ValueError("Triage/audit/dataset identities differ.")
    rows = {
        r["id"]: r
        for r in dataset["samples"]
        if r["split"] in ("train", "validation")
    }
    a = {r["id"]: r for r in audit["rows"]}
    t = {r["id"]: r for r in triage["rows"]}
    if (
        set(a) != set(rows)
        or set(t) != set(rows)
        or len(a) != len(audit["rows"])
        or len(t) != len(triage["rows"])
        or triage.get("image_hashes_verified") != len(rows)
    ):
        raise ValueError("Incomplete or duplicate triage cohort.")
    result = {}
    for key, row in rows.items():
        entry = t[key]
        flags = entry["flags"]
        if (
            entry["region"] != row["region"]
            or entry["split"] != row["split"]
            or entry["image"] != a[key]["review_image"]
            or not isinstance(flags, list)
            or not set(flags) <= FLAGS
            or entry.get("overlay_unexpected_pixels") != 0
        ):
            raise ValueError("Triage row differs: " + key)
        if row["split"] != "train":
            continue
        # U is not an approved A. Flags indicate uncertainty, not proven noise.
        if "visual_followup" in flags:
            weight, radius = 0.35, 3
        elif "edge_shift_sensitivity" in flags:
            weight, radius = 0.65, 2
        elif flags:
            weight, radius = 0.75, 1
        else:
            weight, radius = 0.85, 0
        result[key] = {
            "weight": weight,
            "ignore_boundary_px": radius,
            "topology": not flags,
            "flags": sorted(flags),
            "reviewed": False,
        }
    return {
        "schema": "building-robust-policy-1",
        "dataset": dataset["fingerprint"],
        "audit_sha256": audit["sha256"],
        "triage_identity": canonical_sha(triage),
        "rows": result,
        "human_review_complete": False,
        "qualified": False,
        "validation_weighted": False,
        "test_used": False,
    }


def reliability_maps(target, ids, policy):
    """Generate training-only masks on the original grid; never alter target."""
    weight = float(policy["weight"])
    radius = int(policy["ignore_boundary_px"])
    if (
        not 0 < weight <= 1
        or not 0 <= radius <= 4
        or target.shape[0] != 5
        or ids.shape != target.shape[1:]
    ):
        raise ValueError("Invalid reliability inputs.")
    band = (
        ndi.binary_dilation(target[1] > 0.5, iterations=radius)
        if radius
        else np.zeros(ids.shape, bool)
    )
    known = ~band
    # All dense heads exclude the uncertain band. Topology disabled on flagged
    # chips, since uncertain roof identity can invalidate an entire hole.
    from .building_identity_metrics import compact

    ids = compact(ids)
    holes = np.zeros(ids.shape, bool)
    complete_holes = np.zeros(ids.shape, bool)
    for j, w in enumerate(ndi.find_objects(ids.astype(np.int32)), 1):
        if w is None:
            continue
        if any(z.start == 0 or z.stop == n for z, n in zip(w, ids.shape)):
            continue
        obj = ids[w] == j
        h = hole_mask(obj) & (ids[w] == 0)
        holes[w] |= h
        if policy["topology"]:
            complete_holes[w] |= h
    topo = known & bool(policy["topology"])
    return np.stack(
        [
            known.astype(np.float32) * weight,
            topo.astype(np.float32) * weight,
            complete_holes.astype(np.float32),
            holes.astype(np.float32),
        ]
    )


def robust_loss(
    raw,
    target,
    reliability,
    *,
    topology_weight=0.1,
    teacher=None,
    ema_weight=0.0,
):
    import torch
    import torch.nn.functional as F
    from .building_topology_loss import local_euler

    raw = raw.float()
    target = target.float()
    reliability = reliability.float()
    mask, boundary, distance, weight, shared = target.unbind(1)
    known, topo, hole, _ = reliability.unbind(1)
    m, b, d = raw.unbind(1)
    p, q, signed = torch.sigmoid(m), torch.sigmoid(b), torch.tanh(d)

    def mean(value, w, normal):
        return (
            (value * w).flatten(1).sum(1)
            / normal.flatten(1).sum(1).clamp_min(1)
        ).mean()

    def dice(pred, truth, w):
        # Reliability outside the denominator retains actual sample weighting.
        observed = (w > 0).float()
        err = 1 - (2 * (pred * truth * observed).flatten(1).sum(1) + 1) / (
            ((pred + truth) * observed).flatten(1).sum(1) + 1
        )
        return (err * w.flatten(1).amax(1)).mean()

    pos = (
        ((1 - mask) * (known > 0)).sum()
        / (mask * (known > 0)).sum().clamp_min(1)
    ).clamp(1, 6)
    ce = F.binary_cross_entropy_with_logits(
        m, mask, pos_weight=pos, reduction="none"
    )
    pt = p * mask + (1 - p) * (1 - mask)
    # Generalized CE has bounded influence on grossly contradictory labels.
    gce = (1 - pt.clamp_min(1e-6).pow(0.7)) / 0.7
    semantic = mean(0.65 * ce + 0.35 * gce, known * weight, weight) + dice(
        p, mask, known
    )
    bw = (1 + 3 * shared + 2 * boundary) * weight
    exact = mean(
        F.binary_cross_entropy_with_logits(b, boundary, reduction="none"),
        known * bw,
        bw,
    )
    # Tolerant auxiliary boundary matching: target and prediction within one
    # pixel. Strict BCE remains, so broad boundary bands are not rewarded.
    pool = lambda z: F.max_pool2d(z[:, None], 3, stride=1, padding=1)[:, 0]
    # Exclude any neighborhood touching ignored pixels (no hidden gradients).
    safe = known * (1 - pool((known <= 0).float()))
    tolerant = mean(
        q * (1 - pool(boundary)) + boundary * (1 - pool(q)), safe * bw, bw
    )
    dl = mean(
        F.smooth_l1_loss(signed, distance, reduction="none"),
        known * weight * (1 + mask),
        weight * (1 + mask),
    )
    consistency = mean(
        F.binary_cross_entropy_with_logits(4 * signed, mask, reduction="none"),
        known * (1 + mask),
        1 + mask,
    )
    loss = (
        semantic
        + 0.50 * exact
        + 0.15 * tolerant
        + 0.25 * dice(q, boundary, known)
        + 0.4 * dl
        + 0.10 * consistency
    )
    if topology_weight:
        # All four participating pixels must be reliable; do not differentiate
        # through unknown neighbors or across artificially cropped holes.
        eligible = topo * (1 - pool((topo <= 0).float()))
        e = mean(
            F.smooth_l1_loss(
                local_euler(p), local_euler(mask), reduction="none"
            ),
            eligible,
            torch.ones_like(eligible),
        )
        # Recompute enclosed background on the cropped target to exclude holes
        # cut by augmentation/cropping, using the cached full-instance map.
        crop_holes = np.stack(
            [hole_mask(a) for a in (mask.detach().cpu().numpy() > 0.5)]
        )
        h = hole * torch.as_tensor(crop_holes, device=p.device, dtype=p.dtype)
        hp = mean(
            F.binary_cross_entropy_with_logits(
                m, torch.zeros_like(m), reduction="none"
            ),
            h * eligible,
            h,
        )
        loss = loss + topology_weight * (0.25 * e + 0.75 * hp)
    if teacher is not None and ema_weight:
        soft = torch.sigmoid(teacher[:, 0].float()).detach()
        gate = (
            known
            * (2 * (soft - 0.5).abs() >= 0.8)
            * ((soft >= 0.5) == (mask >= 0.5))
        )
        loss = loss + ema_weight * mean(
            (p - soft).square(), gate, torch.ones_like(gate)
        )
    return loss


def update_ema(teacher, student, decay):
    import torch

    if not 0 <= decay < 1:
        raise ValueError("Invalid EMA decay.")
    with torch.no_grad():
        for t, s in zip(teacher.parameters(), student.parameters()):
            if s.requires_grad:
                t.lerp_(s.detach(), 1 - decay)
        for t, s in zip(teacher.buffers(), student.buffers()):
            t.copy_(s)


def choose_robust_origin(target, reliability, size, rng):
    """Mix uniform crops with bounded shared-wall/small/courtyard mining."""
    h, w = target.shape[-2:]
    if min(h, w) < size:
        raise ValueError("Crop exceeds source.")
    options = [
        (int(rng.integers(h - size + 1)), int(rng.integers(w - size + 1)))
        for _ in range(8)
    ]
    if rng.random() < 0.45:
        return options[0]
    yy, xx = np.where(reliability[2] > 0.5)
    if len(yy) and rng.random() < 0.6:
        i = int(rng.integers(len(yy)))
        options.append(
            (
                int(np.clip(yy[i] - size // 2, 0, h - size)),
                int(np.clip(xx[i] - size // 2, 0, w - size)),
            )
        )

    def score(o):
        y, x = o
        w = (slice(y, y + size), slice(x, x + size))
        t = target[:, w[0], w[1]]
        r = reliability[:, w[0], w[1]]
        return float(
            (
                r[0] * (t[4] * 3 + (t[3] > 1.5) * t[0] + r[2] * 6 + t[1] * 0.3)
            ).mean()
        )

    return max(options, key=score)
