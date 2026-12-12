"""Proposal-conditioned building correction and quality prediction.

Real expert masks supervise training on independent regions. RGB, proposal
and observed support are the only image inputs. No reference at inference.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.transform import resize
from .building_candidate_pool import candidate, mask, window, validate_pool, optimize_conflicts, pair_iou
from .building_urban_fusion import topology

SIZE = 96
SCHEMA = "building-proposal-correction"
FEATURES = ("red", "green", "blue", "proposal", "observed")


def crop(c, rgb, valid, size=SIZE):
    y, x, h, w = c["box"]
    # Square context preserves aspect ratio; small buildings get their own
    # high-detail crop rather than shrinking inside a scene-size input.
    side = max(24, int(np.ceil(max(h, w) * 1.6)))
    side = min(max(valid.shape), side)
    y0 = max(0, min(y - (side - h) // 2, valid.shape[0] - side))
    x0 = max(0, min(x - (side - w) // 2, valid.shape[1] - side))
    y1, x1 = min(y0 + side, valid.shape[0]), min(x0 + side, valid.shape[1])
    sl = np.s_[y0:y1, x0:x1]
    m = np.zeros(valid[sl].shape, bool)
    m[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = mask(c)
    v = valid[sl]
    if (m & ~v).any():
        raise ValueError("Proposal outside observed support")
    image = np.where(v[..., None], rgb[sl], 0).astype(np.float32) / 255.0
    im = resize(
        image, (size, size, 3), order=1, anti_aliasing=True, preserve_range=True
    )

    def binary(a):
        return resize(
            a.astype(np.uint8),
            (size, size),
            order=0,
            anti_aliasing=False,
            preserve_range=True,
        ).astype(np.float32)

    inp = np.concatenate(
        [im.transpose(2, 0, 1), binary(m)[None], binary(v)[None]], 0
    )
    return np.ascontiguousarray(inp, np.float32), sl, m, binary


def unique_pool(pool):
    """Keep one identical mask per family, prefer high score and non-edge."""
    best = {}
    for c in pool:
        key = (c["family"], tuple(c["box"]), tuple(c["runs"]))
        rank = (
            not c["metadata"].get("tile_edge", False),
            c["native_score"] if c["native_score"] is not None else 0.5,
        )
        if key not in best or rank > best[key][0]:
            best[key] = (rank, c)
    return [c for _, c in best.values()]


def supervised(pool, rgb, truth, valid, limit, rng):
    """Match real model proposals to complete individual references.

    Ignore truncated target objects rather than teach them as background.
    Explicitly retain localization mistakes and pure background negatives.
    """
    validate_pool(pool, valid.shape)
    pool = unique_pool(pool)
    values, counts = np.unique(truth[valid], return_counts=True)
    areas = dict(zip(values.tolist(), counts.tolist()))
    edge = valid & ~ndi.binary_erosion(valid)
    cut = set(np.unique(truth[edge])) - {0}
    bins = [[], [], [], []]
    for c in pool:
        m = mask(c)
        w = window(c)
        if m.sum() < 4 or (m & ~valid[w]).any() or (m & edge[w]).any():
            continue
        ids, n = np.unique(truth[w][m], return_counts=True)
        if any(j in cut for j in ids):
            continue
        matches = [
            (int(k) / (int(m.sum()) + areas[int(j)] - int(k)), int(j))
            for j, k in zip(ids, n)
            if j > 0
        ]
        q, j = max(matches, default=(0.0, 0))
        b = 0 if q < 0.25 else 1 if q < 0.5 else 2 if q < 0.75 else 3
        bins[b].append((c, q, j))
    selected = []
    # Round-robin strata and small-object priority; do not let duplicated
    # high-score predictions dominate training.
    for b in bins:
        rng.shuffle(b)
        b.sort(key=lambda z: mask(z[0]).sum() >= 128)
    while len(selected) < limit and any(bins):
        for b in bins:
            if b and len(selected) < limit:
                selected.append(b.pop(0))
    for c, q, j in selected:
        inp, sl, m, transform = crop(c, rgb, valid)
        target = (truth[sl] == j) & valid[sl] if j else np.zeros_like(m)
        # Refinement has a supervised target only if sufficiently localized
        # and the complete target fits this image crop.
        refine = bool(j and q >= 0.25 and target.sum() == areas[j])
        yield inp, transform(target), np.float32(q), np.float32(refine)


def build_model():
    import torch
    from torch import nn
    import torch.nn.functional as F

    def block(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1),
            nn.GroupNorm(8, b),
            nn.GELU(),
            nn.Conv2d(b, b, 3, padding=1),
            nn.GroupNorm(8, b),
            nn.GELU(),
        )

    class Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.a = block(5, 32)
            self.b = block(32, 64)
            self.c = block(64, 96)
            self.d = block(160, 64)
            self.e = block(96, 32)
            self.delta = nn.Conv2d(32, 1, 1)
            self.quality = nn.Sequential(
                nn.Linear(96 + 32 + 1, 64), nn.GELU(), nn.Linear(64, 5)
            )
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)

        def forward(self, x):
            a = self.a(x)
            b = self.b(F.avg_pool2d(a, 2))
            c = self.c(F.avg_pool2d(b, 2))
            d = self.d(
                torch.cat(
                    [
                        F.interpolate(
                            c,
                            size=b.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        b,
                    ],
                    1,
                )
            )
            e = self.e(
                torch.cat(
                    [
                        F.interpolate(
                            d,
                            size=a.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        a,
                    ],
                    1,
                )
            )
            proposal = x[:, 3:4]
            support = x[:, 4:5]
            raw = (proposal * 2 - 1) * 2 + self.delta(e)
            pooled = (e * proposal).sum((2, 3)) / proposal.sum(
                (2, 3)
            ).clamp_min(1)
            q = self.quality(
                torch.cat([c.mean((2, 3)), pooled, proposal.mean((2, 3))], 1)
            )
            return raw, q

    return Model()


def objective(raw, q, x, target, iou, refine):
    import torch
    import torch.nn.functional as F

    valid = x[:, 4:5]
    pred = raw.sigmoid() * valid
    inter = (pred * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (
        pred.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1
    )
    # Stronger boundary error signal, valid pixels only, per-instance balance.
    boundary = (
        F.max_pool2d(target, 3, 1, 1) - (-F.max_pool2d(-target, 3, 1, 1))
    ).clamp(0, 1)
    weights = valid * (1 + 3 * boundary + 2 * target)
    bce = (
        F.binary_cross_entropy_with_logits(raw, target, reduction="none")
        * weights
    ).sum((1, 2, 3)) / weights.sum((1, 2, 3)).clamp_min(1)
    shape = ((bce + dice) * refine).sum() / refine.sum().clamp_min(1)
    with torch.no_grad():
        binary = (raw > 0) & (valid > 0)
        t = target > 0
        corrected = (binary & t).sum((1, 2, 3)) / (binary | t).sum(
            (1, 2, 3)
        ).clamp_min(1)
        # Uncorrectable/background proposals do not provide reliable corrected IoU.
        corrected = torch.where(refine > 0, corrected, iou)
    obj = (iou >= 0.25).float()
    quality = (
        F.binary_cross_entropy_with_logits(q[:, 0], obj)
        + F.smooth_l1_loss(q[:, 1].sigmoid(), iou)
        + F.smooth_l1_loss(q[:, 2].sigmoid(), corrected)
    )
    # Direct supervision at the scientific admission threshold, not merely
    # the underlying detector's semantic confidence. Pairwise ranking teaches
    # quality ordering between genuinely better and worse proposals.
    high = F.binary_cross_entropy_with_logits(
        q[:, 3], (iou >= 0.75).float()
    ) + F.binary_cross_entropy_with_logits(q[:, 4], (corrected >= 0.75).float())
    diff = iou[:, None] - iou[None, :]
    rank = F.softplus(-(q[:, 1, None] - q[None, :, 1]))
    ranking = (rank * (diff > 0.15)).sum() / (diff > 0.15).sum().clamp_min(1)
    return shape + 2 * quality + high + 0.25 * ranking


def score_proposals(net, pool, rgb, valid, device, *, batch=16):
    """Learned ranking and bounded residual geometry; raw masks retained."""
    import torch

    if not 1 <= batch <= 64:
        raise ValueError("Invalid inference budget")
    validate_pool(pool, valid.shape)
    pool = unique_pool(pool)
    from .building_candidate_pool import MAX_CANDIDATES, MAX_MASK_PIXELS

    budget = MAX_MASK_PIXELS - sum(c["box"][2] * c["box"][3] for c in pool)
    proposals = []
    scores = []
    extra = []
    net.eval()
    with torch.inference_mode():
        for i in range(0, len(pool), batch):
            cs = pool[i : i + batch]
            records = [crop(c, rgb, valid) for c in cs]
            x = torch.from_numpy(np.stack([r[0] for r in records])).to(device)
            raw, q = net(x)
            q = q.sigmoid().cpu().numpy()
            raw = raw[:, 0].float().cpu().numpy()
            for c, (_, sl, m, _), r, p in zip(cs, records, raw, q):
                confidence = float(p[0] * (0.5 * p[1] + 0.5 * p[3]))
                proposals.append(c)
                scores.append(confidence)
                if (
                    p[0] < 0.5
                    or p[2] < p[1] - 0.03
                    or c["metadata"].get("tile_edge", False)
                ):
                    continue
                new = (
                    resize(
                        r,
                        m.shape,
                        order=1,
                        anti_aliasing=False,
                        preserve_range=True,
                    )
                    > 0
                ) & valid[sl]
                if new.sum() < 4 or topology(new)[0] != 1:
                    continue
                overlap = (new & m).sum() / max(1, (new | m).sum())
                if overlap < 0.30 or overlap >= 0.999:
                    continue
                if (new & ~ndi.binary_erosion(valid[sl])).any():
                    continue
                refined = candidate(
                    new,
                    offset=(sl[0].start, sl[1].start),
                    family=c["family"],
                    source=c["source"] + "@learned",
                    representation="derived_mask",
                    score=c["native_score"],
                    metadata={**c["metadata"], "learned_correction": True},
                )
                if refined is not None:
                    n = refined["box"][2] * refined["box"][3]
                    if len(pool) + len(extra) < MAX_CANDIDATES and n <= budget:
                        proposals.append(refined)
                        scores.append(float(p[0] * (0.5 * p[2] + 0.5 * p[4])))
                        extra.append(refined)
                        budget -= n
    return proposals, np.asarray(scores), extra, len(pool)


def select_scored(proposals, scores, valid, threshold, *, allow_refined=True):
    if not 0 < threshold < 1 or len(proposals) != len(scores):
        raise ValueError("Invalid quality selection")
    validate_pool(proposals, valid.shape)
    # Whole-object assignment, exact geometry duplicate suppression across
    # families. No independent vote from the same mask or augmented view.
    best = {}
    for i, c in enumerate(proposals):
        m = mask(c)
        if (
            scores[i] < threshold
            or m.sum() < 4
            or ndi.label(m)[1] != 1
            or (m & ~valid[window(c)]).any()
            or (
                not allow_refined
                and c["metadata"].get("learned_correction", False)
            )
        ):
            continue
        key = (tuple(c["box"]), tuple(c["runs"]))
        if key not in best or scores[i] > scores[best[key]]:
            best[key] = i
    chosen, trace = optimize_conflicts(
        proposals, list(best.values()), np.array(scores)
    )
    out = np.zeros(valid.shape, np.int32)
    for i, j in enumerate(chosen, 1):
        c = proposals[j]
        out[window(c)][mask(c)] = i
    return out, {
        "selected": len(chosen),
        "threshold": threshold,
        "optimization": trace,
    }


def infer(net, pool, rgb, valid, device, *, threshold=0.55, batch=16):
    proposals, scores, extra, n = score_proposals(
        net, pool, rgb, valid, device, batch=batch
    )
    ids, trace = select_scored(proposals, scores, valid, threshold)
    return ids, extra, {**trace, "original": n, "refined": len(extra)}


def load_reviewed(directory, identities, rows, device):
    from pathlib import Path
    from imagery.store import file_sha256
    from .building_study_cache import read_sealed
    from safetensors.torch import load_file
    import torch

    path = Path(directory)
    r = read_sealed(path / "report.json")
    if (
        r["schema"] != SCHEMA
        or r["size"] != SIZE
        or r["features"] != list(FEATURES)
        or r["test_evaluated"] is not False
        or r["checkpoint_sha256"] != file_sha256(path / "model.safetensors")
        or r["learner_sha256"] != file_sha256(Path(__file__))
    ):
        raise ValueError("Proposal learner checkpoint contract differs")
    seen = set(r["train_regions"]) | set(r["validation_regions"])
    if any(
        x["region"] in seen
        or x["group"] in r["seen_groups"]
        or x["image_sha256"] in r["seen_images"]
        for x in rows
    ):
        raise ValueError(
            "Proposal learner overlaps training or model-selection geography"
        )
    keys = (
        "checkpoint_sha256",
        "upstream_revision",
        "implementation",
        "auxiliary",
        "scales",
        "tile_size",
        "stride",
    )
    admitted = set()
    for tr in r["captures"]:
        name = tr["model"]
        if name not in identities:
            continue
        if any(tr.get(k) != identities[name].get(k) for k in keys):
            raise ValueError(
                "Proposal model capture differs from training: " + name
            )
        admitted.add(name)
    if not admitted:
        raise ValueError(
            "No evaluated expert has a matching trained proposal head"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    net = build_model()
    net.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return net.to(device).eval(), r, admitted
