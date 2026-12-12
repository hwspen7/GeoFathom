"""Optional differentiable topology supervision for existing DINO dense heads."""

import torch
import torch.nn.functional as F


def local_euler(p):
    """Expected 4-connected foreground Euler characteristic on 2x2 cells.

    Pad exterior with zeros; anchor horizontal/vertical edges and faces at
    their upper-left vertex. The binary sum is exact for the 4-connected
    foreground / 8-connected background convention.
    """
    a = F.pad(p, (0, 1, 0, 1))
    x = a[..., :-1, :-1]
    right = a[..., :-1, 1:]
    down = a[..., 1:, :-1]
    diagonal = a[..., 1:, 1:]
    return x - x * right - x * down + x * right * down * diagonal


def topology_loss(raw, target):
    """Local topology plus explicit enclosed-background supervision.

    Compute enclosed holes from reference targets only during training.
    No additional learned inference head or evaluation-label adjustment.
    """
    import numpy as np
    from scipy import ndimage as ndi

    p = torch.sigmoid(raw[:, 0].float())
    t = target[:, 0].float()
    a = local_euler(p)
    b = local_euler(t)
    # Pool independent neighborhoods rather than allow whole-image cancellation.
    k = min(16, a.shape[-2], a.shape[-1])
    av = F.avg_pool2d(a[:, None], k, stride=k, ceil_mode=True)
    bv = F.avg_pool2d(b[:, None], k, stride=k, ceil_mode=True)
    e = F.smooth_l1_loss(av, bv)
    binary = t.detach().cpu().numpy() > 0.5
    holes = np.stack(
        [
            ndi.binary_fill_holes(m, structure=np.ones((3, 3), bool)) & ~m
            for m in binary
        ]
    )
    h = torch.from_numpy(holes).to(device=p.device, dtype=p.dtype)
    hole = F.binary_cross_entropy_with_logits(
        raw[:, 0].float(), torch.zeros_like(p), reduction="none"
    )
    penalty = (hole * h).sum() / h.sum().clamp_min(1)
    return 0.25 * e + 0.75 * penalty
