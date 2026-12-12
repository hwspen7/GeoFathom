"""Aerial Satlas backbone with an independently trained building head.

The upstream foundation weights are not a building checkpoint. This model
requires local licensed aerial weights and supervised training of its head.
"""

import torch
from torch import nn
from torch.nn import functional as F


class SatlasBuilding(nn.Module):

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.head = nn.Sequential(
            nn.Conv2d(128 + 256 + 512 + 1024, 128, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            maps = self.encoder(x)
        if len(maps) != 4 or [m.shape[1] for m in maps] != [
            128,
            256,
            512,
            1024,
        ]:
            raise ValueError("Satlas Aerial SwinB feature pyramid differs")
        size = maps[0].shape[-2:]
        y = self.head(
            torch.cat(
                [
                    F.interpolate(
                        m, size=size, mode="bilinear", align_corners=False
                    )
                    for m in maps
                ],
                dim=1,
            )
        )
        return F.interpolate(
            y, size=x.shape[-2:], mode="bilinear", align_corners=False
        )


def create_model(backbone):
    from satlaspretrain_models import Model, Backbone

    weights = torch.load(str(backbone), map_location="cpu", weights_only=True)
    return SatlasBuilding(
        Model(
            num_channels=3,
            multi_image=False,
            backbone=Backbone.SWINB,
            fpn=False,
            weights=weights,
        )
    )
