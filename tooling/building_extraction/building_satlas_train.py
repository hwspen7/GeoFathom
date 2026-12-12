"""Train a local Satlas Aerial building head on frozen semantic labels."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import rasterio
from imagery.store import file_sha256
from geospatial_vision.building_dataset import load_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--backbone", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    if not a.authorized or a.output.exists() or not 1 <= a.epochs <= 100:
        raise ValueError(
            "Explicit authorization, fresh output and bounded epochs required"
        )
    import torch
    from torch.nn import functional as F
    from safetensors.torch import save_file
    from geospatial_vision.building_satlas import create_model

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    ds = load_dataset(a.dataset)
    train = [r for r in ds["samples"] if r["split"] == "train"]
    val = [r for r in ds["samples"] if r["split"] == "validation"]
    if len(train) < 100 or len({r["region"] for r in train}) < 2:
        raise ValueError("Require 100 training chips and two regions")
    torch.manual_seed(731)
    rng = np.random.default_rng(731)
    backbone_hash = file_sha256(a.backbone)
    model = create_model(a.backbone).to(a.device)
    opt = torch.optim.AdamW(model.head.parameters(), lr=2e-4)

    def chips(row, training):
        with (
            rasterio.open(row["paths"]["image"]) as src,
            rasterio.open(row["paths"]["labels"]) as lab,
        ):
            image = src.read()
            mask = lab.read(1)
            valid = (src.read_masks() > 0).all(0) & (lab.read_masks(1) > 0)
        h, w = mask.shape
        for y in range(0, h, 512):
            for x in range(0, w, 512):
                v = valid[y : y + 512, x : x + 512]
                if not v.any():
                    continue
                hh, ww = v.shape
                rgb = np.zeros((3, 512, 512), np.float32)
                t = np.zeros((512, 512), np.float32)
                support = np.zeros((512, 512), bool)
                rgb[:, :hh, :ww] = image[:, y : y + hh, x : x + ww] / 255.0
                t[:hh, :ww] = mask[y : y + hh, x : x + ww] == 1
                support[:hh, :ww] = v
                rgb[:, ~support] = 0
                yield (
                    torch.from_numpy(rgb[None]).to(a.device),
                    torch.from_numpy(t[None, None]).to(a.device),
                    torch.from_numpy(support[None, None]).to(a.device),
                )

    a.output.mkdir(parents=True)
    history = []
    best = -1.0
    for epoch in range(a.epochs):
        model.train()
        losses = []
        for index in rng.permutation(len(train)):
            for x, y, v in chips(train[index], True):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x)[v], y[v])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))
        model.eval()
        tp = fp = fn = 0
        with torch.inference_mode():
            for row in val:
                for x, y, v in chips(row, False):
                    pred = model(x) > 0
                    ref = y > 0.5
                    tp += int((pred & ref & v).sum())
                    fp += int((pred & ~ref & v).sum())
                    fn += int((~pred & ref & v).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        history.append(
            {"epoch": epoch + 1, "loss": float(np.mean(losses)), "pixel_f1": f1}
        )
        if f1 > best:
            best = f1
            save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in model.head.state_dict().items()
                },
                str(a.output / "head.safetensors"),
            )
    if file_sha256(a.backbone) != backbone_hash:
        raise ValueError("Backbone bytes changed")
    report = {
        "schema": "satlas-building-head",
        "dataset": ds["fingerprint"],
        "backbone_sha256": backbone_hash,
        "checkpoint_sha256": file_sha256(a.output / "head.safetensors"),
        "history": history,
        "best_pixel_f1": best,
        "train_regions": ds["regions"]["train"],
        "train_groups": sorted({r["group"] for r in train}),
        "train_image_sha256": sorted({r["image_sha256"] for r in train}),
        "test_evaluated": False,
        "qualified": False,
    }
    (a.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
