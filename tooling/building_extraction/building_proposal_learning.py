"""Capture real expert proposals on disjoint training chips, then learn quality and residual shape."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from imagery.store import file_sha256
from geospatial_vision.building_dataset import load_dataset
from geospatial_vision.building_native_experiment import read_row
from geospatial_vision.building_study_cache import sealed, read_sealed, open_workspace
from geospatial_vision.building_experts import EXPERTS, layout, tile_rgb, place, scaled_candidates, deduplicate
from geospatial_vision.building_candidate_pool import validate_pool
from geospatial_vision.building_proposal_correction import SCHEMA, SIZE, FEATURES, supervised, build_model, objective, score_proposals, select_scored
from tooling.building_urban_upgrade import atomic_json, hashes
from tooling.building_expert_study import identity


def rows(ds):
    return [r for r in ds["samples"] if r["split"] in ("train", "validation")]


def capture(a, ds):
    import torch
    from geospatial_vision.building_expert_adapters import load

    spec = EXPERTS[a.model]
    if spec["mode"] != "direct" or a.model in ("roipoly", "satlas-building"):
        raise ValueError("Capture requires a standalone direct expert")
    if a.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Real CUDA required")
    a.auxiliary = {
        k: Path(v).resolve() for k, v in (x.split("=", 1) for x in a.auxiliary)
    }
    size = a.tile_size if a.tile_size is not None else spec["tile"]
    stride = a.stride if a.stride is not None else spec["stride"]
    if not 64 <= size <= 1024 or not 0 < stride <= size:
        raise ValueError("Invalid training detail grid")
    ident = identity(
        a, {"sha256": ds["fingerprint"], "tile_size": size, "stride": stride}
    )
    ident.update(
        scales=a.scales,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        capture_code=hashes(
            (
                "tooling/building_extraction/building_proposal_learning.py",
                "geospatial_vision/models/building_experts.py",
            )
        ),
    )
    root, digest = open_workspace(
        a.output,
        {"schema": "proposal-training-capture", "identity": ident},
        True,
    )
    root = root.resolve()
    pending = []
    for i, r in enumerate(rows(ds)):
        path = root / ("%06d.json" % i)
        if path.exists():
            rec = read_sealed(path)
            if (
                rec["workspace"] != digest
                or rec["id"] != r["id"]
                or rec["image"] != r["image_sha256"]
            ):
                raise ValueError("Training proposal receipt differs")
        else:
            pending.append((i, r, path))
    if pending:
        predict = load(a.model, a.upstream, a.checkpoint, a.device, a.auxiliary)
        for i, r, path in pending:
            # Do not read reference labels in the capture stage.
            import rasterio

            with rasterio.open(r["paths"]["image"]) as src:
                rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                valid = (src.read_masks([1, 2, 3]) > 0).all(0)
            if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 255)):
                raise ValueError("Invalid native RGB")
            rgb = rgb.astype(np.uint8)
            pool = []
            for tile in layout(valid.shape, size, stride):
                patch = tile_rgb(rgb, valid, tile, size)
                candidates = (
                    predict(patch)
                    if a.scales == [1.0]
                    else scaled_candidates(predict, patch, a.model, a.scales)
                )
                pool.extend(place(candidates, tile, valid, a.model))
            pool = deduplicate(pool, valid.shape)
            atomic_json(
                path,
                sealed(
                    {
                        "workspace": digest,
                        "id": r["id"],
                        "image": r["image_sha256"],
                        "candidates": pool,
                    }
                ),
            )
            print(
                json.dumps(
                    {
                        "model": a.model,
                        "sample": i + 1,
                        "total": len(rows(ds)),
                        "candidates": len(pool),
                    }
                ),
                flush=True,
            )
    if file_sha256(a.checkpoint) != ident["checkpoint_sha256"] or any(
        file_sha256(p) != ident["auxiliary"][k] for k, p in a.auxiliary.items()
    ):
        raise ValueError("Weights changed during capture")
    atomic_json(
        root / "completed.json",
        sealed(
            {
                "workspace": digest,
                "samples": len(rows(ds)),
                "identity": ident,
                "qualified": False,
            }
        ),
    )


def train(a, ds):
    import torch
    from safetensors.torch import save_file
    from geospatial_vision.building_complete_metrics import object_score

    if a.output.exists():
        raise ValueError("Fresh training output required")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    captures = []
    for p in a.captures:
        m = read_sealed(p / "identity.json")
        c = read_sealed(p / "completed.json")
        if (
            c["workspace"] != m["sha256"]
            or c["identity"] != m["identity"]
            or c["samples"] != len(rows(ds))
            or c["identity"]["input"] != ds["fingerprint"]
        ):
            raise ValueError("Training cache scope differs")
        captures.append((p, m["sha256"], m["identity"]))
    if not captures or len({x[2]["model"] for x in captures}) != len(captures):
        raise ValueError("Require unique complete model captures")
    allrows = rows(ds)
    train_ids = [i for i, r in enumerate(allrows) if r["split"] == "train"]
    val_ids = [i for i, r in enumerate(allrows) if r["split"] == "validation"]
    if (
        len(train_ids) < 100
        or len({allrows[i]["region"] for i in train_ids}) < 2
        or not val_ids
    ):
        raise ValueError("Independent training support required")
    torch.manual_seed(731)
    rng = np.random.default_rng(731)
    net = build_model().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)

    def load(i):
        r = allrows[i]
        rgb, truth = read_row(r)
        rgb = np.moveaxis(rgb, 0, -1).astype(np.uint8)
        pool = []
        for p, d, ident in captures:
            rec = read_sealed(p / ("%06d.json" % i))
            if (
                rec["workspace"] != d
                or rec["id"] != r["id"]
                or rec["image"] != r["image_sha256"]
            ):
                raise ValueError("Proposal training receipt differs")
            if any(c["family"] != ident["model"] for c in rec["candidates"]):
                raise ValueError("Proposal source differs")
            pool.extend(rec["candidates"])
        validate_pool(pool, truth.shape)
        return rgb, truth, np.ones(truth.shape, bool), pool

    a.output.mkdir(parents=True)
    history = []
    best = -1.0
    best_threshold = None
    thresholds = (0.25, 0.35, 0.45, 0.55, 0.65)
    for epoch in range(a.epochs):
        net.train()
        losses = []
        samples = 0
        for i in rng.permutation(train_ids):
            rgb, truth, valid, pool = load(i)
            examples = list(
                supervised(pool, rgb, truth, valid, a.per_chip, rng)
            )
            for j in range(0, len(examples), a.batch):
                x, y, q, r = (
                    torch.from_numpy(np.stack(items)).to(a.device)
                    for items in zip(*examples[j : j + a.batch])
                )
                opt.zero_grad(set_to_none=True)
                raw, quality = net(x)
                loss = objective(raw, quality, x, y[:, None], q, r)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite proposal objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                losses.append(float(loss.detach().cpu()))
                samples += len(x)
        if samples < 200:
            raise ValueError("Too few real proposal examples")
        metrics = {
            str(t): {k: 0 for k in ("tp", "fp", "fn")} for t in thresholds
        }
        # Validation only, not the Massachusetts evaluation or held-out test.
        for i in val_ids:
            rgb, truth, valid, pool = load(i)
            proposals, scores, _, _ = score_proposals(
                net, pool, rgb, valid, a.device, batch=a.batch
            )
            for t in thresholds:
                pred, _ = select_scored(proposals, scores, valid, t)
                m = object_score(
                    pred,
                    truth,
                    valid,
                    threshold=0.75,
                    complete_only=True,
                    minimum_pixels=4,
                )
                for k in metrics[str(t)]:
                    metrics[str(t)][k] += m[k]
        for v in metrics.values():
            v["f1"] = 2 * v["tp"] / max(1, 2 * v["tp"] + v["fp"] + v["fn"])
        threshold = max(thresholds, key=lambda t: metrics[str(t)]["f1"])
        score = metrics[str(threshold)]["f1"]
        event = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "examples": samples,
            "threshold": threshold,
            "validation": metrics,
        }
        history.append(event)
        print(json.dumps(event), flush=True)
        if score > best:
            best = score
            best_threshold = threshold
            save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in net.state_dict().items()
                },
                str(a.output / "model.safetensors"),
            )
    report = sealed(
        {
            "schema": SCHEMA,
            "features": list(FEATURES),
            "size": SIZE,
            "dataset": ds["fingerprint"],
            "captures": [x[2] for x in captures],
            "capture_receipts": [x[1] for x in captures],
            "train_regions": ds["regions"]["train"],
            "validation_regions": ds["regions"]["validation"],
            "seen_groups": sorted({r["group"] for r in allrows}),
            "seen_images": sorted({r["image_sha256"] for r in allrows}),
            "checkpoint_sha256": file_sha256(a.output / "model.safetensors"),
            "threshold": best_threshold,
            "learner_sha256": file_sha256(
                ROOT
                / "geospatial_vision/reconstruction/building_proposal_correction.py"
            ),
            "best_validation_f1_75": best,
            "history": history,
            "test_evaluated": False,
            "qualified": False,
        }
    )
    atomic_json(a.output / "report.json", report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capture", "train"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=tuple(EXPERTS))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--upstream-revision")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--auxiliary", nargs="*", default=[])
    p.add_argument("--tile-size", type=int)
    p.add_argument("--stride", type=int)
    p.add_argument(
        "--scales",
        type=float,
        nargs="+",
        choices=(0.5, 1.0, 2.0),
        default=[1.0],
    )
    p.add_argument("--captures", type=Path, nargs="+")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--per-chip", type=int, default=48)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    if (
        not a.authorized
        or not 1 <= a.epochs <= 100
        or not 8 <= a.per_chip <= 128
        or not 1 <= a.batch <= 64
    ):
        p.error("Authorization and bounded training configuration required")
    for k in ("dataset", "output", "upstream", "checkpoint"):
        if getattr(a, k) is not None:
            setattr(a, k, getattr(a, k).resolve())
    if a.action == "capture":
        if not all(
            (
                a.model,
                a.upstream,
                a.checkpoint,
                a.checkpoint_sha256,
                a.upstream_revision,
            )
        ):
            p.error(
                "Explicit model, upstream, revision and reviewed checkpoint required"
            )
        if len(set(a.scales)) != len(a.scales):
            p.error("Duplicate scales")
        if (
            a.tile_size is not None or a.stride is not None
        ) and a.model != "sam3":
            p.error("Custom detail grid requires SAM3")
    elif not a.captures:
        p.error("Provide complete real expert capture directories")
    if a.captures:
        a.captures = [x.resolve() for x in a.captures]
    ds = load_dataset(a.dataset)
    {"capture": capture, "train": train}[a.action](a, ds)


if __name__ == "__main__":
    main()
