"""Native-instance development experiment with independent full-chip scoring."""

from collections import defaultdict
import json

import numpy as np
import rasterio
from scipy import ndimage as ndi

from imagery.store import file_sha256
from .building_dataset import load_dataset, canonical_sha
from .building_complete_metrics import object_score


def read_row(row):
    with (
        rasterio.open(row["paths"]["image"]) as src,
        rasterio.open(row["paths"]["instances"]) as inst,
    ):
        rgb = src.read([1, 2, 3], masked=True)
        ids = inst.read(1, masked=True)
        if (
            np.ma.getmaskarray(rgb).any()
            or np.ma.getmaskarray(ids).any()
            or not np.isfinite(rgb.data).all()
            or np.any((rgb.data < 0) | (rgb.data > 255))
        ):
            raise ValueError(
                "Incomplete or invalid native observations: " + row["id"]
            )
        if (src.shape, src.crs, src.transform) != (
            inst.shape,
            inst.crs,
            inst.transform,
        ):
            raise ValueError("Native georeferencing mismatch")
        return np.asarray(rgb.data, np.float32), np.asarray(ids.data, np.int64)


def audit(dataset):
    """Report data support without claiming roof/footprint agreement."""
    rows = []
    for row in dataset["samples"]:
        if row["split"] == "test":
            continue
        if "instances" not in row["paths"]:
            raise ValueError("Independent instance labels required")
        rgb, ids = read_row(row)
        labels, counts = np.unique(ids[ids > 0], return_counts=True)
        border = np.unique(np.r_[ids[0], ids[-1], ids[:, 0], ids[:, -1]])
        complete = ~np.isin(labels, border)
        holes = disconnected = 0
        unique, inv = np.unique(ids, return_inverse=True)
        compact = inv.reshape(ids.shape) + (0 if unique[0] == 0 else 1)
        boxes = ndi.find_objects(compact)
        for ident in labels[complete]:
            j = int(np.searchsorted(unique, ident)) + (
                0 if unique[0] == 0 else 1
            )
            m = compact[boxes[j - 1]] == j
            holes += int((ndi.binary_fill_holes(m) & ~m).any())
            disconnected += int(ndi.label(m)[1] > 1)
        rows.append(
            {
                "id": row["id"],
                "split": row["split"],
                "region": row["region"],
                "group": row["group"],
                "shape": list(ids.shape),
                "instances": int(len(labels)),
                "complete": int(complete.sum()),
                "complete_under_64_pixels": int(
                    (complete & (counts < 64)).sum()
                ),
                "courtyard_instances": holes,
                "disconnected_complete": disconnected,
            }
        )
    return {
        "schema": "native-instance-audit-1",
        "dataset": dataset["fingerprint"],
        "rows": rows,
        "human_reference_review": False,
        "qualified": False,
    }


def normalize(rgb):
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
    return (rgb.astype(np.float32) / 255 - mean) / std


def full_fields(model, rgb, size, halo, device):
    """Native-grid overlapping inference; each output pixel has one core owner."""
    import torch

    h, w = rgb.shape[-2:]
    step = size - 2 * halo
    source = normalize(rgb)
    padded = np.pad(
        source, ((0, 0), (halo, halo + size), (halo, halo + size)), mode="edge"
    )
    output = np.zeros((10, h, w), np.float32)
    model.eval()
    with torch.no_grad():
        for y in range(0, h, step):
            for x in range(0, w, step):
                tile = np.ascontiguousarray(
                    padded[:, y : y + size, x : x + size]
                )
                pred = (
                    model(torch.from_numpy(tile[None]).to(device))[0]
                    .float()
                    .cpu()
                    .numpy()
                )
                hh, ww = min(step, h - y), min(step, w - x)
                output[:, y : y + hh, x : x + ww] = pred[
                    :, halo : halo + hh, halo : halo + ww
                ]
    return output


def evaluate(model, rows, a, device):
    from .building_native_instance import decode_native
    from .building_native_graph import affinity_decode

    total = {str(t): dict(tp=0, fp=0, fn=0) for t in (0.5, 0.75, 0.9)}
    graph_total = {str(t): dict(tp=0, fp=0, fn=0) for t in (0.5, 0.75, 0.9)}
    per_scene = []
    for row in rows:
        rgb, ids = read_row(row)
        raw = full_fields(model, rgb, a.tile_size, a.halo, device)
        valid = np.ones(ids.shape, bool)
        pred, trace = decode_native(raw, valid, offset_scale=a.tile_size)
        scores = {}
        graph_scores = {}
        if a.action == "validate":
            graph_ids, graph_trace = affinity_decode(
                raw, valid, offset_scale=a.tile_size
            )
        for t in (0.5, 0.75, 0.9):
            m = object_score(
                pred,
                ids,
                valid,
                threshold=t,
                complete_only=True,
                minimum_pixels=4,
            )
            scores[str(t)] = m
            for key in ("tp", "fp", "fn"):
                total[str(t)][key] += m[key]
            if a.action == "validate":
                gm = object_score(
                    graph_ids,
                    ids,
                    valid,
                    threshold=t,
                    complete_only=True,
                    minimum_pixels=4,
                )
                graph_scores[str(t)] = gm
                for key in ("tp", "fp", "fn"):
                    graph_total[str(t)][key] += gm[key]
        # Physical area is not invented for pixel-only benchmark data.
        per_scene.append(
            {
                "id": row["id"],
                "scores": scores,
                "decoder": trace,
                **(
                    {
                        "affinity_scores": graph_scores,
                        "affinity_decoder": graph_trace,
                    }
                    if a.action == "validate"
                    else {}
                ),
            }
        )
    for m in total.values():
        denominator = 2 * m["tp"] + m["fp"] + m["fn"]
        m["f1"] = 2 * m["tp"] / denominator if denominator else None
    result = {"aggregate": total, "scenes": per_scene, "qualified": False}
    if a.action == "validate":
        for m in graph_total.values():
            denom = 2 * m["tp"] + m["fp"] + m["fn"]
            m["f1"] = 2 * m["tp"] / denom if denom else None
        result["affinity_aggregate"] = graph_total
    return result


def run(a):
    if a.output.exists():
        raise ValueError("Choose a fresh immutable output directory")
    if not (
        64 <= a.tile_size <= 512
        and a.tile_size % 32 == 0
        and 0 <= a.halo < a.tile_size // 2
        and 1 <= a.epochs <= 100
        and 1 <= a.crops_per_chip <= 16
        and 1 <= a.rank <= 32
    ):
        raise ValueError("Invalid experiment budget")
    ds = load_dataset(a.dataset)
    receipt = audit(ds)
    if a.action == "audit":
        a.output.mkdir(parents=True)
        (a.output / "audit.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf-8"
        )
        return receipt
    if not a.authorized or a.backbone is None:
        raise ValueError(
            "Training and validation require an explicit authorization and local backbone"
        )
    import torch
    from safetensors.torch import save_file, load_file
    from .building_dino import load_backbone, inject_lora, merge_lora
    from .building_native_instance import NativeDino, native_targets, native_loss, HEADS
    from .building_learning import group_balanced_order

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(a.device)
    encoder, identity = load_backbone(a.backbone)
    encoder.requires_grad_(False)
    model = NativeDino(encoder)
    train = [r for r in ds["samples"] if r["split"] == "train"]
    val = [r for r in ds["samples"] if r["split"] == "validation"]
    if not train or not val:
        raise ValueError("Independent training and validation regions required")
    history = []
    metadata = {
        "schema": "native-instance-experiment-1",
        "dataset": ds["fingerprint"],
        "backbone": identity,
        "heads": list(HEADS),
        "tile_size": a.tile_size,
        "halo": a.halo,
        "seed": a.seed,
        "rank": a.rank,
        "epochs": a.epochs,
        "crops_per_chip": a.crops_per_chip,
        "device": a.device,
        "test_evaluated": False,
        "train_regions": sorted({r["region"] for r in train}),
        "train_groups": sorted({r["group"] for r in train}),
        "train_image_sha256": sorted({r["image_sha256"] for r in train}),
        "qualified": False,
        "model_promoted": False,
    }
    if a.action == "validate":
        if a.checkpoint is None:
            raise ValueError(
                "Validation requires a trained experiment directory"
            )
        manifest = json.loads(
            (a.checkpoint / "report.json").read_text(encoding="utf-8")
        )
        weights = a.checkpoint / "model.safetensors"
        for key in (
            "schema",
            "dataset",
            "backbone",
            "heads",
            "tile_size",
            "halo",
        ):
            if manifest.get(key) != metadata[key]:
                raise ValueError("Checkpoint contract mismatch: " + key)
        if file_sha256(weights) != manifest.get("checkpoint_sha256"):
            raise ValueError("Checkpoint digest mismatch")
        model.load_state_dict(load_file(str(weights)), strict=True)
        model.to(device)
        metadata["validation"] = evaluate(model, val, a, device)
    else:
        support = defaultdict(set)
        for r in train:
            support[r["region"]].add(r["group"])
        if (
            len(train) < 100
            or len(support) < 2
            or any(len(g) < 12 for g in support.values())
        ):
            raise ValueError("Insufficient independent training chips/groups")
        if any(min(r["shape"]) < a.tile_size for r in receipt["rows"]):
            raise ValueError("Tile size exceeds native chip")
        inject_lora(encoder, a.rank)
        model.to(device)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=3e-4,
            weight_decay=1e-4,
        )
        hardness = [
            1.0
            + next(
                x["complete_under_64_pixels"]
                for x in receipt["rows"]
                if x["id"] == r["id"]
            )
            for r in train
        ]
        best_score, best = -1.0, None
        for epoch in range(a.epochs):
            model.train()
            model.encoder.eval()
            losses = []
            order = group_balanced_order(
                [r["group"] for r in train],
                hardness,
                rng,
                len(train) * a.crops_per_chip,
            )
            for index in order:
                rgb, ids = read_row(train[index])
                h, w = ids.shape
                s = a.tile_size
                origins = [
                    (
                        int(rng.integers(0, h - s + 1)),
                        int(rng.integers(0, w - s + 1)),
                    )
                    for _ in range(3)
                ]
                # Favor independent small and densely adjacent objects without
                # resampling imagery. Half of draws remain unbiased.
                y, x = (
                    max(
                        origins,
                        key=lambda o: len(
                            np.unique(ids[o[0] : o[0] + s, o[1] : o[1] + s])
                        ),
                    )
                    if rng.random() < 0.5
                    else origins[0]
                )
                turns = int(rng.integers(0, 4))
                image = np.ascontiguousarray(
                    np.rot90(rgb[:, y : y + s, x : x + s], turns, axes=(-2, -1))
                )
                truth = np.ascontiguousarray(
                    np.rot90(ids[y : y + s, x : x + s], turns)
                )
                inp = torch.from_numpy(normalize(image)[None]).to(device)
                target = torch.from_numpy(native_targets(truth)[None]).to(
                    device
                )
                optimizer.zero_grad(set_to_none=True)
                loss = native_loss(model(inp), target)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite native objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            validation = evaluate(model, val, a, device)
            score = validation["aggregate"]["0.75"]["f1"]
            if score is None:
                raise ValueError("Validation lacks scorable complete instances")
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": float(np.mean(losses)),
                    "validation": validation["aggregate"],
                }
            )
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            if score > best_score:
                best_score = score
                best = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
        model.load_state_dict(best, strict=True)
        merge_lora(model)
        metadata["validation"] = evaluate(model, val, a, device)
        metadata["history"] = history
    # Never replace a deployed model. Write into a new experiment directory.
    a.output.mkdir(parents=True)
    if a.action == "train":
        weights = a.output / "model.safetensors"
        save_file(
            {
                k: v.detach().cpu().contiguous()
                for k, v in model.state_dict().items()
            },
            str(weights),
        )
        metadata["checkpoint_sha256"] = file_sha256(weights)
    metadata["audit_sha256"] = canonical_sha(receipt)
    (a.output / "report.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    return metadata
