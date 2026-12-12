"""Operator-local DINOv3 building adaptation; separate from legacy managed jobs."""

import json
import os
from pathlib import Path
import time
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import rasterio

from imagery.raster import RasterError
from imagery.store import file_sha256
from .building_dataset import load_dataset, canonical_sha
from .building_training import augment_training_pair, export_model
from .building_study import _identity


class DinoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["decoder", "lora"] = "decoder"
    rank: int = Field(default=8, ge=1, le=32)
    epochs: int = Field(default=20, ge=1, le=100)
    tile_size: int = Field(default=256, ge=64, le=512, multiple_of=32)
    batch_size: int = Field(default=2, ge=1, le=8)
    accumulation: int = Field(default=4, ge=1, le=32)
    crops_per_chip: int = Field(default=2, ge=1, le=8)
    learning_rate: float = Field(
        default=0.0003, gt=0, le=0.01, allow_inf_nan=False
    )
    seed: int = Field(default=731, ge=0, le=2147483647)
    device: Literal["cpu", "cuda"] = "cpu"
    precision: Literal["fp32", "bf16"] = "fp32"
    gpu_memory_mib: int = Field(default=12000, ge=1024, le=98304)
    cache_mb: int = Field(default=8192, ge=128, le=32768)
    patience: int = Field(default=5, ge=1, le=30)
    min_train_groups_per_region: int = Field(default=12, ge=1, le=36)
    min_train_chips: int = Field(default=100, ge=2, le=1000)
    distillation_weight: float = Field(
        default=0.2, ge=0, le=0.5, allow_inf_nan=False
    )
    teacher_device: Literal["cpu", "cuda"] = "cpu"
    topology_weight: float = Field(default=0.0, ge=0, le=1, allow_inf_nan=False)
    ema_decay: float = Field(default=0.995, ge=0, lt=1, allow_inf_nan=False)
    ema_weight: float = Field(default=0.05, ge=0, le=0.2, allow_inf_nan=False)


def normalization():
    return {
        "bands": [1, 2, 3],
        "input_scale": 255.0,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }


def audit_training_support(dataset, options):
    rows = [r for r in dataset["samples"] if r["split"] == "train"]
    groups = {}
    for row in rows:
        groups.setdefault(row["region"], set()).add(row["group"])
    if (
        len(rows) < options.min_train_chips
        or len(groups) < 2
        or any(
            len(g) < options.min_train_groups_per_region
            for g in groups.values()
        )
    ):
        raise RasterError(
            "Insufficient training support: expand chips and independent source groups in at least two training regions."
        )
    if any(
        "instances" not in r["paths"]
        for r in dataset["samples"]
        if r["split"] in ("train", "validation")
    ):
        raise RasterError(
            "DINO adaptation requires independently supplied train and validation instance labels."
        )
    return {region: len(g) for region, g in sorted(groups.items())}


def check_warm_start(directory, backbone, dataset_fingerprint, tile_size):
    files = [
        directory / name
        for name in (
            "model.json",
            "model.onnx",
            "model.safetensors",
            "training.json",
        )
    ]
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise RasterError(
            "Warm start requires a complete local DINO training artifact."
        )
    manifest = json.loads(files[0].read_text(encoding="utf-8"))
    training = json.loads(files[3].read_text(encoding="utf-8"))
    identity = {p.name: file_sha256(p) for p in files}
    if (
        manifest.get("backbone_architecture") != "dinov3_vits16_pyramid"
        or manifest.get("training", {}).get("backbone") != backbone
        or manifest.get("training", {}).get("dataset_fingerprint")
        != dataset_fingerprint
        or manifest.get("tile_size") != tile_size
        or manifest.get("weights_sha256") != identity["model.onnx"]
        or manifest.get("checkpoint_sha256") != identity["model.safetensors"]
        or training.get("model_sha256") != identity["model.onnx"]
        or training.get("checkpoint_sha256") != identity["model.safetensors"]
        or not training.get("onnx_parity", {}).get("passed")
        or training.get("test_used_for_training") is not False
    ):
        raise RasterError("Warm-start provenance or model bytes do not match.")
    return identity


def crop_origins(shape, size):
    if min(shape) < size:
        raise RasterError(
            "Training tile exceeds the native chip; select a smaller tile."
        )

    def starts(n):
        return sorted(set([*range(0, n - size + 1, size), n - size]))

    return [(y, x) for y in starts(shape[0]) for x in starts(shape[1])]


def augment_crop(x, y, t, rng, config):
    # One paired spatial operation for RGB, supervision and teacher fields.
    joined = np.concatenate([y, t]) if t is not None else y
    x, joined = augment_training_pair(x, joined, rng, rgb_config=config)
    turns = int(rng.integers(0, 4))
    x = np.ascontiguousarray(np.rot90(x, turns, axes=(-2, -1)))
    joined = np.ascontiguousarray(np.rot90(joined, turns, axes=(-2, -1)))
    return x, joined[:5], joined[5:] if t is not None else None


def read_cached_crop(path, origin, size):
    """Copy only the requested crop, releasing the file mapping before return."""
    y, x = origin
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        return np.array(
            mapped[:, y : y + size, x : x + size], copy=True, order="C"
        )
    finally:
        # On Windows an open mapping prevents TemporaryDirectory cleanup.
        mapped._mmap.close()


def choose_training_origin(path, size, rng):
    """Score crop candidates while the cache is mapped; never retain a view."""
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        candidates = [
            (
                int(rng.integers(0, mapped.shape[1] - size + 1)),
                int(rng.integers(0, mapped.shape[2] - size + 1)),
            )
            for _ in range(3)
        ]

        def difficulty(origin):
            y, x = origin
            return float(
                mapped[4, y : y + size, x : x + size].mean()
                + 0.2 * mapped[1, y : y + size, x : x + size].mean()
            )

        return (
            max(candidates, key=difficulty)
            if rng.random() < 0.5
            else candidates[0]
        )
    finally:
        mapped._mmap.close()


def train_dino(
    dataset_path,
    backbone,
    destination,
    options,
    *,
    teachers=(),
    warm_start=None,
    progress=None,
    reference_review=None,
    robust_policy=None,
    resume_dir=None,
    resume_identity=None,
):
    import torch
    from safetensors.torch import save_file, load_file
    from .building_dino import (
        DinoBuilding,
        load_backbone,
        backbone_identity,
        inject_lora,
        merge_lora,
    )
    from .building_learning import instance_targets, instance_loss, teacher_targets, group_balanced_order
    from .building_prediction import predict_image

    options = (
        DinoOptions.model_validate(options)
        if isinstance(options, dict)
        else options
    )
    teachers = tuple(teachers)
    if teachers and (len(teachers) != 2 or len(set(teachers)) != 2):
        raise RasterError(
            "Distillation requires two distinct installed teachers."
        )
    if options.precision == "bf16" and options.device != "cuda":
        raise RasterError("BF16 training is supported only with CUDA.")
    if options.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RasterError(
                "CUDA training requires a CUDA-enabled PyTorch installation."
            )
        if options.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RasterError("The selected GPU does not support BF16.")
        total = torch.cuda.get_device_properties(0).total_memory
        if options.gpu_memory_mib * 1024**2 > total:
            raise RasterError(
                "Requested training allocator limit exceeds GPU capacity."
            )
        torch.cuda.set_per_process_memory_fraction(
            options.gpu_memory_mib * 1024**2 / total, 0
        )
        torch.cuda.reset_peak_memory_stats(0)
    destination = Path(destination)
    if destination.exists():
        raise RasterError(
            "Training outputs already exist; choose a new directory."
        )
    dataset = load_dataset(dataset_path)
    groups = audit_training_support(dataset, options)
    review_receipt = None
    robust = robust_policy is not None
    if robust:
        if reference_review is not None or teachers:
            raise RasterError(
                "Experimental robust training is separate from certified review and external distillation."
            )
        if (
            robust_policy.get("schema") != "building-robust-policy-1"
            or robust_policy.get("dataset") != dataset["fingerprint"]
            or set(robust_policy["rows"])
            != {r["id"] for r in dataset["samples"] if r["split"] == "train"}
            or robust_policy.get("human_review_complete") is not False
        ):
            raise RasterError("Invalid robust policy identity.")
        from .building_robust_learning import reliability_maps, robust_loss, update_ema, choose_robust_origin
    elif options.topology_weight > 0 or reference_review is not None:
        if reference_review is None:
            raise RasterError(
                "Topology adaptation requires operator-reviewed train/validation references."
            )
        from .building_reference_review import verify_review

        review_receipt = verify_review(
            dataset,
            json.loads(Path(reference_review).read_text(encoding="utf-8")),
        )
    if resume_dir is not None and (
        not isinstance(resume_identity, str) or len(resume_identity) != 64
    ):
        raise RasterError("Resumption requires a frozen plan identity.")
    source_id = backbone_identity(backbone)
    teacher_ids = [_identity(m) for m in teachers]
    warm_identity = None
    if warm_start is not None:
        warm_start = Path(warm_start).resolve()
        warm_identity = check_warm_start(
            warm_start, source_id, dataset["fingerprint"], options.tile_size
        )
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(options.seed)
    rng = np.random.default_rng(options.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(options.device)
    if options.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    config = normalization()
    resume_key = canonical_sha(
        {
            "plan": resume_identity,
            "dataset": dataset["fingerprint"],
            "backbone": source_id,
            "options": options.model_dump(),
            "warm": warm_identity,
            "teachers": teacher_ids,
            "review": review_receipt["sha256"] if review_receipt else None,
            "policy": robust_policy,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(0)
            if options.device == "cuda"
            else "cpu",
        }
    )
    from .building_epoch_checkpoint import save_epoch, load_epoch

    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def tick(message):
        if progress:
            progress(message)

    with TemporaryDirectory(
        prefix=".dino-training-", dir=destination.parent
    ) as temp:
        stage = Path(temp)
        cache = []
        bytes_cached = 0
        foreground = 0
        background = 0
        # Dataset integrity reads all source hashes; no test row is loaded for
        # augmentation, teacher predictions, optimizer or checkpoint selection.
        rows = [
            r
            for r in dataset["samples"]
            if r["split"] in ("train", "validation")
        ]
        for index, row in enumerate(rows):
            tick(f"cache {index+1}/{len(rows)} {row['split']} {row['id']}")
            with (
                rasterio.open(row["paths"]["image"]) as src,
                rasterio.open(row["paths"]["labels"]) as lab,
                rasterio.open(row["paths"]["instances"]) as inst,
            ):
                rgb = src.read([1, 2, 3], masked=True)
                y = lab.read(1, masked=True)
                ids = inst.read(1)
                if np.ma.getmaskarray(rgb).any() or np.ma.getmaskarray(y).any():
                    raise RasterError(
                        "Training chips must be fully observed and labeled."
                    )
                rgb = np.asarray(rgb.data, np.float32)
                if not np.isfinite(rgb).all() or np.any(
                    (rgb < 0) | (rgb > 255)
                ):
                    raise RasterError(
                        "DINO training expects RGB samples encoded in [0,255]."
                    )
                rgb = (
                    rgb / 255
                    - np.asarray(config["mean"], np.float32)[:, None, None]
                ) / np.asarray(config["std"], np.float32)[:, None, None]
                target = instance_targets(y.data, ids)
                reliability = (
                    reliability_maps(
                        target, ids, robust_policy["rows"][row["id"]]
                    )
                    if robust and row["split"] == "train"
                    else None
                )
            origins = crop_origins(target.shape[-2:], options.tile_size)
            teach = None
            if row["split"] == "train":
                foreground += int(target[0].sum())
                background += target[0].size - int(target[0].sum())
                if teachers:
                    a, b = [
                        predict_image(
                            row["paths"]["image"],
                            m,
                            device=options.teacher_device,
                            augmentation="flips",
                        )
                        for m in teachers
                    ]
                    teach = teacher_targets(a, b)
            arrays = [rgb, target] + (
                [reliability]
                if reliability is not None
                else ([teach] if teach is not None else [])
            )
            bytes_cached += sum(a.nbytes for a in arrays)
            if bytes_cached > options.cache_mb * 1024**2:
                raise RasterError(
                    "DINO training cache exceeds the explicit disk allowance."
                )
            paths = []
            for j, array in enumerate(arrays):
                path = stage / f"sample-{index}-{j}.npy"
                np.save(path, array)
                paths.append(path)
            cache.append(
                {
                    "row": row,
                    "paths": paths,
                    "origins": origins,
                    "difficulty": float(
                        1
                        + target[4].mean() * 8
                        + (target[3] > 1.5).mean() * 4
                        + (
                            min(1.0, reliability[2].mean() * 100)
                            if reliability is not None
                            else 0.0
                        )
                    ),
                }
            )
        if not foreground or not background:
            raise RasterError(
                "Training requires both foreground and background."
            )
        encoder, loaded_id = load_backbone(backbone)
        if loaded_id != source_id:
            raise RasterError("Backbone changed before training.")
        encoder.requires_grad_(False)
        network = DinoBuilding(encoder)
        if warm_start is not None:
            network.load_state_dict(
                load_file(str(warm_start / "model.safetensors")), strict=True
            )
            if (
                check_warm_start(
                    warm_start,
                    source_id,
                    dataset["fingerprint"],
                    options.tile_size,
                )
                != warm_identity
            ):
                raise RasterError("Warm-start artifact changed while loading.")
        adapters = (
            inject_lora(encoder, options.rank) if options.mode == "lora" else []
        )
        network.to(device)
        network.encoder.eval()
        ema = None
        if robust and options.ema_weight > 0:
            from copy import deepcopy

            ema = deepcopy(network).eval().requires_grad_(False)
        trainable = [p for p in network.parameters() if p.requires_grad]
        parameter_count = sum(p.numel() for p in trainable)
        backbone_config = encoder.config.to_dict()
        optimizer = torch.optim.AdamW(
            trainable, lr=options.learning_rate, weight_decay=0.0001
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=options.epochs,
            eta_min=options.learning_rate * 0.05,
        )
        train = [r for r in cache if r["row"]["split"] == "train"]
        validation = [r for r in cache if r["row"]["split"] == "validation"]
        hardness = np.array([r["difficulty"] for r in train], np.float64)
        rarity = np.array([r["difficulty"] for r in train], np.float64)
        if robust:
            rarity = np.clip(rarity, 0.5, 3.0) * np.array(
                [robust_policy["rows"][r["row"]["id"]]["weight"] for r in train]
            )
        size = options.tile_size

        def read(entry, origin, training):
            arrays = [read_cached_crop(p, origin, size) for p in entry["paths"]]
            a, b = arrays[:2]
            t = arrays[2] if len(arrays) > 2 else None
            return (
                augment_crop(a, b, t, rng, config) if training else (a, b, None)
            )

        def batch(items, training):
            values = [read(e, o, training) for e, o in items]
            x = torch.from_numpy(np.stack([v[0] for v in values])).to(device)
            y = torch.from_numpy(np.stack([v[1] for v in values])).to(device)
            t = (
                torch.from_numpy(np.stack([v[2] for v in values])).to(device)
                if training and (teachers or robust)
                else None
            )
            with torch.autocast(
                device_type=options.device,
                dtype=torch.bfloat16,
                enabled=options.precision == "bf16",
            ):
                raw = network(x)
            if robust and training:
                teacher_raw = None
                if ema is not None:
                    with (
                        torch.no_grad(),
                        torch.autocast(
                            device_type=options.device,
                            dtype=torch.bfloat16,
                            enabled=options.precision == "bf16",
                        ),
                    ):
                        teacher_raw = ema(x)
                loss = robust_loss(
                    raw,
                    y,
                    t,
                    topology_weight=options.topology_weight,
                    teacher=teacher_raw,
                    ema_weight=options.ema_weight,
                )
            else:
                # Fixed original full-reference objective for validation across all variants.
                loss = instance_loss(raw, y, t, options.distillation_weight)
                if options.topology_weight > 0:
                    from .building_topology_loss import topology_loss

                    loss = loss + options.topology_weight * topology_loss(
                        raw, y
                    )
            if not torch.isfinite(loss):
                raise RasterError("Nonfinite DINO training objective.")
            return loss

        def validate():
            network.eval()
            total = 0.0
            count = 0
            entries = [(e, o) for e in validation for o in e["origins"]]
            with torch.no_grad():
                for i in range(0, len(entries), options.batch_size):
                    block = entries[i : i + options.batch_size]
                    total += float(batch(block, False)) * len(block)
                    count += len(block)
            if not count:
                raise RasterError("Validation has no complete crops.")
            return total / count

        best = stage / "best.safetensors"

        def save_best():
            save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in network.state_dict().items()
                },
                str(best),
            )

        def cpu_state(module):
            return {
                k: v.detach().cpu().clone()
                for k, v in module.state_dict().items()
            }

        def persist(epoch):
            if resume_dir is not None:
                state = {
                    "epoch": epoch,
                    "network": cpu_state(network),
                    "ema": cpu_state(ema) if ema is not None else None,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best": load_file(str(best)),
                    "best_loss": best_loss,
                    "best_epoch": best_epoch,
                    "history": history,
                    "hardness": hardness.tolist(),
                    "numpy_rng": json.dumps(rng.bit_generator.state),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(0)
                    if options.device == "cuda"
                    else None,
                }
                save_epoch(resume_dir, resume_key, state, epoch)

        restored = (
            load_epoch(resume_dir, resume_key)
            if resume_dir is not None
            else None
        )
        if restored is None:
            best_loss = validate()
            best_epoch = 0
            history = [
                {
                    "epoch": 0,
                    "validation_loss": best_loss,
                    "training_loss": None,
                }
            ]
            save_best()
            persist(0)
            start_epoch = 1
        else:
            network.load_state_dict(restored["network"], strict=True)
            if ema is not None:
                ema.load_state_dict(restored["ema"], strict=True)
            optimizer.load_state_dict(restored["optimizer"])
            scheduler.load_state_dict(restored["scheduler"])
            best_loss = restored["best_loss"]
            best_epoch = restored["best_epoch"]
            history = restored["history"]
            save_file(restored["best"], str(best))
            hardness = np.asarray(restored["hardness"], np.float64)
            rng.bit_generator.state = json.loads(restored["numpy_rng"])
            torch.set_rng_state(restored["torch_rng"])
            if options.device == "cuda":
                torch.cuda.set_rng_state(restored["cuda_rng"], 0)
            start_epoch = restored["epoch"] + 1
            tick(f"resumed after epoch {start_epoch-1}")
            if start_epoch - 1 - best_epoch >= options.patience:
                start_epoch = options.epochs + 1
        for epoch in range(start_epoch, options.epochs + 1):
            network.train()
            network.encoder.eval()
            # Persistent, bounded rarity prior; flagged examples must not dominate
            # merely because their noisy labels yield large loss.
            difficulty = (
                (0.6 * np.clip(hardness, 0.0, 5.0) + 0.4 * rarity)
                if robust
                else hardness
            )
            order = group_balanced_order(
                [e["row"]["group"] for e in train],
                difficulty,
                rng,
                len(train) * options.crops_per_chip,
            )
            entries = []
            for i in order:
                e = train[i]
                # Release the mapped cache before the training directory is cleaned up.
                if robust:
                    target_map = np.load(
                        e["paths"][1], mmap_mode="r", allow_pickle=False
                    )
                    reliability_map = np.load(
                        e["paths"][2], mmap_mode="r", allow_pickle=False
                    )
                    try:
                        origin = choose_robust_origin(
                            target_map, reliability_map, size, rng
                        )
                    finally:
                        target_map._mmap.close()
                        reliability_map._mmap.close()
                else:
                    origin = choose_training_origin(e["paths"][1], size, rng)
                entries.append((i, e, origin))
            epoch_loss = 0.0
            count = 0
            # Accumulate gradients normalized by actual crop count, including
            # the incomplete final accumulation group.
            span = options.batch_size * options.accumulation
            for offset in range(0, len(entries), span):
                window = entries[offset : offset + span]
                optimizer.zero_grad(set_to_none=True)
                for i in range(0, len(window), options.batch_size):
                    micro = window[i : i + options.batch_size]
                    loss = batch([(e, o) for _, e, o in micro], True)
                    (loss * len(micro) / len(window)).backward()
                    value = float(loss.detach())
                    epoch_loss += value * len(micro)
                    count += len(micro)
                    for idx, _, _ in micro:
                        hardness[idx] = 0.8 * hardness[idx] + 0.2 * value
                torch.nn.utils.clip_grad_norm_(
                    trainable, 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                if ema is not None:
                    update_ema(ema, network, options.ema_decay)
            value = validate()
            history.append(
                {
                    "epoch": epoch,
                    "training_loss": epoch_loss / count,
                    "validation_loss": value,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
            )
            tick(
                f"epoch {epoch}: train={epoch_loss/count:.6f} validation={value:.6f}"
            )
            if value < best_loss:
                best_loss, best_epoch = value, epoch
                save_best()
            scheduler.step()
            persist(epoch)
            if epoch - best_epoch >= options.patience:
                break
        network.load_state_dict(load_file(str(best)), strict=True)
        if ema is not None:
            del ema
        network.eval().float()
        # Measure the adapter merge before export; all exported weights are FP32.
        sample = torch.zeros((1, 3, size, size), device=device)
        with torch.no_grad():
            before = network(sample).float().cpu()
            merge_lora(network)
            after = network(sample).float().cpu()
        if (
            not torch.isfinite(before).all()
            or not torch.isfinite(after).all()
            or not torch.allclose(before, after, atol=2e-4, rtol=2e-4)
        ):
            raise RasterError("LoRA merge failed dense logit parity.")
        merge_error = float((before - after).abs().max())
        manifest = {
            **config,
            "task": "building_extraction",
            "classes": ["background", "building"],
            "tile_size": size,
            "halo": size // 8,
            "output_type": "binary_logits",
            "output_channels": 3,
            "output_channel": 0,
            "boundary_channel": 1,
            "distance_channel": 2,
            "max_batch": 1,
            "description": "Locally trained DINOv3 feature pyramid building candidate",
            "backbone_architecture": "dinov3_vits16_pyramid",
            "backbone_config": backbone_config,
            "training": {
                "dataset_fingerprint": dataset["fingerprint"],
                "backbone": source_id,
                "teachers": teacher_ids,
                "warm_start": warm_identity,
                "reference_review_sha256": review_receipt["sha256"]
                if review_receipt
                else None,
                "robust_policy_sha256": canonical_sha(robust_policy)
                if robust
                else None,
                "parameters": options.model_dump(),
                "best_epoch": best_epoch,
                "selection": "minimum supervised validation crop loss; no test fitting",
            },
        }
        output = stage / "output"
        parity = export_model(network, output, manifest)
        if (
            backbone_identity(backbone) != source_id
            or [_identity(m) for m in teachers] != teacher_ids
            or load_dataset(dataset_path, verify_pixels=False)["fingerprint"]
            != dataset["fingerprint"]
            or (
                warm_start is not None
                and check_warm_start(
                    warm_start,
                    source_id,
                    dataset["fingerprint"],
                    options.tile_size,
                )
                != warm_identity
            )
        ):
            raise RasterError("Training input identities changed.")
        report = {
            "dataset_fingerprint": dataset["fingerprint"],
            "counts": dataset["counts"],
            "train_groups": groups,
            "parameters": options.model_dump(),
            "backbone": source_id,
            "teachers": teacher_ids,
            "warm_start": warm_identity,
            "reference_review": review_receipt,
            "robust_policy_sha256": canonical_sha(robust_policy)
            if robust
            else None,
            "human_review_complete": review_receipt is not None,
            "resumed_from_epoch": restored["epoch"]
            if restored is not None
            else None,
            "checkpoint_identity": resume_key
            if resume_dir is not None
            else None,
            "history": history,
            "best_epoch": best_epoch,
            "initial_validation_loss": history[0]["validation_loss"],
            "selected_validation_loss": best_loss,
            "validation_improved": best_epoch > 0,
            "trainable_parameters": parameter_count,
            "lora_modules": adapters,
            "lora_merge_max_error": merge_error,
            "cache_bytes": bytes_cached,
            "test_used_for_training": False,
            "onnx_parity": parity,
            "model_sha256": file_sha256(output / "model.onnx"),
            "checkpoint_sha256": file_sha256(output / "model.safetensors"),
            "torch_version": str(torch.__version__),
            "seconds": round(time.monotonic() - started, 3),
            "peak_torch_allocated_mib": torch.cuda.max_memory_allocated(0)
            / 1024**2
            if options.device == "cuda"
            else None,
            "peak_torch_reserved_mib": torch.cuda.max_memory_reserved(0)
            / 1024**2
            if options.device == "cuda"
            else None,
            "qualification": "validation_loss_only",
            "note": "Actual mask and object metrics, CUDA inference qualification and independent holdout still required.",
        }
        (output / "training.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        output.replace(destination)
    return report
