"""Run a pinned external building model on validation-only RGB chips.

Use each upstream project's own dependency environment. No server endpoint,
implicit checkpoint download, unsafe pickle fallback or label input.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
import os
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geospatial_vision.building_dataset import load_dataset, canonical_sha
from geospatial_vision.building_external import (
    upstream_identity,
    source_rgb,
    windows,
    coco_polygons,
    write_prediction,
)
from imagery.store import file_sha256


def safe_load(torch):
    original = torch.load

    def load(*args, **kwargs):
        kwargs["weights_only"] = True
        return original(*args, **kwargs)

    torch.load = load
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"


def unibuild_model(checkpoint, device):
    import torch
    from models.segmentation_model import SegmentationModel

    model = SegmentationModel(
        {
            "backbone": {
                "name": "dinov3",
                "variant": "base",
                "pretrained": None,
            },
            "decoder": {"name": "hlrdpt"},
        },
        nclass=2,
    )
    from geospatial_vision.building_unibuild_checkpoint import load_unibuild_state

    model.load_state_dict(load_unibuild_state(checkpoint), strict=True)
    return model.to(device).float().eval()


def unibuild_loader(checkpoint, device):
    import torch

    model = unibuild_model(checkpoint, device)

    def predict(rgb):
        size = 512
        weight = np.maximum(
            np.outer(np.hanning(size), np.hanning(size)), 1e-6
        ).astype(np.float32)
        total = np.zeros(rgb.shape[:2], np.float32)
        support = np.zeros_like(total)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[
            None, :, None, None
        ]
        std = torch.tensor([0.229, 0.224, 0.225], device=device)[
            None, :, None, None
        ]
        with torch.inference_mode():
            for y, x, h, w in windows(rgb.shape[:2], size, 384):
                patch = np.zeros((size, size, 3), np.uint8)
                patch[:h, :w] = rgb[y : y + h, x : x + w]
                tensor = (
                    torch.from_numpy(patch.transpose(2, 0, 1).copy())[None]
                    .to(device)
                    .float()
                    / 255.0
                )
                out = model((tensor - mean) / std)
                logits = out["logits"] if isinstance(out, dict) else out
                if logits.shape[-2:] != (size, size):
                    logits = torch.nn.functional.interpolate(
                        logits,
                        size=(size, size),
                        mode="bilinear",
                        align_corners=False,
                    )
                if logits.shape[1] != 2:
                    raise ValueError("Unexpected UniBuild head layout.")
                p = (
                    torch.softmax(logits.float(), dim=1)[0, 1, :h, :w]
                    .cpu()
                    .numpy()
                )
                if not np.isfinite(p).all():
                    raise ValueError("Nonfinite UniBuild prediction.")
                total[y : y + h, x : x + w] += p * weight[:h, :w]
                support[y : y + h, x : x + w] += weight[:h, :w]
        if np.any(support <= 0):
            raise ValueError("Incomplete UniBuild coverage.")
        return total / support

    return predict


def pix2poly_loader(checkpoint, device, variant="inria", encoder_cache=False):
    import torch
    from config import CFG
    from tokenizer import Tokenizer
    from models.model import Encoder, Decoder, EncoderDecoder
    from utils import test_generate, postprocess, permutations_to_polygons

    CFG.DEVICE = torch.device(device)
    from geospatial_vision.building_pix2poly import configure_variant, cached_encoder
    from contextlib import nullcontext

    configure_variant(CFG, variant)
    tokenizer = Tokenizer(
        num_classes=1,
        num_bins=CFG.NUM_BINS,
        width=CFG.INPUT_WIDTH,
        height=CFG.INPUT_HEIGHT,
        max_len=CFG.MAX_LEN,
    )
    CFG.PAD_IDX = tokenizer.PAD_code
    encoder = Encoder(model_name=CFG.MODEL_NAME, pretrained=False, out_dim=256)
    decoder = Decoder(
        cfg=CFG,
        vocab_size=tokenizer.vocab_size,
        encoder_len=CFG.NUM_PATCHES,
        dim=256,
        num_heads=8,
        num_layers=6,
    )
    model = (
        EncoderDecoder(cfg=CFG, encoder=encoder, decoder=decoder)
        .to(device)
        .eval()
    )
    data = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(data["state_dict"], strict=True)

    def predict(rgb):
        from shapely.geometry import Polygon

        size = 224
        tiles = windows(rgb.shape[:2], size, 168)
        # Assign each polygon to the tile whose center is nearest its centroid.
        # Retain boundary truncation as a diagnostic limitation, not an oracle.
        centers = np.asarray([(y + h / 2, x + w / 2) for y, x, h, w in tiles])
        result = []
        with torch.inference_mode():
            for index, (y, x, h, w) in enumerate(tiles):
                patch = np.zeros((size, size, 3), np.uint8)
                patch[:h, :w] = rgb[y : y + h, x : x + w]
                tensor = (
                    torch.from_numpy(patch.transpose(2, 0, 1).copy())[None]
                    .to(device)
                    .float()
                    / 255.0
                )
                with (
                    cached_encoder(model, tensor)
                    if encoder_cache
                    else nullcontext()
                ):
                    pred, conf, perm = test_generate(
                        model,
                        tensor,
                        tokenizer,
                        max_len=CFG.generation_steps,
                        top_k=0,
                        top_p=1,
                    )
                coords, _ = postprocess(pred, conf, tokenizer)
                coord = (
                    torch.as_tensor(coords[0], dtype=torch.float32)
                    if coords[0] is not None
                    else torch.empty((0, 2))
                )
                if len(coord) > CFG.N_VERTICES:
                    raise ValueError(
                        "Pix2Poly exceeded the configured vertex capacity."
                    )
                graph = torch.cat(
                    [
                        coord,
                        torch.full(
                            (CFG.N_VERTICES - len(coord), 2), float(CFG.PAD_IDX)
                        ),
                    ]
                ).to(perm.device)
                for poly in permutations_to_polygons(
                    perm, [graph], out="torch"
                )[0]:
                    poly = poly.detach().cpu().numpy()
                    poly = poly[poly[:, 0] != CFG.PAD_IDX]
                    if len(poly) < 3:
                        continue
                    ring = poly[:, ::-1].astype(np.float64) + [x, y]
                    geom = Polygon(ring)
                    if not geom.is_valid or geom.is_empty or geom.area <= 0:
                        # Keep invalid predictions in the candidate diagnostics.
                        result.append(
                            {"rings": [ring.ravel().tolist()], "score": 1.0}
                        )
                        continue
                    point = np.array([geom.centroid.y, geom.centroid.x])
                    if int(np.argmin(((centers - point) ** 2).sum(1))) == index:
                        result.append(
                            {"rings": [ring.ravel().tolist()], "score": 1.0}
                        )
        return result

    return predict


def sam_single_device_config(cfg):
    """Bound official prediction to one GPU, one image, no spawned workers."""
    loader = cfg.datamodule_cfg["predict_loader"]
    loader.update(
        batch_size=1, num_workers=0, persistent_workers=False, pin_memory=False
    )
    cfg.trainer_cfg.update(
        devices=[0],
        strategy="auto",
        accelerator="gpu",
        use_distributed_sampler=False,
        benchmark=False,
    )
    cfg.model_cfg.panoptic_head.roi_head.multi_process = False
    # No training callbacks or checkpoint creation during prediction.
    cfg.trainer_cfg["callbacks"] = []
    cfg.trainer_cfg["enable_checkpointing"] = False
    return cfg


def sam_polygon_output_config(cfg):
    """Keep official polygon scoring; do not export the unused COCO mask file.

    The pinned upstream metric replaces every 'results' substring in its
    complete output path when writing masks, including parent directories.
    Polygon-only serialization avoids that bug without editing upstream code.
    The official update still computes scores from classification, masks and
    polygon/mask agreement before accumulating the polygon records.
    """
    evaluator = cfg.model_cfg.hyperparameters.evaluator["predict_evaluator"]
    if (
        evaluator.get("type") != "CocoMetric"
        or evaluator.get("evaluate") is not False
    ):
        raise ValueError("Expected the upstream inference-only COCO metric.")
    evaluator["result_type"] = ["polygon"]
    return cfg


def verified_sam_results(path, known, processed, count):
    if len(processed) != len(known) or set(processed) != known:
        raise ValueError(
            "SAM prediction did not process each input exactly once."
        )
    path = Path(path)
    if not path.is_file() and count == 0:
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, list)
        or len(data) != count
        or any(str(r.get("image_id")) not in known for r in data)
    ):
        raise ValueError(
            "Unexpected SAMPolyBuild prediction coverage or identifiers."
        )
    return data


def sam_upgrade_config(cfg, max_instances):
    """Override the official whole-image cap only for explicit tiled studies."""
    if type(max_instances) is not int or not 100 <= max_instances <= 1000:
        raise ValueError("Choose a SAM per-tile capacity between 100 and 1000.")
    test = cfg.model_cfg.panoptic_head.test_cfg
    test.rcnn.max_per_img = max_instances
    test.rpn.max_per_img = max(1000, max_instances)
    test.rpn.nms_pre = max(1000, max_instances)
    return cfg


def sam_predict(
    checkpoint, root, rows, stage, score_threshold, *, max_instances=None
):
    from PIL import Image
    import infer_auto

    inputs = stage / "sam-input"
    inputs.mkdir()
    for row in rows:
        Image.fromarray(source_rgb(row["paths"]["image"])).save(
            inputs / f"{row['index']:06d}.png"
        )
    work = stage / "sam-work"
    old = sys.argv[:]
    original = infer_auto.PLRunner
    processed = []
    counts = [0]

    class SingleDeviceRunner(original):

        @classmethod
        def from_cfg(cls, cfg):
            if max_instances is not None:
                cfg = sam_upgrade_config(cfg, max_instances)
            runner = super().from_cfg(
                sam_polygon_output_config(sam_single_device_config(cfg))
            )
            metric = runner.model.predict_evaluator
            update = metric.update
            compute = metric.compute

            def checked_compute(*args, **kwargs):
                try:
                    return compute(*args, **kwargs)
                except Exception:
                    # Lightning teardown hashes metric states. Nonempty lists
                    # of COCO dictionaries can mask the original I/O error.
                    metric.reset()
                    raise

            metric.compute = checked_compute

            def tracked(batch, samples):
                update(batch, samples)
                processed.extend(str(sample.img_id) for sample in samples)
                counts[0] = len(metric.results_poly)

            metric.update = tracked
            return runner

    infer_auto.PLRunner = SingleDeviceRunner
    try:
        sys.argv = [
            "infer_auto.py",
            "--config",
            str(root / "configs/auto_whumix.py"),
            "--ckpt_path",
            str(checkpoint),
            "--img_dir",
            str(inputs),
            "--img_suffix",
            ".png",
            "--work_dir",
            str(work),
            "--score_thr",
            str(score_threshold),
            "--gpu",
            "0",
        ]
        infer_auto.main()
    finally:
        sys.argv = old
        infer_auto.PLRunner = original
    path = work / "whumix_auto" / "results.json"
    known = {f"{r['index']:06d}" for r in rows}
    data = verified_sam_results(path, known, processed, counts[0])
    return {
        r["index"]: coco_polygons(
            [a for a in data if str(a["image_id"]) == f"{r['index']:06d}"],
            f"{r['index']:06d}",
        )
        for r in rows
    }


def isolated_sam_predict(
    checkpoint,
    root,
    rows,
    stage,
    score_threshold,
    seed,
    identity,
    *,
    max_instances=None,
    profile_cuda=False,
):
    """Fresh interpreter per bounded batch; never reuse MMEngine global managers."""
    stage = Path(stage).resolve()
    request = stage / "request.json"
    response = stage / "response.json"
    job = {
        "rows": [
            {
                "index": r["index"],
                "paths": {"image": str(r["paths"]["image"])},
                "image_sha256": r["image_sha256"],
            }
            for r in rows
        ],
        "seed": seed,
        "score_threshold": score_threshold,
        "model": identity,
    }
    if max_instances is not None:
        if type(max_instances) is not int or not 100 <= max_instances <= 1000:
            raise ValueError("Invalid upgraded SAM tile capacity.")
        job["inference_policy"] = {
            "name": "urban-tiled-v1",
            "max_instances": max_instances,
        }
    if profile_cuda:
        job["profile_cuda"] = True
    job["sha256"] = canonical_sha(job)
    request.write_text(json.dumps(job, allow_nan=False), encoding="utf-8")
    worker = Path(__file__).resolve().with_name("building_sam_worker.py")
    subprocess.run(
        [
            sys.executable,
            str(worker),
            "--request",
            str(request),
            "--response",
            str(response),
            "--upstream",
            str(root),
            "--checkpoint",
            str(checkpoint),
            "--authorized",
        ],
        cwd=root,
        check=True,
    )
    result = json.loads(response.read_text(encoding="utf-8"))
    if (
        result.get("sha256")
        != canonical_sha({k: v for k, v in result.items() if k != "sha256"})
        or result.get("request_sha256") != job["sha256"]
        or set(result.get("predictions", {})) != {str(r["index"]) for r in rows}
    ):
        raise ValueError(
            "Isolated SAM worker response differs from requested batch."
        )
    peak = float(result["peak_torch_allocated_mib"])
    if not np.isfinite(peak) or peak < 0:
        raise ValueError("Invalid SAM worker memory measurement.")
    return {int(k): v for k, v in result["predictions"].items()}, peak


def run(
    name,
    upstream,
    checkpoint,
    dataset_path,
    output,
    device,
    authorized,
    limit=None,
    *,
    pix_variant="inria",
    encoder_cache=False,
    protocol_path=None,
    verified_checkpoint=None,
    resume=False,
):
    import torch
    import importlib.metadata as metadata

    sys.dont_write_bytecode = True
    root = Path(upstream).resolve()
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    dataset_path = Path(dataset_path).resolve()
    if output.exists():
        raise ValueError("Choose a new external prediction directory.")
    identity = upstream_identity(name, root, checkpoint, authorized=authorized)
    dataset = load_dataset(dataset_path, verify_pixels=protocol_path is None)
    protocol = None
    split = "validation"
    if protocol_path is not None:
        from geospatial_vision.building_holdout import read_protocol

        protocol = read_protocol(protocol_path, dataset)
        split = "test"
        if limit is not None:
            raise ValueError("Frozen holdout requires complete coverage.")
    rows = [
        {**r, "index": i}
        for i, r in enumerate(
            r for r in dataset["samples"] if r["split"] == split
        )
    ]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No validation chips.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA is unavailable.")
    if name != "pix2poly" and (pix_variant != "inria" or encoder_cache):
        raise ValueError("Pix2Poly options require --model pix2poly.")
    if name == "sampolybuild" and device != "cuda":
        raise ValueError(
            "The official SAMPolyBuild automatic runner requires CUDA."
        )
    if name == "sampolybuild" and tuple(
        int(x) for x in torch.__version__.split("+")[0].split(".")[:2]
    ) < (2, 6):
        if verified_checkpoint != identity["checkpoint_sha256"]:
            raise ValueError(
                "Legacy SAM requires explicit verified tensor-only checkpoint SHA-256."
            )
    safe_load(torch)
    torch.manual_seed(731)
    np.random.seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    versions = {}
    for package in (
        "numpy",
        "rasterio",
        "torch",
        "torchvision",
        "transformers",
        "timm",
        "mmcv",
        "mmengine",
        "lightning",
        "pytorch-lightning",
        "opencv-python",
        "opencv-python-headless",
        "shapely",
        "scipy",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    settings = {
        "source_validity_policy": "zero_rgb_outside_observed_mask",
        "seed_policy": "per_sample_or_sam_batch_index",
        "prediction_adapter_sha256": file_sha256(
            (
                Path(__file__).resolve().parents[2]
                / "geospatial_vision/models/building_external.py"
            )
        ),
        "sam_batch_size": 16 if name == "sampolybuild" else None,
        "sam_serialization": "official_polygon_only"
        if name == "sampolybuild"
        else None,
        "sam_batch_isolation": "fresh_python_process"
        if name == "sampolybuild"
        else None,
        "sam_worker_sha256": file_sha256(
            Path(__file__).resolve().with_name("building_sam_worker.py")
        )
        if name == "sampolybuild"
        else None,
        "device": device,
        "torch": str(torch.__version__),
        "seed": 731,
        "dependencies": versions,
        "tile_size": 512
        if name == "unibuild"
        else 224
        if name == "pix2poly"
        else None,
        "stride": 384
        if name == "unibuild"
        else 168
        if name == "pix2poly"
        else None,
        "sam_score_threshold": 0.3 if name == "sampolybuild" else None,
        "sam_execution": "single_gpu_batch1_workers0"
        if name == "sampolybuild"
        else None,
        "pix_variant": pix_variant if name == "pix2poly" else None,
        "encoder_cache": encoder_cache if name == "pix2poly" else None,
        "pix_adapter_sha256": file_sha256(
            (
                Path(__file__).resolve().parents[2]
                / "geospatial_vision/reconstruction/building_pix2poly.py"
            )
        )
        if name == "pix2poly"
        else None,
        "checkpoint_loading": "weights_only",
        "split": split,
        "code_sha256": file_sha256(Path(__file__)),
    }
    if name == "unibuild":
        settings["checkpoint_metadata_policy"] = "scoped_numeric_numpy_scalars"
        settings["checkpoint_loader_sha256"] = file_sha256(
            (
                Path(__file__).resolve().parents[2]
                / "geospatial_vision/training/building_unibuild_checkpoint.py"
            )
        )
    if protocol is not None:
        from geospatial_vision.building_holdout import check_model

        check_model(protocol, identity, settings)
        settings["holdout_protocol_sha256"] = protocol["sha256"]
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    oldcwd = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        from geospatial_vision.building_study_cache import open_workspace
        from geospatial_vision.building_external import read_prediction

        work, work_sha = open_workspace(
            output.with_name(output.name + ".work"),
            {
                "dataset_fingerprint": dataset["fingerprint"],
                "model": identity,
                "settings": settings,
                "sample_ids": [r["id"] for r in rows],
            },
            resume,
        )
        result = work / "predictions"
        result.mkdir(exist_ok=True)
        receipts = []

        def existing(row):
            folder = f"sample-{row['index']:06d}"
            if not (result / folder).exists():
                return None
            _, _, receipt = read_prediction(
                result / folder, row["paths"]["image"], name
            )
            if receipt["model"] != identity or receipt["settings"] != settings:
                raise ValueError("Resumed prediction identity differs.")
            return {
                "id": row["id"],
                "folder": folder,
                "prediction_sha256": receipt["sha256"],
            }

        def write(row, payload):
            folder = f"sample-{row['index']:06d}"
            with TemporaryDirectory(prefix=".prediction-", dir=work) as temp:
                stage = Path(temp) / "sample"
                receipt = write_prediction(
                    stage,
                    row["paths"]["image"],
                    name,
                    payload,
                    identity,
                    settings,
                )
                stage.replace(result / folder)
            return {
                "id": row["id"],
                "folder": folder,
                "prediction_sha256": receipt["sha256"],
            }

        predict = None
        if name != "sampolybuild" and any(existing(r) is None for r in rows):
            predict = (
                unibuild_loader(checkpoint, device)
                if name == "unibuild"
                else pix2poly_loader(
                    checkpoint, device, pix_variant, encoder_cache
                )
            )
        step = 16 if name == "sampolybuild" else 1
        sam_peaks = []
        for offset in range(0, len(rows), step):
            batch = rows[offset : offset + step]
            prior = [existing(r) for r in batch]
            if all(prior):
                receipts.extend(prior)
                continue
            torch.manual_seed(731 + offset)
            np.random.seed(731 + offset)
            if name == "sampolybuild":
                with TemporaryDirectory(prefix=".sam-batch-", dir=work) as temp:
                    predictions, peak = isolated_sam_predict(
                        checkpoint,
                        root,
                        batch,
                        Path(temp),
                        0.3,
                        731 + offset,
                        identity,
                    )
                    sam_peaks.append(peak)
            else:
                predictions = {
                    batch[0]["index"]: predict(
                        source_rgb(batch[0]["paths"]["image"])
                    )
                }
            for row, old in zip(batch, prior):
                print(
                    f"{name} {split} {row['index']+1}: {row['id']}", flush=True
                )
                receipts.append(
                    old
                    if old is not None
                    else write(row, predictions[row["index"]])
                )
        if (
            upstream_identity(name, root, checkpoint, authorized=authorized)
            != identity
            or load_dataset(dataset_path, verify_pixels=False)["fingerprint"]
            != dataset["fingerprint"]
        ):
            raise ValueError(
                "External source, checkpoint or dataset changed during inference."
            )
        manifest = {
            "model": identity,
            "settings": settings,
            "dataset_fingerprint": dataset["fingerprint"],
            "samples": receipts,
            "test_evaluated": False,
            "seconds": time.monotonic() - start,
            "peak_torch_allocated_mib": (
                max(sam_peaks, default=None)
                if name == "sampolybuild"
                else torch.cuda.max_memory_allocated() / 1024**2
                if device == "cuda"
                else None
            ),
            "execution": {
                "workspace_sha256": work_sha,
                "seconds_scope": "current invocation only",
                "peak_scope": "maximum current invocation SAM worker allocation"
                if name == "sampolybuild"
                else "current process only",
            },
        }
        manifest["sha256"] = canonical_sha(manifest)
        manifest_file = result / "manifest.json"
        manifest_file.write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        result.replace(output)
    finally:
        os.chdir(oldcwd)
        sys.path.remove(str(root))
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=("unibuild", "sampolybuild", "pix2poly"),
        required=True,
    )
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    p.add_argument("--limit", type=int, choices=range(1, 37))
    p.add_argument(
        "--pix-variant", choices=("inria", "spacenet", "whu"), default="inria"
    )
    p.add_argument(
        "--encoder-cache",
        action="store_true",
        help="Opt-in cached image encoder; verify native prediction parity before ranking.",
    )
    p.add_argument(
        "--holdout-protocol",
        type=Path,
        help="Run only the frozen test split; no partial runs.",
    )
    p.add_argument(
        "--verified-checkpoint-sha256",
        help="Required for legacy SAM; reviewed tensor-only conversion hash.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse verified matching per-sample predictions.",
    )
    a = p.parse_args()
    run(
        a.model,
        a.upstream,
        a.checkpoint,
        a.dataset,
        a.output,
        a.device,
        a.authorized,
        a.limit,
        pix_variant=a.pix_variant,
        encoder_cache=a.encoder_cache,
        protocol_path=a.holdout_protocol,
        verified_checkpoint=a.verified_checkpoint_sha256,
        resume=a.resume,
    )
