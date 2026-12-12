"""Run the published MRPolyBuild PlanetScope pipeline on native medium-resolution data.

Requires Linux/WSL2, reviewed pinned upstream checkout and full stage-two
checkpoint. No artificial downsampling of high-resolution benchmark scenes.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, os, sys, subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import rasterio
from imagery.store import file_sha256
from tooling.building_urban_audit import ground_sampling
from geospatial_vision.building_study_cache import sealed
from tooling.building_urban_upgrade import atomic_json

REVISION = "70f105a51c0473a01073e1bb5243818b6498e307"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    for name in ("upstream", "checkpoint", "image", "output"):
        setattr(a, name, getattr(a, name).resolve())
    if not a.authorized or a.output.exists() or os.name == "nt":
        raise ValueError(
            "Use Linux/WSL2, explicit authorization and fresh output"
        )
    if (
        subprocess.check_output(
            ["git", "-C", str(a.upstream), "rev-parse", "HEAD"], text=True
        ).strip()
        != REVISION
    ):
        raise ValueError("MRPolyBuild source revision differs")
    if subprocess.check_output(
        [
            "git",
            "-C",
            str(a.upstream),
            "status",
            "--porcelain",
            "--untracked-files=no",
        ],
        text=True,
    ).strip():
        raise ValueError("Upstream source modified")
    digest = file_sha256(a.checkpoint)
    source = file_sha256(a.image)
    if digest != a.checkpoint_sha256:
        raise ValueError("Checkpoint hash differs")
    with rasterio.open(a.image) as src:
        gsd = ground_sampling(src)
        if (
            None in gsd
            or min(gsd) < 3
            or max(gsd) > 5
            or src.shape != (2048, 2048)
            or src.count != 3
        ):
            raise ValueError(
                "Require actual 2048px RGB PlanetScope-like scene at 3–5 m, not resampled high-res data"
            )
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    from tooling.building_external_predict import safe_load

    safe_load(torch)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.chdir(a.upstream)
    sys.path.insert(0, str(a.upstream))
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmdet.registry import MODELS
    from mmdet.utils.planet_inferencer import InferencePipeline
    import mmpretrain.models

    cfg = Config.fromfile("demo/configs/inf_demo.py")
    init_default_scope(cfg.get("default_scope", "mmdet"))
    model = MODELS.build(cfg.model)
    state = torch.load(
        str(a.checkpoint), map_location="cpu", weights_only=True
    )["state_dict"]
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in state.items()}, strict=True
    )
    model.cuda().eval()
    a.output.mkdir(parents=True)
    with TemporaryDirectory(prefix="mrpolybuild-") as temp:
        root = Path(temp)
        # Preserve original raster bytes and georeferencing.
        (root / "scene.tif").symlink_to(a.image)
        (root / "all.txt").write_text("scene.tif\n", encoding="utf-8")
        cfg.test_dataloader.dataset.data_root = str(root)
        cfg.test_dataloader.dataset.ann_file = "all.txt"
        cfg.test_dataloader.num_workers = 0
        cfg.test_dataloader.persistent_workers = False
        loader = Runner.build_dataloader(cfg.test_dataloader)
        save = {
            "save_results": True,
            "out_dir": str(a.output),
            "out_poly_scale": 1 / 8.0,
        }
        count = InferencePipeline(model, len(loader), save, cpu_workers=2).run(
            loader
        )
    target = a.output / "geojson" / "scene.geojson"
    if (
        count != 1
        or not target.is_file()
        or file_sha256(a.image) != source
        or file_sha256(a.checkpoint) != digest
    ):
        raise ValueError(
            "Incomplete medium-resolution execution or source bytes changed"
        )
    result = sealed(
        {
            "schema": "mrpolybuild-scene",
            "source_sha256": source,
            "checkpoint_sha256": digest,
            "upstream_revision": REVISION,
            "gsd_m": list(gsd),
            "vector_sha256": file_sha256(target),
            "feature_count": len(
                json.loads(target.read_text(encoding="utf-8"))["features"]
            ),
            "observed_detail_m": list(gsd),
            "test_evaluated": False,
            "qualified": False,
        }
    )
    atomic_json(a.output / "report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
