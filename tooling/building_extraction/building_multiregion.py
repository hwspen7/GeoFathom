"""Run the complete local multi-region validation with existing isolated environments."""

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
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, load_dataset
from tooling.building_external_study import read_bundle

MODELS = {
    "unibuild": ("unibuild-full", "UniBuild", "geofathom-dino"),
    "pix2poly": ("pix2poly-cached-full", "Pix2Poly", "geofathom-pix2poly"),
    "sampolybuild": (
        "sampolybuild-full",
        "SAMPolyBuild",
        "geofathom-sampolybuild",
    ),
}
BASELINE = ("hotosm-dinov3s-buildings-fp32", "whu-unetplusplus-efficientnet-b4")
EXTENSIONS = {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}


def reference_identity(study, name):
    bundle, _, _ = MODELS[name]
    m = json.loads(
        (Path(study) / bundle / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        m["sha256"]
        != canonical_sha({k: v for k, v in m.items() if k != "sha256"})
        or m["model"]["name"] != name
        or m["settings"]["checkpoint_loading"] != "weights_only"
        or m["settings"]["split"] != "validation"
    ):
        raise ValueError("Invalid original model study receipt: " + name)
    return m["model"], m["settings"]


def find_weights(data, expected, explicit=None):
    candidates = (
        [Path(explicit)]
        if explicit
        else sorted(
            p
            for p in Path(data).rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and p.suffix.lower() in EXTENSIONS
        )
    )
    for path in candidates:
        if path.is_file() and file_sha256(path) == expected:
            return path.resolve()
    raise ValueError("No local checkpoint matches SHA-256 " + expected)


def conda_command(environment, arguments):
    executable = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not executable:
        raise ValueError(
            "Activate the geofathom environment before launching the workflow."
        )
    return [
        executable,
        "run",
        "--no-capture-output",
        "-n",
        environment,
        "python",
        *arguments,
    ]


def predict_model(a, dataset, name):
    bundle, upstream, environment = MODELS[name]
    environment = a.environment or environment
    identity, settings = reference_identity(a.study, name)
    output = a.output / name
    if output.exists():
        actual, m, reader = read_bundle(output, dataset, lazy=True)
        if actual != name or m["model"] != identity:
            raise ValueError(
                "Existing prediction bundle model identity differs."
            )
        reader.verify_all()
        print(
            f"{name}: verified complete bundle; skipping inference.", flush=True
        )
        return
    if not a.authorized:
        raise ValueError(
            "Review model and weight permissions before passing --authorized."
        )
    weights = find_weights(a.data, identity["checkpoint_sha256"], a.checkpoint)
    cmd = [
        str(ROOT / "tooling/building_extraction/building_external_predict.py"),
        "--model",
        name,
        "--upstream",
        str(a.data / "upstream" / upstream),
        "--checkpoint",
        str(weights),
        "--dataset",
        str(a.dataset),
        "--output",
        str(output),
        "--device",
        "cuda",
        "--authorized",
        "--resume",
    ]
    if name == "pix2poly":
        cmd += ["--pix-variant", settings.get("pix_variant") or "inria"]
        if settings.get("encoder_cache"):
            cmd.append("--encoder-cache")
    if name == "sampolybuild":
        # Reuse only the exact tensor-only checkpoint previously accepted
        # under the recorded weights-only validation receipt.
        cmd += ["--verified-checkpoint-sha256", identity["checkpoint_sha256"]]
    print(f"Running {name} in {environment}: {weights}", flush=True)
    subprocess.run(conda_command(environment, cmd), cwd=ROOT, check=True)
    actual, m, reader = read_bundle(output, dataset, lazy=True)
    if actual != name or m["model"] != identity:
        raise ValueError("New prediction bundle model identity differs.")
    reader.verify_all()


def run(a):
    dataset = load_dataset(a.dataset)
    if dataset["definition"]["provenance"].get("development_only") is not True:
        raise ValueError(
            "This launcher is for the assembled development-only dataset."
        )
    print(
        json.dumps(
            {
                "fingerprint": dataset["fingerprint"],
                "validation": dataset["counts"]["validation"],
                "regions": dataset["regions"]["validation"],
                "qualified_holdout": False,
            },
            indent=2,
        ),
        flush=True,
    )
    if a.action in ("predict", "all"):
        names = tuple(MODELS) if a.model == "all" else (a.model,)
        if len(names) > 1 and (a.checkpoint or a.environment):
            raise ValueError(
                "Explicit checkpoint/environment overrides require one model."
            )
        for name in names:
            predict_model(a, dataset, name)
    if a.action in ("compare", "all"):
        report = a.output / "comparison"
        if report.exists():
            raise ValueError(
                "Comparison already completed; preserve it or choose a fresh results directory."
            )
        bundles = [a.output / name for name in MODELS]
        for path in bundles:
            if not (path / "manifest.json").is_file():
                raise ValueError(
                    "Complete prediction bundle required: " + str(path)
                )
        subprocess.run(
            [
                sys.executable,
                str(
                    ROOT
                    / "tooling/building_extraction/building_external_study.py"
                ),
                "--dataset",
                str(a.dataset),
                "--baseline",
                *BASELINE,
                "--bundles",
                *map(str, bundles),
                "--output",
                str(report),
                "--device",
                "cuda",
                "--resume",
            ],
            cwd=ROOT,
            check=True,
        )
    print("MULTIREGION WORKFLOW COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("predict", "compare", "all"))
    p.add_argument("--model", choices=("all", *MODELS), default="all")
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/building-multiregion-development/dataset.json",
    )
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/building-multiregion-results",
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--environment")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    for name in ("dataset", "study", "data", "output"):
        setattr(a, name, getattr(a, name).resolve())
    run(a)
