"""Reproduce local streaming runs and verify artifact bytes without pasted scripts."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha

BUNDLES = {
    "fast": ("unibuild-full", "UniBuild", "unibuild"),
    "precision": ("pix2poly-cached-full", "Pix2Poly", "pix2poly"),
}
ARTIFACTS = {
    "streaming_semantic": {"mask.tif", "probability.tif"},
    "streaming_instances": {
        "instances.tif",
        "mask.tif",
        "footprints.geojson",
        "footprints-native.json",
        "building_geometry.csv",
    },
}
EXTENSIONS = {".pth", ".pt", ".ckpt", ".safetensors", ".bin"}


def checkpoint(study, mode, data, explicit=None):
    bundle, _, model = BUNDLES[mode]
    m = json.loads(
        (Path(study) / bundle / "manifest.json").read_text(encoding="utf-8")
    )
    expected = m["model"]["checkpoint_sha256"]
    if m["model"]["name"] != model:
        raise ValueError("Unexpected checkpoint model in study receipt.")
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
    raise ValueError("No local checkpoint matches the study receipt SHA-256.")


def receipt(root):
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if m.get("sha256") != canonical_sha(
        {k: v for k, v in m.items() if k != "sha256"}
    ):
        raise ValueError("Invalid streaming manifest hash.")
    if set(m["artifacts"]) != ARTIFACTS.get(m["mode"]):
        raise ValueError(
            "Unexpected streaming artifact set; Precision requires vectors."
        )
    for name, expected in m["artifacts"].items():
        if file_sha256(root / name) != expected:
            raise ValueError("Artifact checksum mismatch: " + name)
    return m


def compare(previous, repeat):
    a, b = receipt(previous), receipt(repeat)
    identity_keys = (
        "mode",
        "model",
        "source_sha256",
        "shape",
        "device",
        "threshold",
    )
    identities = {k: a.get(k) == b.get(k) for k in identity_keys}
    names = sorted(set(a["artifacts"]) | set(b["artifacts"]))
    artifacts = {
        k: k in a["artifacts"]
        and k in b["artifacts"]
        and a["artifacts"][k] == b["artifacts"][k]
        for k in names
    }
    return {
        "previous": str(previous),
        "repeat": str(repeat),
        "identity_identical": identities,
        "artifacts_identical": artifacts,
        "previous_seconds": a["seconds"],
        "repeat_seconds": b["seconds"],
        "passed": all(identities.values()) and all(artifacts.values()),
        "scope": "Exact artifact bytes in the selected local execution environment.",
    }


def latest(results, mode, size):
    candidates = [
        p
        for p in Path(results).glob(f"{mode}-{size}-*")
        if p.is_dir() and (p / "manifest.json").is_file()
    ]
    if not candidates:
        raise ValueError(
            "No previous result; specify --previous or run inference first."
        )
    return max(candidates, key=lambda p: (p.stat().st_mtime, p.name))


def run(a):
    if a.action == "compare":
        report = compare(a.previous, a.repeat)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if a.action == "audit":
        from geospatial_vision.building_stream_audit import audit

        source = (
            a.source
            or a.data / "real-aoi" / "columbus" / f"columbus-{a.size}.tif"
        )
        previous = a.previous or latest(a.results, "precision", a.size)
        report = audit(source, previous)
        output = a.output or a.results.parent / (
            "topology-audit-" + stamp() + ".json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps(report, indent=2))
        print("Report:", output)
        return 0 if report["passed"] else 1
    modes = (
        tuple(BUNDLES)
        if a.action == "checkpoints" and a.mode is None
        else (a.mode or "precision",)
    )
    if a.action == "checkpoints":
        print(
            json.dumps(
                {
                    mode: str(checkpoint(a.study, mode, a.data, a.checkpoint))
                    for mode in modes
                },
                indent=2,
            )
        )
        return 0
    mode = modes[0]
    if not a.authorized:
        raise ValueError(
            "Confirm authorization to use the pinned model with --authorized."
        )
    source = (
        a.source or a.data / "real-aoi" / "columbus" / f"columbus-{a.size}.tif"
    )
    weights = checkpoint(a.study, mode, a.data, a.checkpoint)
    previous = None
    if a.action == "repeat":
        previous = a.previous or latest(a.results, mode, a.size)
        m = receipt(previous)
        if (
            m["source_sha256"] != file_sha256(source)
            or m["model"]["checkpoint_sha256"] != file_sha256(weights)
            or m["mode"]
            != (
                "streaming_semantic"
                if mode == "fast"
                else "streaming_instances"
            )
        ):
            raise ValueError(
                "Previous receipt differs from selected source, checkpoint or mode."
            )
    output = a.output or a.results / (
        f"{mode}-{a.size}-" + ("repeat-" if previous else "") + stamp()
    )
    if previous and output.resolve() == previous.resolve():
        raise ValueError("Repeat output must be separate.")
    command = [
        sys.executable,
        str(ROOT / "tooling/building_extraction/building_stream.py"),
        "--mode",
        mode,
        "--source",
        str(source),
        "--upstream",
        str(a.upstream or a.data / "upstream" / BUNDLES[mode][1]),
        "--checkpoint",
        str(weights),
        "--output",
        str(output),
        "--device",
        a.device,
        "--authorized",
    ]
    if mode == "precision":
        command.append("--vectors")
    subprocess.run(command, check=True, cwd=ROOT)
    if previous:
        report = compare(previous, output)
        comparison = output.with_name(output.name + "-comparison.json")
        with comparison.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    return 0


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("checkpoints", "run", "repeat", "compare", "audit")
    )
    p.add_argument("--mode", choices=tuple(BUNDLES))
    p.add_argument(
        "--size", type=int, choices=(1024, 2048, 4096, 8192), default=8192
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument(
        "--results", type=Path, default=ROOT / "data/real-aoi/results"
    )
    for name in (
        "source",
        "checkpoint",
        "upstream",
        "previous",
        "repeat",
        "output",
    ):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    if a.action == "compare" and (not a.previous or not a.repeat):
        p.error("compare requires --previous and --repeat")
    raise SystemExit(run(a))
