"""Unqualified native-instance experiment on frozen, region-disjoint data.

No automatic promotion, external downloads, reference-driven inference or test
selection. Uses separate safetensors artifacts; legacy ONNX remains unchanged.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "train", "validate"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--backbone", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--tile-size", type=int, default=256)
    p.add_argument("--halo", type=int, default=32)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--crops-per-chip", type=int, default=4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    from vision.building_native_experiment import run
    result = run(a)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
