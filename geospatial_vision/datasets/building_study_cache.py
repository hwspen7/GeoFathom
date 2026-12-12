"""Immutable per-sample work receipts for resumable external studies."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from imagery.store import file_sha256
from .building_dataset import canonical_sha


def sealed(value):
    return {**value, "sha256": canonical_sha(value)}


def read_sealed(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("sha256") != canonical_sha(
        {k: v for k, v in value.items() if k != "sha256"}
    ):
        raise ValueError("Invalid study work receipt: " + str(path))
    return value


def open_workspace(root, identity, resume):
    root = Path(root)
    expected = sealed(identity)
    if root.exists():
        if not resume or read_sealed(root / "identity.json") != expected:
            raise ValueError(
                "Study workspace exists or identity differs; choose a fresh output."
            )
    else:
        root.mkdir(parents=True)
        (root / "identity.json").write_text(
            json.dumps(expected, allow_nan=False), encoding="utf-8"
        )
    return root, expected["sha256"]


def save_sample(root, index, identity, row, base, records, risk, structural):
    root = Path(root)
    dest = root / f"sample-{index:06d}"
    if dest.exists():
        raise ValueError("Sample work already exists.")
    with TemporaryDirectory(prefix=".sample-", dir=root) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        np.savez_compressed(stage / "baseline.npz", **base)
        receipt = sealed(
            {
                "workspace": identity,
                "id": row["id"],
                "baseline_sha256": file_sha256(stage / "baseline.npz"),
                "records": records,
                "risk": risk,
                "structural": structural,
            }
        )
        (stage / "receipt.json").write_text(
            json.dumps(receipt, allow_nan=False), encoding="utf-8"
        )
        stage.replace(dest)
    return receipt


def load_sample(root, index, identity, row, recipe_count, *, arrays=False):
    path = Path(root) / f"sample-{index:06d}"
    receipt = read_sealed(path / "receipt.json")
    if (
        receipt["workspace"] != identity
        or receipt["id"] != row["id"]
        or len(receipt["records"]) != recipe_count
        or any(
            r["sample_id"] != row["id"]
            or r["region"] != row["region"]
            or r["group"] != row["group"]
            for r in receipt["records"]
        )
        or file_sha256(path / "baseline.npz") != receipt["baseline_sha256"]
    ):
        raise ValueError("Study sample work identity or bytes differ.")
    if not arrays:
        return receipt
    with np.load(path / "baseline.npz", allow_pickle=False) as data:
        base = {key: data[key] for key in data.files}
    if (
        "valid" not in base
        or "probability" not in base
        or base["valid"].dtype != np.bool_
    ):
        raise ValueError("Invalid baseline cache.")
    return receipt, base
