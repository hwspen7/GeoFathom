"""Atomic bounded epoch checkpoints; load tensor-only payloads, never arbitrary pickle."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from imagery.store import file_sha256
from .building_study_cache import sealed, read_sealed


def save_epoch(root, identity, state, epoch):
    import torch

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = f"epoch-{epoch:04d}"
    dest = root / name
    if dest.exists():
        raise ValueError("Checkpoint epoch already exists.")
    with TemporaryDirectory(prefix=".epoch-", dir=root) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        torch.save(state, stage / "state.pt")
        receipt = sealed(
            {
                "schema": "building-epoch-1",
                "identity": identity,
                "epoch": epoch,
                "state_sha256": file_sha256(stage / "state.pt"),
            }
        )
        (stage / "receipt.json").write_text(
            json.dumps(receipt, allow_nan=False), encoding="utf-8"
        )
        stage.replace(dest)
    # Retain two committed epochs only. Never remove the preceding state before
    # the new directory is complete. Temporary partial writes are not selected.
    for old in sorted(root.glob("epoch-[0-9][0-9][0-9][0-9]"))[:-2]:
        shutil.rmtree(old)
    return dest


def load_epoch(root, identity):
    import torch

    root = Path(root)
    entries = sorted(root.glob("epoch-[0-9][0-9][0-9][0-9]"))
    if not entries:
        return None
    latest = entries[-1]
    receipt = read_sealed(latest / "receipt.json")
    if (
        receipt["schema"] != "building-epoch-1"
        or receipt["identity"] != identity
        or latest.name != f'epoch-{receipt["epoch"]:04d}'
        or file_sha256(latest / "state.pt") != receipt["state_sha256"]
    ):
        raise ValueError(
            "Checkpoint identity or bytes differ; do not silently resume."
        )
    state = torch.load(
        latest / "state.pt", map_location="cpu", weights_only=True
    )
    if state["epoch"] != receipt["epoch"]:
        raise ValueError("Checkpoint epoch differs.")
    return state
