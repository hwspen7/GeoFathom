"""Content-addressed, atomic prediction caches independent of reference labels."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from imagery.store import file_sha256
from .building_dataset import canonical_sha
from .building_study_cache import read_sealed, sealed


class PredictionCache:
    """Verify both identity and bytes before reusing an expensive prediction.

    Callers supply only prediction dependencies. Evaluation and export have
    separate identities, so changing a label or a fusion rule cannot invalidate
    raw model work. Interrupted temporary writes are never accepted as entries.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = self.writes = 0

    def path(self, identity):
        digest = canonical_sha(identity)
        return self.root / digest[:2] / digest

    def get(self, identity):
        path = self.path(identity)
        if not path.exists():
            self.misses += 1
            return None
        receipt = read_sealed(path / "receipt.json")
        if (
            receipt["identity"] != identity
            or file_sha256(path / "values.npy") != receipt["array_sha256"]
        ):
            raise ValueError(
                "Prediction cache integrity mismatch: " + str(path)
            )
        values = np.load(path / "values.npy", allow_pickle=False)
        if (
            list(values.shape) != receipt["shape"]
            or str(values.dtype) != receipt["dtype"]
        ):
            raise ValueError("Prediction cache array layout differs.")
        self.hits += 1
        return values, receipt["diagnostics"]

    def put(self, identity, values, diagnostics=None):
        values = np.asarray(values)
        if (
            values.dtype.hasobject
            or values.dtype.kind not in "biuf"
            or not np.isfinite(values).all()
        ):
            raise ValueError("Cache requires finite numeric arrays.")
        path = self.path(identity)
        diagnostics = diagnostics or {}
        if path.exists():
            previous = self.get(identity)
            if not np.array_equal(previous[0], values):
                raise ValueError(
                    "Immutable prediction cache already contains different values."
                )
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prediction-", dir=path.parent) as temp:
            stage = Path(temp) / "entry"
            stage.mkdir()
            np.save(stage / "values.npy", values, allow_pickle=False)
            receipt = sealed(
                {
                    "identity": identity,
                    "shape": list(values.shape),
                    "dtype": str(values.dtype),
                    "diagnostics": diagnostics,
                    "array_sha256": file_sha256(stage / "values.npy"),
                }
            )
            (stage / "receipt.json").write_text(
                json.dumps(receipt, allow_nan=False), encoding="utf-8"
            )
            stage.replace(path)
        self.writes += 1

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes}
