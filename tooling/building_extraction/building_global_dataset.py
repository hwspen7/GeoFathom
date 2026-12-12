"""Create a frozen geographically split dataset from reviewed local chips."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from geospatial_vision.building_global_dataset import SOURCES, ingest
from geospatial_vision.building_dataset import load_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("catalog", "import", "audit"))
    p.add_argument("--source-root", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    if a.action == "catalog":
        print(json.dumps(SOURCES, indent=2))
        return
    if a.action == "import":
        if not all((a.source_root, a.manifest, a.output)):
            p.error("source-root, manifest and output required")
        path = ingest(
            a.source_root,
            a.output,
            json.loads(a.manifest.read_text(encoding="utf-8")),
            authorized=a.authorized,
        )
    else:
        path = a.dataset
    ds = load_dataset(path)
    print(
        json.dumps(
            {
                "dataset": str(path),
                "fingerprint": ds["fingerprint"],
                "counts": ds["counts"],
                "regions": ds["regions"],
                "instance_chips": sum(
                    "instances" in r["paths"] for r in ds["samples"]
                ),
                "qualified": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
