"""Create a frozen prospective holdout from reviewed local, independently labeled scenes.

Development chips are copied unchanged. Test chips are a deterministic
nonoverlapping tiling of georeferenced RGB/instance rasters; selection does not
use building density or model predictions. Source review is operator evidence,
not independent verification of pretraining membership.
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
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import load_dataset, freeze_dataset
from geospatial_vision.building_holdout import source_audit


def prepare(development, inventory, output, chip_size=512):
    development = load_dataset(development)
    inventory = Path(inventory).resolve()
    output = Path(output).resolve()
    definition = json.loads(inventory.read_text(encoding="utf-8"))
    sources = definition.get("sources", [])
    if (
        output.exists()
        or not 1 <= len(sources) <= 200
        or not 128 <= chip_size <= 1024
    ):
        raise ValueError(
            "Choose a fresh output, 1–200 reviewed sources and 128–1024 pixel chips."
        )
    dev = [r for r in development["samples"] if r["split"] != "test"]
    groups = {r["group"] for r in dev}
    regions = {r["region"] for r in dev}
    # Source digests prevent identical acquisitions from being described as
    # several independent scenes. Spatial/temporal independence remains reviewed evidence.
    hashes = set()
    review = {}
    source_stats = []
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".prepare-holdout-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for i, row in enumerate(dev):
            new = {k: v for k, v in row.items() if k != "paths"}
            for key, path in row["paths"].items():
                dst = stage / f"development-{i:04d}-{key}.tif"
                shutil.copyfile(path, dst)
                new[key] = dst.name
                if file_sha256(dst) != row[key + "_sha256"]:
                    raise ValueError("Development bytes changed during copy.")
            rows.append(new)
        for source_index, item in enumerate(sources):
            group = item.get("group")
            region = item.get("region")
            if (
                not isinstance(group, str)
                or not group.strip()
                or group in groups
                or not isinstance(region, str)
                or not region.strip()
                or region in regions
            ):
                raise ValueError(
                    "New test groups must be unique and test regions disjoint from development."
                )
            groups.add(group)
            evidence = {
                key: item.get(key)
                for key in (
                    "source",
                    "acquisition",
                    "label_source",
                    "license",
                    "training_overlap_review",
                    "status",
                )
            }
            if any(
                not isinstance(v, str) or not v.strip()
                for v in evidence.values()
            ):
                raise ValueError(
                    "Each source needs explicit provenance and an overlap review."
                )
            image = (inventory.parent / item["image"]).resolve()
            instances = (inventory.parent / item["instances"]).resolve()
            digest = file_sha256(image)
            label_digest = file_sha256(instances)
            if digest in hashes or digest in {r["image_sha256"] for r in dev}:
                raise ValueError(
                    "Repeated image bytes cannot count as separate test sources."
                )
            hashes.add(digest)
            review[group] = evidence
            kept = 0
            excluded = 0
            edge = 0
            with (
                rasterio.open(image) as rgb,
                rasterio.open(instances) as labels,
            ):
                if (
                    rgb.count != 3
                    or any(t != "uint8" for t in rgb.dtypes)
                    or not rgb.crs
                    or rgb.transform.is_identity
                    or labels.count != 1
                    or not np.issubdtype(np.dtype(labels.dtypes[0]), np.integer)
                    or (rgb.shape, rgb.crs, rgb.transform)
                    != (labels.shape, labels.crs, labels.transform)
                ):
                    raise ValueError(
                        "Require aligned georeferenced uint8 RGB and integer reference instance rasters."
                    )
                for y in range(0, rgb.height, chip_size):
                    for x in range(0, rgb.width, chip_size):
                        h = min(chip_size, rgb.height - y)
                        w = min(chip_size, rgb.width - x)
                        if min(h, w) < 32:
                            edge += 1
                            continue
                        window = Window(x, y, w, h)
                        img = rgb.read(window=window, masked=True)
                        ref = labels.read(1, window=window, masked=True)
                        if (
                            np.ma.getmaskarray(img).any()
                            or np.ma.getmaskarray(ref).any()
                        ):
                            excluded += 1
                            continue
                        if np.any(ref.data < 0) or np.any(
                            ref.data > np.iinfo(np.int32).max
                        ):
                            raise ValueError("Invalid reference instance ID.")
                        if len(rows) >= 1000:
                            raise ValueError(
                                "Frozen dataset would exceed 1000 chips; narrow the prospective inventory before evaluation."
                            )
                        stem = f"test-{source_index:03d}-{y:06d}-{x:06d}"
                        row = {
                            "id": stem,
                            "region": region,
                            "group": group,
                            "split": "test",
                            "coordinate_space": "georeferenced",
                            "source_image_sha256": digest,
                            "source_instance_sha256": label_digest,
                            "source_window": [x, y, w, h],
                        }
                        profile = {
                            "driver": "GTiff",
                            "width": w,
                            "height": h,
                            "crs": rgb.crs,
                            "transform": rgb.window_transform(window),
                            "compress": "deflate",
                        }
                        for key, values in (
                            ("image", img.data),
                            ("labels", (ref.data > 0).astype(np.uint8)[None]),
                            ("instances", ref.data.astype(np.int32)[None]),
                        ):
                            dst = stage / f"{stem}-{key}.tif"
                            with rasterio.open(
                                dst,
                                "w",
                                **profile,
                                count=values.shape[0],
                                dtype=values.dtype,
                            ) as ds:
                                ds.write(values)
                            row[key] = dst.name
                            row[key + "_sha256"] = file_sha256(dst)
                        rows.append(row)
                        kept += 1
            if (
                not kept
                or file_sha256(image) != digest
                or file_sha256(instances) != label_digest
            ):
                raise ValueError(
                    "Source has no fully observed test chips or changed during preparation."
                )
            source_stats.append(
                {
                    "region": region,
                    "group": group,
                    "image_sha256": digest,
                    "instances_sha256": label_digest,
                    "chips": kept,
                    "excluded_unknown": excluded,
                    "excluded_small_edge": edge,
                }
            )
        path = freeze_dataset(
            stage,
            rows,
            provenance={
                "source": "operator-reviewed prospective scenes",
                "development_fingerprint": development["fingerprint"],
                "chip_size": chip_size,
                "source_statistics": source_stats,
                "selection": "all nonoverlapping eligible chips; no model- or density-based selection",
            },
        )
        dataset = load_dataset(path)
        audit = {
            "dataset_fingerprint": dataset["fingerprint"],
            "groups": review,
        }
        source_audit(dataset, audit)
        (stage / "source-audit.json").write_text(
            json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(output)
    print(
        json.dumps(
            {
                "dataset": str(output / "dataset.json"),
                "audit": str(output / "source-audit.json"),
                "counts": dataset["counts"],
                "regions": dataset["regions"],
                "source_statistics": source_stats,
            },
            indent=2,
        )
    )
    return output / "dataset.json"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chip-size", type=int, default=512)
    a = p.parse_args()
    prepare(a.development, a.inventory, a.output, a.chip_size)
