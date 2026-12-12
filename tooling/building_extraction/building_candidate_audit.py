"""Independently audit Open Cities candidate bytes, native grids and planned windows.

No model predictions, remote reads or test-label selection. Optionally append
all audited candidates to an existing development dataset's validation split.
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
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window, transform as window_transform

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, safe_relative, load_dataset, freeze_dataset
from tooling.building_open_cities_prepare import SCHEMA, verify, seal, choose_windows

CANDIDATE_SCHEMA = "geofathom-open-cities-candidates-1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_chip(root, row, scene):
    paths = {
        key: safe_relative(root, row[key])
        for key in ("image", "labels", "instances")
    }
    for key, path in paths.items():
        require(
            file_sha256(path) == row[key + "_sha256"],
            "Candidate artifact hash mismatch: " + row["id"],
        )
    x, y, w, h = row["source_window"]
    g = scene["grid"]
    expected = window_transform(Window(x, y, w, h), Affine(*g["transform"][:6]))
    with (
        rasterio.open(paths["image"]) as rgb,
        rasterio.open(paths["labels"]) as semantic,
        rasterio.open(paths["instances"]) as ref,
    ):
        require(
            rgb.shape == semantic.shape == ref.shape == (h, w),
            "Candidate shape mismatch.",
        )
        require(
            rgb.crs
            == semantic.crs
            == ref.crs
            == rasterio.crs.CRS.from_wkt(g["crs"])
            and rgb.transform
            == semantic.transform
            == ref.transform
            == expected,
            "Candidate native grid mismatch.",
        )
        require(
            rgb.count == 3
            and rgb.dtypes == ("uint8",) * 3
            and semantic.count == ref.count == 1
            and semantic.dtypes == ("uint8",)
            and ref.dtypes == ("int32",),
            "Candidate data type mismatch.",
        )
        require(semantic.nodata == 255, "Missing semantic unknown value.")
        image_valid = (rgb.read_masks() > 0).all(0)
        labels = semantic.read(1)
        known = semantic.read_masks(1) > 0
        ids = ref.read(1)
        require(
            np.array_equal(known, labels != 255)
            and np.isin(labels, [0, 1, 255]).all()
            and not (known & ~image_valid).any()
            and known.any(),
            "Invalid candidate eligibility mask.",
        )
        require(
            (ids >= 0).all() and np.array_equal(ids > 0, labels == 1),
            "Candidate instance/semantic mismatch.",
        )
        foreground = int((labels == 1).sum())
        unknown = int((~known).sum())
        require(
            foreground == row["foreground_pixels"]
            and unknown == row["unknown_pixels"],
            "Candidate receipt pixel counts differ.",
        )
        for key in ("overlap_pixels", "suspect_reference_pixels"):
            require(
                type(row[key]) is int and 0 <= row[key] <= unknown,
                "Invalid candidate unknown-pixel count.",
            )
        return {
            "pixels": w * h,
            "known_pixels": int(known.sum()),
            "unknown_pixels": unknown,
            "foreground_pixels": foreground,
            "image_invalid_pixels": int((~image_valid).sum()),
            "reference_instances": int(len(np.unique(ids[ids > 0]))),
            "empty_building_chips": int(foreground == 0),
            "chips": 1,
        }


def audit(candidate_path, plan_path):
    candidate_path = Path(candidate_path).resolve()
    root = candidate_path.parent
    p = verify(json.loads(Path(plan_path).read_text(encoding="utf-8")), SCHEMA)
    c = verify(
        json.loads(candidate_path.read_text(encoding="utf-8")), CANDIDATE_SCHEMA
    )
    require(
        c["plan_sha256"] == p["sha256"]
        and c["qualified_holdout"] is False
        and p["qualified_holdout"] is False
        and c["preparation_passed"] is True,
        "Candidate does not belong to the supplied unqualified plan.",
    )
    scenes = {}
    reports = {}
    expected = {}
    planned = 0
    for index, s in enumerate(p["scenes"]):
        key = (s["region"], s["scene_id"])
        require(key not in scenes, "Duplicate planned scene.")
        scenes[key] = s
        g = s["grid"]
        require(
            s["windows"]
            == choose_windows(
                g["width"],
                g["height"],
                p["size"],
                p["chips_per_scene"],
                s["scene_id"],
                p["seed"],
            ),
            "Sampling plan window mismatch.",
        )
        for k, w in enumerate(s["windows"]):
            expected[f"oc-{index:03d}-{k:03d}"] = (key, w)
            planned += 1
    for r in c["scene_reports"]:
        key = (r["region"], r["scene_id"])
        require(
            key in scenes and key not in reports,
            "Unexpected or duplicate scene report.",
        )
        s = scenes[key]
        require(r["group"] == s["conservative_group"], "Source group changed.")
        path = safe_relative(root, r["reference_file"])
        require(
            file_sha256(path) == r["reference_sha256"],
            "Original reference hash mismatch.",
        )
        if "reference_bytes" in r:
            require(
                path.stat().st_size == r["reference_bytes"],
                "Original reference byte count mismatch.",
            )
        require(
            r["statistics"]["planned_chips"] == len(s["windows"]),
            "Scene planned count mismatch.",
        )
        reports[key] = r
    require(set(reports) == set(scenes), "Missing scene audit.")
    stats = defaultdict(Counter)
    scene_counts = Counter()
    seen = set()
    image_hashes = set()
    seen_paths = set()
    for row in c["samples"]:
        identifier = row["id"]
        require(
            identifier in expected and identifier not in seen,
            "Unexpected or duplicate candidate ID.",
        )
        seen.add(identifier)
        key, window = expected[identifier]
        s = scenes[key]
        r = reports[key]
        require(
            (row["region"], row["scene_id"]) == key
            and row["source_window"] == window
            and row["group"] == s["conservative_group"]
            and row["source_image_url"] == s["image"]
            and row["source_labels_sha256"] == r["reference_sha256"]
            and row["image_metadata_sha256"] == s["image_metadata_sha256"],
            "Candidate source identity mismatch.",
        )
        require(
            "split" not in row, "Candidate package must not preassign a split."
        )
        require(
            row["image_sha256"] not in image_hashes,
            "Repeated candidate image bytes.",
        )
        image_hashes.add(row["image_sha256"])
        for name in ("image", "labels", "instances"):
            path = safe_relative(root, row[name]).resolve()
            require(path not in seen_paths, "Repeated candidate artifact path.")
            seen_paths.add(path)
        chip = audit_chip(root, row, s)
        stats[row["region"]].update(chip)
        scene_counts[key] += 1
    for key, r in reports.items():
        require(
            scene_counts[key] == r["statistics"].get("chips", 0),
            "Scene retained count mismatch.",
        )
        require(
            (scene_counts[key] > 0) == (r["preparation_status"] == "prepared"),
            "Scene status mismatch.",
        )
    total = Counter()
    for v in stats.values():
        total.update(v)
    retained = len(seen)
    regions = {k: dict(v) for k, v in sorted(stats.items())}
    groups = len({r["group"] for r in c["samples"]})
    require(
        0 < retained <= planned == c["planned_chips"]
        and retained == c["retained_chips"]
        and c["region_counts"] == {k: v["chips"] for k, v in regions.items()}
        and c["source_groups"] == groups,
        "Candidate batch totals mismatch.",
    )
    require(
        c["excluded_scenes"]
        == sum(r["preparation_status"] != "prepared" for r in reports.values())
        and c["quarantined_reference_features"]
        == sum(
            r.get("quarantined_reference_features", 0) for r in reports.values()
        ),
        "Scene exclusion or quarantine counts mismatch.",
    )
    return seal(
        {
            "schema": "geofathom-open-cities-candidate-audit-1",
            "candidate_sha256": c["sha256"],
            "plan_sha256": p["sha256"],
            "passed": True,
            "qualified_holdout": False,
            "planned_chips": planned,
            "retained_chips": retained,
            "source_groups": groups,
            "scene_count": len(scenes),
            "regional_statistics": regions,
            "totals": dict(total),
            "region_macro_unknown_fraction": float(
                np.mean(
                    [v["unknown_pixels"] / v["pixels"] for v in stats.values()]
                )
            ),
            "region_macro_foreground_fraction": float(
                np.mean(
                    [
                        v["foreground_pixels"] / v["known_pixels"]
                        for v in stats.values()
                    ]
                )
            ),
            "max_region_sample_fraction": max(
                v["chips"] for v in stats.values()
            )
            / retained,
            "limits": [
                "Checks local byte integrity and native raster consistency, not label correctness.",
                "No acquisition independence, cross-scene spatial disjointness or training overlap certification.",
                "Instance totals count per-chip instances, not unique city-wide buildings.",
            ],
        }
    )


def assemble(candidate_path, plan_path, development_path, output):
    candidate_path = Path(candidate_path).resolve()
    output = Path(output).resolve()
    require(not output.exists(), "Choose fresh development output.")
    receipt = audit(candidate_path, plan_path)
    c = verify(
        json.loads(candidate_path.read_text(encoding="utf-8")), CANDIDATE_SCHEMA
    )
    require(
        c["sha256"] == receipt["candidate_sha256"],
        "Candidate changed during audit.",
    )
    base = load_dataset(development_path)
    old = base["samples"]
    new = c["samples"]
    # Preserve original splits, including the legacy test split required by the
    # dataset schema. This enlarged package is not a new holdout.
    require(
        len(old) + len(new) <= 1000,
        "Development dataset exceeds sample budget.",
    )
    require(
        not (
            {r["region"] for r in old if r["split"] != "validation"}
            & {r["region"] for r in new}
        )
        and not (
            {r["group"] for r in old if r["split"] != "validation"}
            & {r["group"] for r in new}
        ),
        "Candidate validation conflicts with existing train/test identity.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".candidate-development-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        rows = []
        for index, r in enumerate(old + new):
            is_new = index >= len(old)
            row = {k: v for k, v in r.items() if k != "paths"}
            if is_new:
                row["id"] = "open-cities-" + r["id"]
                row["split"] = "validation"
            paths = (
                {
                    k: safe_relative(candidate_path.parent, r[k])
                    for k in ("image", "labels", "instances")
                }
                if is_new
                else r["paths"]
            )
            for name, path in paths.items():
                dest = stage / f"sample-{index:04d}-{name}.tif"
                shutil.copyfile(path, dest)
                require(
                    file_sha256(dest) == row[name + "_sha256"],
                    "Copied dataset bytes changed.",
                )
                row[name] = dest.name
            rows.append(row)
        path = freeze_dataset(
            stage,
            rows,
            provenance={
                "source": "original development plus audited Open Cities candidate validation",
                "base_fingerprint": base["fingerprint"],
                "candidate_sha256": c["sha256"],
                "candidate_audit_sha256": receipt["sha256"],
                "development_only": True,
                "training_overlap_review": "unknown",
                "qualified_holdout": False,
            },
        )
        dataset = load_dataset(path)
        (stage / "candidate-audit.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(output)
    result = {
        "dataset": str(output / "dataset.json"),
        "fingerprint": dataset["fingerprint"],
        "counts": dataset["counts"],
        "regions": dataset["regions"],
        "added_validation_samples": len(new),
        "candidate_audit": receipt["sha256"],
        "qualified_holdout": False,
        "development_only": True,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "assemble"))
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--development", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    if a.action == "assemble":
        if not a.development:
            p.error("assemble requires --development")
        assemble(
            a.candidate,
            a.plan,
            a.development,
            a.output or Path("data/open-cities") / ("development-" + stamp),
        )
    else:
        result = audit(a.candidate, a.plan)
        output = a.output or a.candidate.parent / ("audit-" + stamp + ".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(json.dumps({**result, "report": str(output)}, indent=2))
