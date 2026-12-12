"""Pinned P3 inventory, image metadata and validation-only COCO conversion smoke."""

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
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256

REPO = "rsi/PixelsPointsPolygons"
REVISION = "abaec3f49593511f9b09988147e8efb3830a2383"
REGIONS = ("CH", "NY", "NZ")
ANNOTATIONS = "data/224/annotations/buildings"
MAX_ANNOTATION_BYTES = 256 * 1024**2


def image_name(region):
    return f"image0_{region}_val.tif"


def image_path(region):
    return f"data/224/images/val/{region}/0/{image_name(region)}"


def tokens(path):
    return re.split(r"[^a-zA-Z0-9]+", path.lower())


def validation_files(entries):
    return sorted(
        e.path
        for e in entries
        if e.path.endswith(".json")
        and "val" in tokens(e.path)
        and getattr(e, "size", None) is not None
        and 0 < e.size <= MAX_ANNOTATION_BYTES
    )


def annotated_validation_rows(data, region):
    """Use actual COCO image names, not an assumption that image0 has labels."""
    pattern = re.compile(
        r"image(\d+)_" + re.escape(region) + r"_val\.tif", re.I
    )
    annotated = {
        a["image_id"] for a in data["annotations"] if not a.get("iscrowd", 0)
    }
    matches = {}
    for row in data["images"]:
        name = Path(row["file_name"].replace("\\", "/")).name
        match = pattern.fullmatch(name)
        if match and row["id"] in annotated:
            if name in matches:
                raise ValueError("Ambiguous COCO image name: " + name)
            matches[name] = (int(match.group(1)), row)
    return [
        row for _, row in sorted(matches.values(), key=lambda pair: pair[0])
    ]


def resolve_image_path(entries, name, region):
    prefix = f"data/224/images/val/{region}/"
    matches = [
        e.path
        for e in entries
        if e.path.startswith(prefix)
        and e.path.rsplit("/", 1)[-1] == name
        and getattr(e, "size", None) is not None
    ]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous validation image path: " + name)
    return matches[0]


def decode_segmentation(seg, h, w):
    from pycocotools import mask

    if isinstance(seg, list):
        if not seg:
            raise ValueError("Empty COCO segmentation.")
        rle = mask.merge(mask.frPyObjects(seg, h, w))
    elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
        rle = mask.frPyObjects(seg, h, w)
    else:
        rle = seg
    pixels = mask.decode(rle)
    if pixels.shape != (h, w):
        raise ValueError("COCO mask shape differs from image.")
    return pixels.astype(bool)


def convert_labels(annotations, valid, decode=decode_segmentation):
    """Unknown support is excluded, never reclassified as background."""
    h, w = valid.shape
    ids = np.zeros((h, w), np.int32)
    unknown = ~valid.copy()
    overlap = np.zeros((h, w), bool)
    seen = set()
    for i, ann in enumerate(sorted(annotations, key=lambda a: a["id"]), 1):
        if ann["id"] in seen:
            raise ValueError("Duplicate COCO annotation ID.")
        seen.add(ann["id"])
        pixels = decode(ann["segmentation"], h, w)
        if pixels.shape != ids.shape or pixels.dtype != np.bool_:
            raise ValueError("Invalid decoded COCO segmentation.")
        if ann.get("iscrowd", 0):
            unknown |= pixels
            continue
        overlap |= pixels & (ids > 0)
        ids[pixels & (ids == 0)] = i
    unknown |= overlap
    ids[unknown] = -1
    return ids, overlap


def inventory(api):
    entries = list(
        api.list_repo_tree(
            repo_id=REPO,
            repo_type="dataset",
            revision=REVISION,
            path_in_repo=ANNOTATIONS,
            recursive=True,
        )
    )
    rows = [{"path": e.path, "size": getattr(e, "size", None)} for e in entries]
    return entries, rows


def run(action, root, output=None):
    from huggingface_hub import HfApi, hf_hub_download

    root = Path(root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    actual = api.dataset_info(REPO, revision=REVISION).sha
    if actual != REVISION:
        raise ValueError("Pinned P3 revision mismatch.")
    if action == "inventory":
        _, rows = inventory(api)
        report = {
            "repository": REPO,
            "revision": actual,
            "building_annotations": rows,
        }
        print(json.dumps(report, indent=2))
        return report

    def download(name):
        return Path(
            hf_hub_download(
                repo_id=REPO,
                repo_type="dataset",
                revision=REVISION,
                filename=name,
                local_dir=raw,
            )
        )

    entries, rows = inventory(api)
    candidates = validation_files(entries)
    if action == "smoke" and not candidates:
        raise ValueError(
            "No validation-only building COCO JSON discovered. Inspect inventory."
        )
    output = (
        Path(output)
        if output
        else root
        / (
            action
            + "-"
            + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        )
    )
    if output.exists():
        raise ValueError("Choose a fresh report directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    coverage = {}
    report = {
        "repository": REPO,
        "revision": actual,
        "scope": "Official validation split only; not a qualified holdout.",
        "building_annotations": rows,
        "images": [],
    }
    with TemporaryDirectory(prefix=".p3-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for region in REGIONS:
            name = image_name(region)
            path = image_path(region)
            match = None
            if action == "smoke":
                regional = [
                    p for p in candidates if region.lower() in tokens(p)
                ]
                for candidate in regional + [
                    p for p in candidates if p not in regional
                ]:
                    if candidate not in cache:
                        local = download(candidate)
                        if local.stat().st_size > MAX_ANNOTATION_BYTES:
                            raise ValueError("COCO JSON exceeds byte budget.")
                        cache[candidate] = (
                            local,
                            json.loads(local.read_text(encoding="utf-8")),
                        )
                    local, data = cache[candidate]
                    rows = annotated_validation_rows(data, region)
                    if rows:
                        metadata = rows[0]
                        name = Path(
                            metadata["file_name"].replace("\\", "/")
                        ).name
                        match = (candidate, local, data, metadata)
                        coverage[region] = {
                            "status": "selected",
                            "annotated_images_in_manifest": len(rows),
                            "manifest": candidate,
                            "image": name,
                        }
                        break
                if match is None:
                    coverage[region] = {
                        "status": "no_matching_individual_building_validation_annotations",
                        "checked_manifests": candidates,
                    }
                    print(
                        f"{region}: no matching individual-building validation labels; not evaluated.",
                        flush=True,
                    )
                    continue
                if name != image_name(region):
                    entries = api.list_repo_tree(
                        repo_id=REPO,
                        repo_type="dataset",
                        revision=REVISION,
                        path_in_repo=f"data/224/images/val/{region}",
                        recursive=True,
                    )
                    path = resolve_image_path(entries, name, region)
            image = download(path)
            with rasterio.open(image) as src:
                if src.count < 3:
                    raise ValueError("Expected RGB bands.")
                row = {
                    "region": region,
                    "image_path": path,
                    "image_sha256": file_sha256(image),
                    "shape": list(src.shape),
                    "bands": src.count,
                    "dtypes": list(src.dtypes),
                    "crs": str(src.crs) if src.crs else None,
                    "resolution": list(src.res),
                    "bounds": list(src.bounds),
                    "tags": src.tags(),
                }
                if action == "smoke":
                    candidate, local, data, metadata = match
                    if tuple(src.shape) != (
                        metadata["height"],
                        metadata["width"],
                    ):
                        raise ValueError("Image/COCO dimensions differ.")
                    if any(t != "uint8" for t in src.dtypes[:3]):
                        raise ValueError("Expected native uint8 RGB.")
                    annotations = [
                        a
                        for a in data["annotations"]
                        if a["image_id"] == metadata["id"]
                    ]
                    valid = (src.read_masks([1, 2, 3]) > 0).all(0)
                    ids, overlap = convert_labels(annotations, valid)
                    dest = stage / f"{region}-instances.tif"
                    profile = dict(
                        driver="GTiff",
                        width=src.width,
                        height=src.height,
                        count=1,
                        dtype="int32",
                        nodata=-1,
                        compress="deflate",
                    )
                    # Preserve real georeferencing only; never invent a CRS.
                    if src.crs:
                        profile.update(crs=src.crs, transform=src.transform)
                    with rasterio.open(dest, "w", **profile) as dst:
                        dst.write(ids, 1)
                    row.update(
                        annotation_file=candidate,
                        annotation_sha256=file_sha256(local),
                        image_metadata=metadata,
                        annotations=len(annotations),
                        raster_instances=int(len(np.unique(ids[ids > 0]))),
                        foreground_pixels=int((ids > 0).sum()),
                        overlap_pixels=int(overlap.sum()),
                        unknown_pixels=int((ids < 0).sum()),
                        instances_file=dest.name,
                        instances_sha256=file_sha256(dest),
                    )
                report["images"].append(row)
        if action == "smoke":
            report["region_coverage"] = coverage
            report["converted_regions"] = [
                r["region"] for r in report["images"]
            ]
            report["all_requested_regions_converted"] = len(
                report["images"]
            ) == len(REGIONS)
            report["format_smoke_passed"] = bool(report["images"])
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(output)
    print(json.dumps(report, indent=2, allow_nan=False))
    print("Report:", output / "report.json")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inventory", "metadata", "smoke"))
    p.add_argument("--root", type=Path, default=Path("data/p3-benchmark"))
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = run(a.action, a.root, a.output)
    if a.action == "smoke" and not report["format_smoke_passed"]:
        raise SystemExit(1)
