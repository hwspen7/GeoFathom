"""Native-grid contracts for operator-local pretrained building candidates.

External repositories execute only in explicitly invoked local research tools,
never in an API request or production inference worker.
"""

import json
from pathlib import Path
import subprocess

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from imagery.store import file_sha256
from imagery.raster import RasterError
from .building_dataset import canonical_sha

CATALOG = {
    "unibuild": {
        "repository": "https://github.com/zhu-xlab/UniBuild.git",
        "revision": "cfbbdf5682cb435000a19fe7f3f66c3cc341ccc6",
        "code_license": "not declared in pinned repository",
        "kind": "probability",
        "checkpoint": "unibuild_dinov3_base_hrdpt.pth",
    },
    "sampolybuild": {
        "repository": "https://github.com/wchh-2000/SAMPolyBuild.git",
        "revision": "0edf90e3deb5170c141f396db0c77fa5c3295860",
        "code_license": "Apache-2.0",
        "kind": "instances",
        "checkpoint": "auto_whumix.pth",
    },
    "pix2poly": {
        "repository": "https://github.com/yeshwanth95/Pix2Poly.git",
        "revision": "4e4c00359b41f31fe80f7fbdab0fa50eb7a46ab8",
        "code_license": "MIT",
        "kind": "instances",
        "checkpoint": "operator-selected INRIA checkpoint",
    },
}


def upstream_identity(name, root, checkpoint, *, authorized=False):
    if name not in CATALOG or not authorized:
        raise RasterError(
            "Explicitly confirm authorization to use upstream code and weights."
        )
    root = Path(root).resolve()
    checkpoint = Path(checkpoint).resolve()

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()

    info = CATALOG[name]
    if git("rev-parse", "HEAD") != info["revision"] or git(
        "status", "--porcelain", "--untracked-files=all"
    ):
        raise RasterError(
            "Use the pinned, clean upstream checkout; store weights outside it."
        )
    if (
        not checkpoint.is_file()
        or not 0 < checkpoint.stat().st_size <= 8 * 1024**3
    ):
        raise RasterError(
            "Choose an existing authorized checkpoint under 8 GiB."
        )
    return {
        "name": name,
        "revision": info["revision"],
        "repository": info["repository"],
        "code_license": info["code_license"],
        "checkpoint_sha256": file_sha256(checkpoint),
    }


def source_rgb(path):
    with rasterio.open(path) as src:
        if min(src.shape) < 1 or max(src.shape) > 2048 or src.count < 3:
            raise RasterError(
                "External research supports bounded RGB chips up to 2048 pixels per axis."
            )
        data = src.read([1, 2, 3], masked=True)
        valid = ~np.ma.getmaskarray(data).any(0)
        if (
            not valid.any()
            or not np.isfinite(data.data[:, valid]).all()
            or np.any((data.data[:, valid] < 0) | (data.data[:, valid] > 255))
        ):
            raise RasterError(
                "External candidates require observed 0-255 RGB support."
            )
        if any(dtype != "uint8" for dtype in src.dtypes[:3]):
            raise RasterError(
                "External RGB chips must be uint8; no hidden quantization."
            )
        return np.moveaxis(np.where(valid[None], data.data, 0), 0, -1)


def windows(shape, size, stride):
    if not 1 <= stride <= size:
        raise ValueError("Invalid tile stride.")

    def starts(n):
        return sorted(
            set([*range(0, max(1, n - size + 1), stride), max(0, n - size)])
        )

    return [
        (y, x, min(size, shape[0] - y), min(size, shape[1] - x))
        for y in starts(shape[0])
        for x in starts(shape[1])
    ]


def coco_polygons(rows, image_id):
    """COCO rings are exterior parts, not holes. Never infer hole topology."""
    result = []
    if not isinstance(rows, list):
        raise RasterError("Expected a COCO prediction list.")
    for row in rows:
        if str(row.get("image_id")) != str(image_id):
            raise RasterError(
                "Prediction image identity does not match the source."
            )
        score = float(row.get("score", 1.0))
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise RasterError("Invalid instance score.")
        segments = row.get("segmentation")
        if not isinstance(segments, list):
            raise RasterError(
                "Expected polygon rings rather than compressed masks."
            )
        result.append({"rings": segments, "score": score})
    return result


def native_instances(records, shape, *, minimum_pixels=9, max_objects=20000):
    """Confidence-ordered nonoverlapping pixel ownership; report all conflicts.

    Keep the original polygon candidates as research evidence. Invalid geometry
    is counted and excluded rather than silently repaired.
    """
    h, w = shape
    if len(records) > max_objects:
        raise RasterError(
            "External instance count exceeds the explicit allowance."
        )
    canvas = box(0, 0, w, h)
    objects = []
    invalid = 0
    clipped = 0
    for i, r in enumerate(records):
        score = float(r.get("score", 1.0))
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise RasterError("Invalid instance score.")
        parts = []
        for ring in r["rings"]:
            points = np.asarray(ring, np.float64)
            if (
                points.size < 6
                or points.size % 2
                or not np.isfinite(points).all()
            ):
                invalid += 1
                continue
            poly = Polygon(points.reshape(-1, 2))
            if not poly.is_valid or poly.is_empty or poly.area <= 0:
                invalid += 1
                continue
            if not canvas.covers(poly):
                clipped += 1
            poly = poly.intersection(canvas)
            if not poly.is_empty and poly.area > 0:
                parts.append(poly)
        if parts:
            geom = unary_union(parts)
            if geom.is_valid and geom.area > 0:
                objects.append((score, i, geom))
    ids = np.zeros(shape, np.int32)
    overlap = 0
    discarded = 0
    accepted = []
    for score, i, geom in sorted(objects, key=lambda a: (-a[0], a[1])):
        x0, y0, x1, y1 = geom.bounds
        x0 = max(0, int(np.floor(x0)))
        y0 = max(0, int(np.floor(y0)))
        x1 = min(w, int(np.ceil(x1)))
        y1 = min(h, int(np.ceil(y1)))
        if x1 <= x0 or y1 <= y0:
            discarded += 1
            continue
        region = ids[y0:y1, x0:x1]
        support = rasterize(
            [(geom, 1)],
            out_shape=region.shape,
            transform=Affine.translation(x0, y0),
            dtype="uint8",
        ).astype(bool)
        overlap += int((support & (region > 0)).sum())
        owned = support & (region == 0)
        if int(owned.sum()) < minimum_pixels:
            discarded += 1
            continue
        region[owned] = len(accepted) + 1
        accepted.append(
            {"source_index": i, "score": score, "pixels": int(owned.sum())}
        )
    return ids, {
        "input_candidates": len(records),
        "accepted": len(accepted),
        "invalid_rings": invalid,
        "clipped_rings": clipped,
        "overlap_pixels_counted_with_multiplicity": overlap,
        "discarded_small_or_occluded": discarded,
        "instances": accepted,
    }


def polygon_fields(ids, valid):
    if ids.shape != valid.shape or np.any((ids > 0) & ~valid):
        raise RasterError("Instance predictions exceed valid support.")
    # Binary indicator is NOT a calibrated probability; consumers suppress
    # probability-calibration comparisons for these models.
    return {
        "probability": np.where(valid, ids > 0, -1).astype(np.float32),
        "valid": valid,
    }


def write_prediction(directory, source, name, payload, identity, settings):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    with rasterio.open(source) as src:
        shape = src.shape
        valid = (src.read_masks([1, 2, 3]) > 0).all(0)
    if not valid.any():
        raise RasterError("No observed external prediction pixels.")
    if name == "unibuild":
        p = np.asarray(payload, np.float32)
        if (
            p.shape != shape
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise RasterError("External probability raster is invalid.")
        path = directory / "probability.npy"
        np.save(path, np.where(valid, p, -1).astype(np.float32))
        diagnostic = None
    else:
        ids, diagnostic = native_instances(payload, shape)
        if not valid.all():
            diagnostic["invalid_source_pixels_removed"] = int(
                ((ids > 0) & ~valid).sum()
            )
            ids = np.where(valid, ids, 0).astype(np.int32)
        path = directory / "instances.npy"
        np.save(path, ids)
        (directory / "polygons.json").write_text(
            json.dumps(payload, allow_nan=False), encoding="utf-8"
        )
    manifest = {
        "model": identity,
        "settings": settings,
        "source_sha256": file_sha256(Path(source)),
        "shape": list(shape),
        "data": path.name,
        "data_sha256": file_sha256(path),
        "diagnostics": diagnostic,
        "polygon_sha256": file_sha256(directory / "polygons.json")
        if diagnostic is not None
        else None,
    }
    manifest["sha256"] = canonical_sha(manifest)
    (directory / "prediction.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest


def read_prediction(directory, source, name):
    directory = Path(directory)
    m = json.loads((directory / "prediction.json").read_text(encoding="utf-8"))
    expected = "probability.npy" if name == "unibuild" else "instances.npy"
    if (
        name not in CATALOG
        or m.get("model", {}).get("name") != name
        or m["model"].get("revision") != CATALOG[name]["revision"]
        or m.get("data") != expected
        or m.get("sha256")
        != canonical_sha({k: v for k, v in m.items() if k != "sha256"})
        or m.get("source_sha256") != file_sha256(Path(source))
        or m.get("data_sha256") != file_sha256(directory / expected)
    ):
        raise RasterError(
            "External prediction provenance or bytes do not match."
        )
    with rasterio.open(source) as src:
        shape = src.shape
        valid = (src.read_masks([1, 2, 3]) > 0).all(0)
    value = np.load(directory / expected, allow_pickle=False)
    if value.shape != shape or list(shape) != m["shape"] or not valid.any():
        raise RasterError(
            "External predictions require observed aligned native grids."
        )
    if name == "unibuild":
        if (
            value.dtype != np.float32
            or not np.isfinite(value).all()
            or np.any((value[valid] < 0) | (value[valid] > 1))
            or np.any(value[~valid] != -1)
        ):
            raise RasterError("Invalid probability artifact.")
        return {"probability": value, "valid": valid}, None, m
    if (
        value.dtype != np.int32
        or np.any(value < 0)
        or int(value.max()) > 20000
        or m.get("polygon_sha256") != file_sha256(directory / "polygons.json")
    ):
        raise RasterError("Invalid native instance artifact.")
    return polygon_fields(value, valid), value, m


def match_instances(a, b, *, minimum_iou=0.5):
    """Sparse exact native-pixel intersections and greedy one-to-one matches."""
    if a.shape != b.shape or a.ndim != 2 or np.any(a < 0) or np.any(b < 0):
        raise RasterError("Invalid instance matching grids.")
    aa = np.bincount(a.ravel())
    bb = np.bincount(b.ravel())
    shared = (a > 0) & (b > 0)
    pairs, counts = np.unique(
        np.stack([a[shared], b[shared]], axis=1), axis=0, return_counts=True
    )
    candidates = []
    for (i, j), count in zip(pairs, counts):
        i, j, count = int(i), int(j), int(count)
        iou = count / (int(aa[i]) + int(bb[j]) - count)
        if iou >= minimum_iou:
            candidates.append((iou, i, j))
    used_a = set()
    used_b = set()
    matches = []
    for iou, i, j in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matches.append({"primary": i, "secondary": j, "iou": iou})
    return matches


def supported_instances(ids, semantic, *, threshold=0.5):
    """Reject whole unsupported objects; never cut/merge otherwise accepted rings."""
    if ids.shape != semantic["valid"].shape:
        raise RasterError("Semantic and instance grids differ.")
    p = semantic["probability"]
    valid = semantic["valid"]
    if np.any((ids > 0) & ~valid):
        raise RasterError("Instance support exceeds semantic validity.")
    counts = np.bincount(ids.ravel())
    sums = np.bincount(
        ids.ravel(),
        weights=np.where(valid, p, 0.0).ravel(),
        minlength=len(counts),
    )
    keep = (counts > 0) & (sums / np.maximum(counts, 1) >= threshold)
    keep[0] = False
    return np.where(keep[ids], ids, 0).astype(np.int32)


def vector_consensus(
    primary, secondary, semantic, *, agreement=0.5, support=0.5
):
    """Keep matched primary shapes and strongly supported unmatched objects.

    Secondary instances cannot overwrite primary ownership. A conflicting
    unmatched secondary shape is rejected if more than 10% is already owned.
    """
    matches = match_instances(primary, secondary, minimum_iou=agreement)
    a = supported_instances(primary, semantic, threshold=support)
    b = supported_instances(secondary, semantic, threshold=support)
    confirmed = {m["primary"] for m in matches}
    used_secondary = {m["secondary"] for m in matches}
    result = np.where(
        np.isin(primary, list(confirmed)) | (a > 0), primary, 0
    ).astype(np.int32)
    next_id = int(result.max()) + 1
    added = 0
    conflict = 0
    # Scan bounding boxes once rather than dense passes per object.
    from scipy import ndimage as ndi

    for j, window in enumerate(ndi.find_objects(b), 1):
        if window is None or j in used_secondary:
            continue
        shape = b[window] == j
        region = result[window]
        collision = int((shape & (region > 0)).sum())
        if collision > 0.1 * int(shape.sum()):
            conflict += 1
            continue
        owned = shape & (region == 0)
        if int(owned.sum()) < 9:
            continue
        region[owned] = next_id
        next_id += 1
        added += 1
    return result, {
        "matched": len(matches),
        "added": added,
        "conflicting_secondary": conflict,
    }


def additive_instances(
    primary, secondary, semantic, *, support=0.65, minimum_pixels=9
):
    """Preserve every primary pixel/ID; admit only wholly disjoint secondary objects.

    A semantic support threshold is applied only to additions, never to the
    primary. No candidate is clipped into a misleading fragment.
    """
    if (
        primary.shape != secondary.shape
        or primary.shape != semantic["valid"].shape
        or primary.ndim != 2
        or np.any(primary < 0)
        or np.any(secondary < 0)
        or np.any(((primary > 0) | (secondary > 0)) & ~semantic["valid"])
    ):
        raise RasterError("Invalid additive instance supports.")
    from scipy import ndimage as ndi

    result = primary.copy().astype(np.int32)
    next_id = int(result.max()) + 1
    accepted = 0
    overlap = 0
    unsupported = 0
    small = 0
    eligible = supported_instances(secondary, semantic, threshold=support)
    for j, window in enumerate(ndi.find_objects(secondary), 1):
        if window is None:
            continue
        shape = secondary[window] == j
        region = result[window]
        if int(shape.sum()) < minimum_pixels:
            small += 1
            continue
        if np.any(shape & (region > 0)):
            overlap += 1
            continue
        if not np.all(eligible[window][shape] == j):
            unsupported += 1
            continue
        region[shape] = next_id
        next_id += 1
        accepted += 1
    return result, {
        "added": accepted,
        "overlap_rejected": overlap,
        "unsupported": unsupported,
        "small": small,
        "primary_preserved": bool(
            np.array_equal(result[primary > 0], primary[primary > 0])
        ),
    }


def corroborated_additions(
    primary,
    semantic_ids,
    secondary,
    semantic,
    *,
    agreement=0.6,
    support=0.7,
    minimum_pixels=9,
):
    """Admit secondary objects only with independent model-partition support.

    Preserve primary ownership. A corroborating semantic object must be
    disjoint from primary too, so a split of an existing building cannot be
    used as evidence for an addition. A strict IoU > .5 ensures one-to-one
    geometric corroboration for disjoint instance partitions. No probability
    calibration or statistical independence is implied by model agreement.
    """
    arrays = (primary, semantic_ids, secondary)
    valid = np.asarray(semantic["valid"])
    p = np.asarray(semantic["probability"])
    if (
        valid.dtype != np.bool_
        or valid.ndim != 2
        or p.shape != valid.shape
        or not np.isfinite(p).all()
        or np.any((p[valid] < 0) | (p[valid] > 1))
        or not 0.5 < agreement <= 1
        or not 0 <= support <= 1
        or type(minimum_pixels) is not int
        or minimum_pixels < 1
        or any(
            a.shape != valid.shape
            or a.dtype != np.int32
            or np.any(a < 0)
            or int(a.max(initial=0)) > 100000
            or np.any((a > 0) & ~valid)
            for a in arrays
        )
    ):
        raise RasterError("Invalid corroborated addition evidence.")
    # Matching uses only nonempty observed support, not confidence scores.
    matches = match_instances(secondary, semantic_ids, minimum_iou=agreement)
    touches_primary = np.unique(
        semantic_ids[(primary > 0) & (semantic_ids > 0)]
    )
    blocked = set(map(int, touches_primary))
    eligible = [m["primary"] for m in matches if m["secondary"] not in blocked]
    filtered = np.where(np.isin(secondary, eligible), secondary, 0).astype(
        np.int32
    )
    result, diag = additive_instances(
        primary,
        filtered,
        semantic,
        support=support,
        minimum_pixels=minimum_pixels,
    )
    diag.update(
        {
            "corroborated_matches": len(matches),
            "corroboration_touches_primary": len(matches) - len(eligible),
            "secondary_objects_without_corroboration": int(
                len(np.unique(secondary[secondary > 0]))
            )
            - len(matches),
            "agreement_iou": agreement,
            "semantic_support": support,
            "policy": "secondary_shape_with_disjoint_semantic_partition_corroboration",
            "qualified": False,
        }
    )
    return result, diag
