"""Incremental urban reconstruction: plan, eight-scene pilot, then full validation.

Raw tiles, stitched scenes, reconstruction and evaluation have separate content
identities. An interrupted run resumes verified work. No training/test labels
enter inference, routing, courtyard recovery or vector reconstruction.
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
import ast
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, load_dataset
from geospatial_vision.building_study_cache import read_sealed, sealed
from geospatial_vision.building_upgrade_cache import PredictionCache
from geospatial_vision.building_upgrade_inference import physical_plan, infer_tiled
from geospatial_vision.building_upgrade_geometry import reconstruct, risk_regions, checked, model_health, preserve_coverage
from tooling.building_urban_audit import ground_sampling
from tooling.building_external_study import read_bundle
from tooling.building_multiregion import reference_identity, find_weights, conda_command, MODELS

PILOT = (
    "residential-somerville",
    "dense-lowell-central",
    "industrial-devens",
    "hospital-longwood",
    "traditional-back-bay",
    "transport-logan",
    "sports-gillette",
    "background-worcester-park",
)
ROI_SCOPES = {
    "smoke": ("hospital-longwood",),
    "quick": (
        "hospital-longwood",
        "dense-lowell-central",
        "industrial-devens",
        "background-worcester-park",
    ),
}
INFERENCE_FILES = (
    "geospatial_vision/models/building_upgrade_inference.py",
    "geospatial_vision/datasets/building_upgrade_cache.py",
    "geospatial_vision/models/building_external.py",
    "geospatial_vision/inference/building_scale_adaptive.py",
    "geospatial_vision/reconstruction/building_stream_instances.py",
    "geospatial_vision/inference/building_stream.py",
    "geospatial_vision/inference/building_mosaic.py",
)
EVALUATION_FILES = (
    "geospatial_vision/inference/building_local_stream.py",
    "geospatial_vision/reconstruction/building_local_reconstruction.py",
    "geospatial_vision/reconstruction/building_object_competition.py",
    "geospatial_vision/pipelines/building_upgrade_geometry.py",
    "geospatial_vision/evaluation/building_upgrade_audit.py",
    "geospatial_vision/evaluation/building_risk_model.py",
    "geospatial_vision/pipelines/building_urban_fusion.py",
    "geospatial_vision/evaluation/building_urban_metrics.py",
    "geospatial_vision/reconstruction/building_geo_export.py",
    "geospatial_vision/reconstruction/building_outline.py",
    "geospatial_vision/reconstruction/building_urban_outline.py",
    "geospatial_vision/evaluation/building_identity_metrics.py",
    "geospatial_vision/evaluation/building_identity_risk.py",
    "geospatial_vision/evaluation/building_object_risk.py",
    "geospatial_vision/reconstruction/building_instances.py",
    "geospatial_vision/reconstruction/building_graph.py",
    "geospatial_vision/reconstruction/building_object_fusion.py",
    "tooling/building_extraction/building_object_refinement.py",
    "tooling/building_extraction/building_urban_study.py",
    "tooling/building_extraction/building_urban20_study.py",
)


def hashes(paths):
    return canonical_sha({p: file_sha256(ROOT / p) for p in paths})


def inference_driver_hash():
    """Changing report/export logic must not invalidate neural predictions."""
    names = {"source_image", "Producer"}
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    return canonical_sha(
        {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if getattr(node, "name", None) in names
        }
    )


def routing_hash():
    """Boundary/courtyard edits do not change the already selected risk ROIs."""
    files = {
        "geospatial_vision/pipelines/building_upgrade_geometry.py": {
            "checked",
            "risk_regions",
        },
        "geospatial_vision/pipelines/building_urban_fusion.py": {
            "local_iou",
            "region_box",
        },
    }
    material = {}
    for path, names in files.items():
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        material[path] = {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if getattr(node, "name", None) in names
        }
    material["learned_router"] = hashes(
        ("geospatial_vision/evaluation/building_risk_model.py",)
    )
    return canonical_sha(material)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_sealed(path) != value:
            raise ValueError("Immutable upgrade receipt differs: " + str(path))
        return
    with TemporaryDirectory(prefix=".receipt-", dir=path.parent) as temp:
        stage = Path(temp) / "receipt.json"
        stage.write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(path)


def select_samples(rows, scope):
    if scope == "full":
        return list(rows)
    # The source plan uses bare scene names; the frozen dataset and all
    # prediction bundles use massgis2025-prefixed sample IDs. Never rename
    # dataset rows or cached predictions to satisfy pilot selection.
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate validation sample IDs.")
    canonical = ["massgis2025-" + key for key in ROI_SCOPES.get(scope, PILOT)]
    if not set(canonical) <= set(by_id):
        missing = [key for key in canonical if key not in by_id]
        raise ValueError(
            "Pilot requires the frozen Urban48 scene IDs; missing: "
            + ", ".join(missing)
        )
    return [by_id[key] for key in canonical]


def source_image(row):
    path = row["paths"]["image"]
    if file_sha256(path) != row["image_sha256"]:
        raise ValueError("Inference image differs from frozen source.")
    with rasterio.open(path) as src:
        if (
            not src.crs
            or src.count != 3
            or any(t != "uint8" for t in src.dtypes)
        ):
            raise ValueError("Upgrade needs georeferenced uint8 RGB.")
        data = src.read([1, 2, 3], masked=True)
        valid = ~np.ma.getmaskarray(data).any(0)
        rgb = np.moveaxis(data.filled(0), 0, -1)
        gsd = ground_sampling(src)
    if None in gsd:
        raise ValueError(
            "Physical inference requires a known ground sampling distance."
        )
    return rgb, valid, gsd


def roi_window(shape, gsd, probability, valid, *, background=False):
    """Fixed ~120m observed crop, chosen without reference labels.

    Select from a fixed 3x3 lattice using semantic support only, or use
    the center on an intended background site. No truth-driven selection.
    """
    if (
        probability.shape != tuple(shape)
        or valid.shape != tuple(shape)
        or min(gsd) <= 0
    ):
        raise ValueError("Invalid ROI source fields.")
    h = min(shape[0], 512, max(1, int(120 / gsd[1])))
    w = min(shape[1], 512, max(1, int(120 / gsd[0])))
    ys = sorted({0, (shape[0] - h) // 2, shape[0] - h})
    xs = sorted({0, (shape[1] - w) // 2, shape[1] - w})
    options = [(y, x, h, w) for y in ys for x in xs]
    if background:
        options = [((shape[0] - h) // 2, (shape[1] - w) // 2, h, w)]

    def score(v):
        y, x, h, w = v
        observed = valid[y : y + h, x : x + w]
        positive = probability[y : y + h, x : x + w] >= 0.65
        return (
            float(observed.mean()) >= 0.95,
            float((positive & observed).mean()),
            float(observed.mean()),
        )

    chosen = max(options, key=score)
    if not valid[roi_slice(chosen)].any():
        raise ValueError("No observed pixels in diagnostic ROI.")
    return list(chosen)


def reference_roi(
    truth,
    eligible,
    gsd,
    *,
    courtyard=False,
    background=False,
    legacy_holes=False,
):
    """Select diagnostic coverage using labels, never model performance.

    This is deliberately reference-stratified development sampling, not a
    prospective accuracy benchmark. Count only complete observed objects.
    """
    from scipy import ndimage as ndi

    if (
        truth.shape != eligible.shape
        or eligible.dtype != np.bool_
        or min(gsd) <= 0
    ):
        raise ValueError("Invalid diagnostic reference inventory.")
    h = min(truth.shape[0], 512, max(1, int(120 / gsd[1])))
    w = min(truth.shape[1], 512, max(1, int(120 / gsd[0])))
    if background:
        y, x = (truth.shape[0] - h) // 2, (truth.shape[1] - w) // 2
        cut = roi_slice((y, x, h, w))
        if eligible[cut].mean() >= 0.95 and not np.any(
            truth[cut][eligible[cut]] > 0
        ):
            return [y, x, h, w], {
                "complete_core": 0,
                "complete_courtyards": 0,
                "background": True,
            }
        return None
    ids = np.where(eligible, truth, 0).astype(np.int32)
    excluded = set(
        np.unique(truth[~ndi.binary_erosion(eligible, border_value=0)])
    )
    counts = np.bincount(ids.ravel())
    boxes = []
    holes = []
    for j, box in enumerate(ndi.find_objects(ids), 1):
        if box is None or j in excluded or counts[j] * gsd[0] * gsd[1] < 15:
            continue
        y0, x0 = box[0].start, box[1].start
        y1, x1 = box[0].stop, box[1].stop
        if y1 - y0 >= h - 2 or x1 - x0 >= w - 2:
            continue
        obj = ids[box] == j
        from geospatial_vision.building_urban_fusion import hole_mask

        hole = (
            (ndi.binary_fill_holes(obj) & ~obj)
            if legacy_holes
            else hole_mask(obj)
        )
        boxes.append((y0, x0, y1, x1))
        holes.append(
            bool(
                hole.sum()
                >= (
                    1
                    if legacy_holes
                    else max(1, int(np.ceil(2.0 / (gsd[0] * gsd[1]))))
                )
                and eligible[box][hole].all()
                and not (ids[box][hole] > 0).any()
            )
        )
    if not boxes:
        return None
    boxes = np.asarray(boxes)
    holes = np.asarray(holes, bool)
    ymax, xmax = truth.shape[0] - h, truth.shape[1] - w
    positions = {
        (int(y), int(x))
        for y in np.linspace(0, ymax, 5)
        for x in np.linspace(0, xmax, 5)
    }
    positions.update(
        (
            int(np.clip((a + c - h) // 2, 0, ymax)),
            int(np.clip((b + d - w) // 2, 0, xmax)),
        )
        for a, b, c, d in boxes
    )
    best = None
    best_rank = None
    for y, x in sorted(positions):
        inside = (
            (boxes[:, 0] > y)
            & (boxes[:, 1] > x)
            & (boxes[:, 2] < y + h)
            & (boxes[:, 3] < x + w)
        )
        count = int(inside.sum())
        hole_count = int((inside & holes).sum())
        if hole_count < 1 if courtyard else count < 3:
            continue
        known = float(eligible[y : y + h, x : x + w].mean())
        if known < 0.95:
            continue
        rank = (
            (hole_count, count, known)
            if courtyard
            else (count, hole_count, known)
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = (
                [y, x, h, w],
                {
                    "complete_core": count,
                    "complete_courtyards": hole_count,
                    "background": False,
                },
            )
    if best is not None and courtyard and not legacy_holes:
        from geospatial_vision.building_urban_metrics import urban_score

        cut = roi_slice(best[0])
        audit = urban_score(
            np.zeros(truth[cut].shape, np.int32),
            truth[cut],
            eligible[cut],
            gsd,
            core_area_m2=15,
        )
        if not audit["courtyard_reference"]:
            return None
        best[1]["evaluation_courtyard_reference"] = audit["courtyard_reference"]
    return best


def reference_roi_for_row(
    row, gsd, valid, *, courtyard=False, background=False, legacy_holes=False
):
    with rasterio.open(row["paths"]["labels"]) as src:
        eligible = valid & (src.read_masks(1) > 0)
    with rasterio.open(row["paths"]["instances"]) as src:
        truth = src.read(1)
    return reference_roi(
        truth,
        eligible,
        gsd,
        courtyard=courtyard,
        background=background,
        legacy_holes=legacy_holes,
    )


def roi_slice(roi):
    y, x, h, w = roi
    return (slice(y, y + h), slice(x, x + w))


def raster_window(row):
    if "roi" not in row:
        return None
    y, x, h, w = row["roi"]
    return rasterio.windows.Window(x, y, w, h)


def selected_image(row):
    rgb, valid, gsd = source_image(row)
    if "roi" in row:
        cut = roi_slice(row["roi"])
        return rgb[cut], valid[cut], gsd
    return rgb, valid, gsd


def selected_fields(row, fields):
    if "roi" not in row:
        return fields
    cut = roi_slice(row["roi"])
    shape = fields["valid"].shape
    return {
        k: v[cut] if isinstance(v, np.ndarray) and v.shape[:2] == shape else v
        for k, v in fields.items()
    }


def selected_instances(row, ids):
    if "roi" not in row:
        return ids
    from skimage.measure import label
    # A clipped object can contain disconnected visible fragments. Relabel
    # these for candidate geometry only; reference IDs remain unchanged.
    return label(
        ids[roi_slice(row["roi"])], background=0, connectivity=1
    ).astype(np.int32)


def vector_source(row, rgb, valid, directory):
    if "roi" not in row:
        return row["paths"]["image"]
    path = directory / "roi-source.tif"
    with rasterio.open(row["paths"]["image"]) as src:
        profile = {
            "driver": "GTiff",
            "count": 3,
            "dtype": "uint8",
            "width": rgb.shape[1],
            "height": rgb.shape[0],
            "crs": src.crs,
            "transform": src.window_transform(raster_window(row)),
        }
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(np.moveaxis(rgb, -1, 0))
            dst.write_mask(valid.astype(np.uint8) * 255)
    return path


def plan(a):
    ds = load_dataset(a.dataset)
    if ds["definition"]["provenance"].get("development_only") is not True:
        raise ValueError("Urban upgrade is development only.")
    validation = [r for r in ds["samples"] if r["split"] == "validation"]
    selected = select_samples(validation, a.scope)
    profile = getattr(a, "roi_profile", "legacy")
    if profile != "legacy" and a.scope not in ROI_SCOPES:
        raise ValueError(
            "Reference-stratified ROI profiles are diagnostic only."
        )
    if profile in ("courtyard", "courtyard-legacy") and a.scope != "smoke":
        raise ValueError(
            "Use --scope smoke for the single courtyard diagnostic."
        )
    if profile == "complete":
        keys = (
            ("residential-somerville",)
            if a.scope == "smoke"
            else (
                "residential-somerville",
                "dense-lowell-central",
                "industrial-devens",
                "background-worcester-park",
            )
        )
        by_id = {r["id"]: r for r in validation}
        selected = [by_id["massgis2025-" + k] for k in keys]
    elif profile in ("courtyard", "courtyard-legacy"):
        selected = sorted(
            (r for r in validation if "background-" not in r["id"]),
            key=lambda r: r["id"],
        )
    originals = {n: reference_identity(a.study, n) for n in MODELS}
    models = {n: item[0] for n, item in originals.items()}
    # Reuse the already measured semantic model; no redundant neural run.
    _, uni, unibuild = read_bundle(a.results / "unibuild", ds, lazy=True)
    if uni["model"] != models["unibuild"]:
        raise ValueError("Semantic bundle differs from the pinned checkpoint.")
    layouts = []
    selected_rows = []
    scale_policy = getattr(a, "pix_scale_policy", "fixed")
    if (
        scale_policy in ("native", "adaptive")
        and getattr(a, "pix_detail_gsd", None) is not None
    ):
        raise ValueError(
            "Native scale policy and explicit Pix detail GSD are mutually exclusive."
        )
    if getattr(a, "pix_detail_gsd", None) is not None and (
        not np.isfinite(a.pix_detail_gsd) or a.pix_detail_gsd <= 0
    ):
        raise ValueError("Pix detail GSD must be positive and finite.")
    for row in selected:
        with rasterio.open(row["paths"]["image"]) as src:
            shape, gsd = src.shape, ground_sampling(src)
        # Coarse context must fit unusually long roofs rather than using one
        # fixed pixel field of view for homes and airport terminals alike.
        from scipy import ndimage as ndi

        fields = unibuild[row["id"]][0]
        inventory = None
        if a.scope in ROI_SCOPES:
            if profile == "legacy":
                roi = roi_window(
                    shape,
                    gsd,
                    fields["probability"],
                    fields["valid"],
                    background=row["id"].endswith("background-worcester-park"),
                )
            else:
                found = reference_roi_for_row(
                    row,
                    gsd,
                    fields["valid"],
                    courtyard=profile in ("courtyard", "courtyard-legacy"),
                    background="background-" in row["id"],
                    legacy_holes=profile != "courtyard",
                )
                if found is None:
                    if profile in ("courtyard", "courtyard-legacy"):
                        continue
                    raise ValueError(
                        "No sufficiently complete diagnostic ROI in "
                        + row["id"]
                    )
                roi, inventory = found
            row = {**row, "roi": roi}
            shape = tuple(row["roi"][2:])
            fields = selected_fields(row, fields)
        selected_rows.append(row)
        probability = fields["probability"]
        components, _ = ndi.label(probability >= 0.65)
        span = max(
            (
                max(
                    (w[0].stop - w[0].start) * gsd[1],
                    (w[1].stop - w[1].start) * gsd[0],
                )
                for w in ndi.find_objects(components)
                if w is not None
            ),
            default=0.0,
        )
        context_target = min(3.0, max(a.context_gsd, span / 180.0))
        detail_target = (
            float(np.sqrt(gsd[0] * gsd[1]))
            if scale_policy == "native"
            else (getattr(a, "pix_detail_gsd", None) or a.detail_gsd)
        )
        scale_info = None
        if scale_policy == "adaptive":
            from geospatial_vision.building_local_reconstruction import physical_scale_targets

            scale_info = physical_scale_targets(
                probability, fields["valid"], gsd, context_floor=a.context_gsd
            )
            detail_target, context_target = (
                scale_info["detail"],
                scale_info["context"],
            )
        layouts.append(
            {
                "id": row["id"],
                "region": row["region"],
                **(
                    {"scale_routing": scale_info}
                    if scale_info is not None
                    else {}
                ),
                **({"roi": row["roi"]} if "roi" in row else {}),
                **(
                    {"reference_inventory": inventory}
                    if inventory is not None
                    else {}
                ),
                "pix_detail": physical_plan(
                    shape, gsd, detail_target, size=224, stride=168
                ),
                "pix_context": physical_plan(
                    shape, gsd, context_target, size=224, stride=168
                ),
                "sam_detail": physical_plan(
                    shape,
                    gsd,
                    a.detail_gsd,
                    size=a.sam_tile,
                    stride=a.sam_tile * 3 // 4,
                ),
            }
        )
        if profile in ("courtyard", "courtyard-legacy"):
            break
    if not layouts:
        raise ValueError(
            "No suitable complete courtyard in the frozen validation scenes."
        )
    if a.scope in ROI_SCOPES:
        total = sum(
            r[k]["tiles"]
            for r in layouts
            for k in ("pix_detail", "pix_context", "sam_detail")
        )
        if total > (24 if a.scope == "smoke" else 96):
            raise ValueError(
                "Diagnostic ROI tile budget exceeded; use a coarser detail GSD."
            )
    configuration = {
        "detail_gsd_m": a.detail_gsd,
        "context_gsd_m": a.context_gsd,
        "sam_tile": a.sam_tile,
        "sam_max_instances": a.sam_max_instances,
        "sam_score_threshold": 0.1,
        "guided": a.guided,
        "second_pass": not a.no_second_pass and a.scope not in ROI_SCOPES,
        "risk_gsd_m": 0.20,
        "risk_max_regions": 8,
        "risk_pixel_fraction": 0.25,
    }
    if getattr(a, "pix_detail_gsd", None) is not None:
        if not np.isfinite(a.pix_detail_gsd) or a.pix_detail_gsd <= 0:
            raise ValueError("Pix detail GSD must be positive and finite.")
        configuration["pix_detail_gsd_m"] = a.pix_detail_gsd
    if profile != "legacy":
        configuration["roi_profile"] = (
            "courtyard" if profile == "courtyard-legacy" else profile
        )
    if scale_policy != "fixed":
        configuration["pix_scale_policy"] = scale_policy
    router = (
        read_sealed(a.router)
        if getattr(a, "router", None) is not None
        else None
    )
    if router is not None:
        from geospatial_vision.building_risk_model import validate_router

        validate_router(router)
    configuration["router_sha256"] = (
        router["sha256"] if router is not None else None
    )
    result = sealed(
        {
            "schema": "geofathom-urban-upgrade-1",
            "scope": a.scope,
            "dataset_fingerprint": ds["fingerprint"],
            "models": models,
            "pix_variant": originals["pix2poly"][1].get("pix_variant")
            or "inria",
            "router": router,
            "semantic_bundle_sha256": uni["sha256"],
            "settings": configuration,
            "samples": layouts,
            "qualification": "roi_diagnostic_only"
            if a.scope in ROI_SCOPES
            else "validation_only",
            "test_evaluated": False,
            "model_promoted": False,
        }
    )
    path = a.output / "plans" / (result["sha256"] + ".json")
    atomic_json(path, result)
    return ds, selected_rows, result, path


def inference_identity(p, name):
    # Fusion/evaluation files are deliberately absent from the raw model key.
    files = [
        "tooling/building_extraction/building_external_predict.py",
        "geospatial_vision/reconstruction/building_pix2poly.py",
    ]
    if name == "sampolybuild":
        files += ["tooling/building_extraction/building_sam_worker.py"]
    return {
        "name": name,
        "model": p["models"][name],
        "adapter_sha256": hashes(files),
        "driver_sha256": inference_driver_hash(),
        "pix_variant": p.get("pix_variant", "inria")
        if name == "pix2poly"
        else None,
        "encoder_cache": name == "pix2poly",
        "seed": 731,
        "max_instances": p["settings"]["sam_max_instances"]
        if name == "sampolybuild"
        else None,
        "score_threshold": 0.1 if name == "sampolybuild" else None,
        "checkpoint_loading": "weights_only",
    }


def scene_identity(row, p, name, tag, *, routing_sha=None):
    settings = p["settings"]
    target = (
        settings["context_gsd_m"]
        if tag == "context"
        else settings["detail_gsd_m"]
    )
    if tag == "context":
        item = next(
            (s for s in p.get("samples", []) if s["id"] == row.get("id")), None
        )
        if item is not None:
            target = item["pix_context"]["target_gsd_m"]
    if name == "pix2poly" and tag == "detail":
        target = settings.get("pix_detail_gsd_m", target)
        if settings.get("pix_scale_policy") in ("native", "adaptive"):
            target = next(
                item["pix_detail"]["target_gsd_m"]
                for item in p["samples"]
                if item["id"] == row["id"]
            )
    size = settings["sam_tile"] if name == "sampolybuild" else 224
    return {
        "schema": "building-upgraded-scene-1",
        "image_sha256": row["image_sha256"],
        **(
            {"roi": row["roi"], "roi_contract": "physical-diagnostic-v1"}
            if "roi" in row
            else {}
        ),
        "model": inference_identity(p, name),
        "target_gsd_m": target,
        "tile_size": size,
        "stride": size * 3 // 4,
        "inference_sha256": hashes(INFERENCE_FILES),
        "guided": settings["guided"],
        "driver_sha256": inference_driver_hash(),
        "guide_bundle": p["semantic_bundle_sha256"]
        if settings["guided"]
        else None,
        "routing_sha256": routing_sha,
    }


class Producer:
    """Lazy model initialization; a fully cached run never imports torch."""

    def __init__(self, a, p, name):
        self.a, self.p, self.name = a, p, name
        self.predict = None
        self.checkpoint = None
        self.peak_mib = 0.0

    def initialize(self):
        if self.checkpoint is not None:
            return
        import torch
        from tooling.building_external_predict import safe_load, pix2poly_loader
        from geospatial_vision.building_external import upstream_identity

        if not torch.cuda.is_available():
            raise ValueError("Missing CUDA in the selected model environment.")
        self.root = (self.a.data / "upstream" / MODELS[self.name][1]).resolve()
        self.checkpoint = find_weights(
            self.a.data, self.p["models"][self.name]["checkpoint_sha256"]
        )
        if (
            upstream_identity(
                self.name,
                self.root,
                self.checkpoint,
                authorized=self.a.authorized,
            )
            != self.p["models"][self.name]
        ):
            raise ValueError("Upstream or checkpoint changed.")
        safe_load(torch)
        torch.manual_seed(731)
        np.random.seed(731)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        if self.name == "pix2poly":
            old = Path.cwd()
            sys.path.insert(0, str(self.root))
            os.chdir(self.root)
            try:
                self.predict = pix2poly_loader(
                    self.checkpoint,
                    "cuda",
                    self.p.get("pix_variant", "inria"),
                    True,
                )
            finally:
                os.chdir(old)
                sys.path.remove(str(self.root))

    def __call__(self, patches):
        self.initialize()
        if self.name == "pix2poly":
            return [self.predict(patch) for patch in patches]
        from tooling.building_external_predict import isolated_sam_predict

        with TemporaryDirectory(
            prefix=".sam-tiles-", dir=self.a.output
        ) as temp:
            stage = Path(temp)
            rows = []
            for i, patch in enumerate(patches):
                path = stage / f"tile-{i:03d}.tif"
                # The official runner resizes every file to 1024 square.
                # Pad edge/ROI tiles instead, so that operation is an identity
                # and cannot silently shrink or stretch physical building scale.
                canvas = np.zeros((1024, 1024, 3), np.uint8)
                canvas[: patch.shape[0], : patch.shape[1]] = patch
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    width=1024,
                    height=1024,
                    count=3,
                    dtype="uint8",
                    transform=rasterio.Affine.translation(1, 1),
                ) as dst:
                    dst.write(np.moveaxis(canvas, -1, 0))
                rows.append(
                    {
                        "index": i,
                        "paths": {"image": str(path)},
                        "image_sha256": file_sha256(path),
                    }
                )
            predictions, peak = isolated_sam_predict(
                self.checkpoint,
                self.root,
                rows,
                stage,
                0.1,
                731,
                self.p["models"][self.name],
                max_instances=self.p["settings"]["sam_max_instances"],
            )
            self.peak_mib = max(self.peak_mib, peak)
            return [predictions[i] for i in range(len(patches))]


def verify_plan(a):
    p = read_sealed(a.plan)
    ds = load_dataset(a.dataset)
    if (
        ds["fingerprint"] != p["dataset_fingerprint"]
        or p["schema"] != "geofathom-urban-upgrade-1"
    ):
        raise ValueError("Upgrade plan or dataset differs.")
    rows = {r["id"]: r for r in ds["samples"] if r["split"] == "validation"}
    selected = []
    for item in p["samples"]:
        row = rows[item["id"]]
        if p["scope"] in ROI_SCOPES:
            y, x, h, w = item["roi"]
            with rasterio.open(row["paths"]["image"]) as src:
                if (
                    min(y, x) < 0
                    or min(h, w) < 1
                    or y + h > src.height
                    or x + w > src.width
                ):
                    raise ValueError("ROI lies outside frozen source.")
            row = {**row, "roi": item["roi"]}
        elif "roi" in item:
            raise ValueError("Full-scene plan cannot contain diagnostic crops.")
        selected.append(row)
    return ds, selected, p


def prediction_health(ids, probability, valid):
    """Image-only collapse diagnostics before committing to remaining scenes."""
    from scipy import ndimage as ndi

    foreground = valid & (probability >= 0.65)
    pieces, _ = ndi.label(foreground)
    sizes = np.bincount(pieces.ravel())
    semantic_objects = int((sizes[1:] >= 9).sum())
    predicted = len(np.unique(ids[ids > 0]))
    collapsed = predicted == 0 and foreground.sum() >= max(
        4096, 0.10 * int(valid.sum())
    )
    return {
        **model_health(ids, probability, valid),
        "predicted_instances": predicted,
        "semantic_components_ge9px": semantic_objects,
        "semantic_foreground_pixels": int(foreground.sum()),
        "empty_on_positive_scene": bool(collapsed),
        "very_low_instance_coverage": bool(
            semantic_objects >= 100 and predicted < semantic_objects * 0.02
        ),
        "reference_labels_used": False,
        "qualified": False,
    }


def infer(a):
    if not a.authorized:
        raise ValueError(
            "Explicit authorization is required for local model execution."
        )
    ds, rows, p = verify_plan(a)
    _, _, unibuild = read_bundle(a.results / "unibuild", ds, lazy=True)
    cache = PredictionCache(a.output / "cache" / "raw-tiles")
    scenes = PredictionCache(a.output / "cache" / "scenes")
    producer = Producer(a, p, a.model)
    tags = ("detail", "context") if a.model == "pix2poly" else ("detail",)
    for i, row in enumerate(rows):
        rgb = valid = gsd = semantic = None
        for tag in tags:
            key = scene_identity(row, p, a.model, tag)
            prior = scenes.get(key)
            if prior is not None:
                # Keep failed predictions as evidence; fusion can quarantine them.
                print(
                    f"{a.model} {i+1}/{len(rows)} {row['id']} {tag}: cached",
                    flush=True,
                )
                continue
            if rgb is None:
                rgb, valid, gsd = selected_image(row)
                semantic = selected_fields(row, unibuild[row["id"]][0])
                if not np.array_equal(semantic["valid"], valid):
                    raise ValueError(
                        "Semantic and source observed support differ."
                    )
            print(f"{a.model} {i+1}/{len(rows)} {row['id']} {tag}", flush=True)
            start = time.monotonic()
            ids, diagnostic = infer_tiled(
                rgb,
                valid,
                gsd,
                key["target_gsd_m"],
                producer,
                cache,
                key["model"],
                a.output,
                size=key["tile_size"],
                stride=key["stride"],
                batch_size=16 if a.model == "sampolybuild" else 1,
                semantic=semantic["probability"],
                guided=p["settings"]["guided"],
                progress=lambda d: print(json.dumps(d), flush=True),
            )
            diagnostic["seconds"] = time.monotonic() - start
            diagnostic["sam_peak_allocated_mib"] = (
                producer.peak_mib if a.model == "sampolybuild" else None
            )
            diagnostic["health"] = prediction_health(
                ids, semantic["probability"], valid
            )
            scenes.put(key, ids, diagnostic)
            if diagnostic["health"]["severe_flags"]:
                print(
                    "Model health warning: "
                    + ",".join(diagnostic["health"]["severe_flags"]),
                    flush=True,
                )


def load_scene(scenes, row, p, name, tag):
    found = scenes.get(scene_identity(row, p, name, tag))
    if found is None:
        raise ValueError(
            f"Missing upgraded {name} {tag} prediction for {row['id']}."
        )
    return found


def risk_identity(row, p):
    # Route changes invalidate only selected ROI work, never whole-scene tiles.
    return {
        "schema": "building-risk-pass-1",
        "image_sha256": row["image_sha256"],
        "pix": scene_identity(row, p, "pix2poly", "detail"),
        "sam": scene_identity(row, p, "sampolybuild", "detail"),
        "route_sha256": routing_hash(),
        "semantic": p["semantic_bundle_sha256"],
        "target": p["settings"]["risk_gsd_m"],
        "budget": p["settings"]["risk_pixel_fraction"],
        "maximum_regions": p["settings"]["risk_max_regions"],
        "router_sha256": p["settings"].get("router_sha256"),
    }


def infer_risk(a):
    if not a.authorized:
        raise ValueError(
            "Explicit authorization is required for the second pass."
        )
    ds, rows, p = verify_plan(a)
    if not p["settings"]["second_pass"]:
        return
    _, _, unibuild = read_bundle(a.results / "unibuild", ds, lazy=True)
    cache = PredictionCache(a.output / "cache" / "raw-tiles")
    scenes = PredictionCache(a.output / "cache" / "scenes")
    routed = PredictionCache(a.output / "cache" / "risk")
    producer = Producer(a, p, "sampolybuild")
    for row in rows:
        key = risk_identity(row, p)
        if routed.get(key) is not None:
            continue
        rgb, valid, gsd = selected_image(row)
        semantic = selected_fields(row, unibuild[row["id"]][0])
        pix = load_scene(scenes, row, p, "pix2poly", "detail")[0]
        sam = load_scene(scenes, row, p, "sampolybuild", "detail")[0]
        context = (
            load_scene(scenes, row, p, "pix2poly", "context")[0]
            if p.get("router")
            else np.zeros_like(pix)
        )
        route = risk_regions(
            pix,
            sam,
            semantic["probability"],
            valid,
            gsd,
            maximum_regions=p["settings"]["risk_max_regions"],
            pixel_budget=int(valid.size * p["settings"]["risk_pixel_fraction"]),
            router=p.get("router"),
            others=(pix, sam, context, np.zeros_like(pix), np.zeros_like(pix)),
        )
        result = np.zeros(valid.shape, np.int32)
        next_id = 1
        measurements = []
        for item in route["regions"]:
            from scipy import ndimage as ndi

            y, x, h, w = item["window"]
            print(f"Risk ROI {row['id']}: {item['window']}", flush=True)
            ids, diagnostic = infer_tiled(
                rgb[y : y + h, x : x + w],
                valid[y : y + h, x : x + w],
                gsd,
                p["settings"]["risk_gsd_m"],
                producer,
                cache,
                inference_identity(p, "sampolybuild"),
                a.output,
                size=p["settings"]["sam_tile"],
                stride=p["settings"]["sam_tile"] * 3 // 4,
                batch_size=16,
            )
            view = result[y : y + h, x : x + w]
            observed = valid[y : y + h, x : x + w]
            crop_edge = observed & ~ndi.binary_erosion(observed, border_value=0)
            cut = set(map(int, np.unique(ids[crop_edge])))
            rejected_edge = 0
            for j in np.unique(ids[ids > 0]):
                mask = ids == j
                # Reject overlapping proposals whole; do not manufacture shards.
                if int(j) in cut:
                    rejected_edge += 1
                elif not np.any(view[mask]):
                    view[mask] = next_id
                    next_id += 1
            diagnostic["roi_edge_or_unknown_rejected"] = rejected_edge
            measurements.append(diagnostic)
        routed.put(
            key,
            result,
            {"route": route, "inference": measurements, "qualified": False},
        )


def evaluate(a, ds, rows, p):
    from tooling.building_object_refinement import counts
    from tooling.building_urban_study import summarize_urban, macro
    from tooling.building_urban20_study import compare
    from geospatial_vision.building_external import vector_consensus
    from geospatial_vision.building_urban_metrics import urban_score
    from geospatial_vision.building_upgrade_geometry import selective_geometry
    from geospatial_vision.building_upgrade_audit import alignment_diagnostic
    from geospatial_vision.building_identity_risk import identity_examples, FEATURES
    from geospatial_vision.building_object_risk import structural_calibration
    from geospatial_vision.building_geo_export import export_footprints
    from geospatial_vision.building_instances import separate_components
    from geospatial_vision.building_scale_adaptive import fuse_scales
    from geospatial_vision.building_urban_fusion import recover_coverage
    from geospatial_vision.building_object_competition import compete, refine_objects
    from geospatial_vision.building_local_reconstruction import local_reconstruct, optimize_local_geometry

    models, readers = {}, {}
    for name in MODELS:
        _, receipt, reader = read_bundle(a.results / name, ds, lazy=True)
        models[name], readers[name] = receipt["sha256"], reader
    alternatives = [
        read_sealed(path) for path in getattr(a, "alternate_plan", [])
    ]
    for alt in alternatives:
        if (
            alt["dataset_fingerprint"] != p["dataset_fingerprint"]
            or alt["models"] != p["models"]
            or alt["semantic_bundle_sha256"] != p["semantic_bundle_sha256"]
            or [(x["id"], x.get("roi")) for x in alt["samples"]]
            != [(x["id"], x.get("roi")) for x in p["samples"]]
        ):
            raise ValueError(
                "Alternate scale plan must match frozen source, ROI and model identities."
            )
    if len(alternatives) > 3 or len(
        {alt["sha256"] for alt in alternatives}
    ) != len(alternatives):
        raise ValueError("At most three distinct alternate scale plans.")
    core = ds["definition"]["provenance"]["core_area_m2"]
    identity = sealed(
        {
            "plan_sha256": p["sha256"],
            "original_bundles": models,
            "inference_sha256": hashes(INFERENCE_FILES),
            "evaluation_sha256": hashes(
                (
                    *EVALUATION_FILES,
                    "tooling/building_extraction/building_urban_upgrade.py",
                )
            ),
            "sample_ids": [r["id"] for r in rows],
            "core_area_m2": core,
            "vectors": a.vectors,
            "test_evaluated": False,
            "alternate_plans": [alt["sha256"] for alt in alternatives],
        }
    )
    out = a.output / "evaluations" / identity["sha256"]
    atomic_json(out / "plan.json", identity)
    if (out / "report.json").exists():
        report = read_sealed(out / "report.json")
        if report["evaluation_sha256"] != identity["sha256"]:
            raise ValueError("Completed upgrade evaluation identity differs.")
        print(
            json.dumps({"report": str(out / "report.json"), "reused": True}),
            flush=True,
        )
        return report
    scenes = PredictionCache(a.output / "cache" / "scenes")
    routed = PredictionCache(a.output / "cache" / "risk")
    work = PredictionCache(out / "samples")
    names = (
        "current",
        "coverage_only",
        "tiled_pix",
        "tiled_sam",
        "tiled_context",
        "multiscale",
        "reconstructed",
        "risk_refined",
        "guarded",
        "object_competition",
        "object_boundary",
        "object_courtyard",
        "local_reconstruction",
        "local_boundary",
        "local_courtyard",
    )
    records = {name: [] for name in names}
    risk_examples, audits, diagnostics, timings = [], [], [], []
    for index, row in enumerate(rows):
        receipt_key = {"evaluation": identity["sha256"], "sample_id": row["id"]}
        saved = work.get(receipt_key)
        if saved is not None:
            payload = saved[1]
        else:
            start = time.monotonic()
            rgb, valid, gsd = selected_image(row)
            fields = selected_fields(row, readers["unibuild"][row["id"]][0])
            pix_original = selected_instances(
                row, readers["pix2poly"][row["id"]][1]
            )
            sam_original = selected_instances(
                row, readers["sampolybuild"][row["id"]][1]
            )
            pix, pd = load_scene(scenes, row, p, "pix2poly", "detail")
            sam, sd = load_scene(scenes, row, p, "sampolybuild", "detail")
            context, cd = load_scene(scenes, row, p, "pix2poly", "context")
            for source in (pix, sam, context):
                checked(source, fields["probability"], valid, gsd)
            compute = {}

            def timed(name, operation):
                began = time.monotonic()
                value = operation()
                compute[name] = time.monotonic() - began
                return value

            current = timed(
                "current",
                lambda: vector_consensus(sam_original, pix_original, fields)[0],
            )
            began = time.monotonic()
            fast = separate_components(
                valid & (fields["probability"] >= 0.5),
                np.maximum(fields["probability"], 0),
                seed_distance=6,
                graph=True,
            ).astype(np.int32)
            fast_seconds = time.monotonic() - began
            coverage = timed(
                "coverage_only",
                lambda: recover_coverage(current, fast, fields, gsd)[0],
            )
            compute["coverage_only"] += compute["current"] + fast_seconds
            multiscale = timed(
                "multiscale", lambda: fuse_scales(pix, context, fields)[0]
            )
            rebuilt, diagnostic = timed(
                "reconstructed",
                lambda: reconstruct(
                    pix, sam, context, fields, rgb, gsd, router=p.get("router")
                ),
            )
            compute["reconstructed"] += compute["multiscale"]
            risk_final = rebuilt
            began = time.monotonic()
            if p["settings"]["second_pass"]:
                extra = routed.get(risk_identity(row, p))
                if extra is None:
                    raise ValueError(
                        "Missing risk second pass; run infer-risk first."
                    )
                risk_final, rdiag = selective_geometry(
                    rebuilt, extra[0], fast, fields, gsd, mode="split"
                )
                from geospatial_vision.building_upgrade_geometry import add_supported, recover_courtyards

                risk_final, adiag = add_supported(
                    risk_final, extra[0], fields["probability"], valid, gsd
                )
                risk_final, hdiag = recover_courtyards(
                    risk_final,
                    fields["probability"],
                    valid,
                    rgb,
                    gsd,
                    evidence=(extra[0], sam, context),
                )
                diagnostic["second_pass"] = {
                    "geometry": rdiag,
                    "additions": adiag,
                    "courtyards": hdiag,
                    "routing": extra[1],
                }
            compute["risk_refined"] = (
                compute["reconstructed"] + time.monotonic() - began
            )
            risk_final, risk_guard = preserve_coverage(
                rebuilt, risk_final, fields["probability"], valid
            )
            guarded, baseline_guard = preserve_coverage(
                coverage, risk_final, fields["probability"], valid
            )
            diagnostic["risk_guard"] = risk_guard
            diagnostic["baseline_guard"] = baseline_guard
            diagnostic["model_health"] = {
                n: model_health(ids, fields["probability"], valid)
                for n, ids in (
                    ("pix", pix),
                    ("sam", sam),
                    ("context", context),
                    ("legacy_coverage", coverage),
                )
            }
            views = {
                "pix_detail": ("pix", pix),
                "pix_context": ("pix", context),
                "pix_original": ("pix", pix_original),
                "sam_detail": ("sam", sam),
                "sam_original": ("sam", sam_original),
                "semantic": ("semantic", fast),
            }
            # Reuse other measured resolutions without multiplying a model's vote.
            scale_views = {
                "pix_detail": scene_identity(row, p, "pix2poly", "detail")[
                    "target_gsd_m"
                ],
                "pix_context": scene_identity(row, p, "pix2poly", "context")[
                    "target_gsd_m"
                ],
                "sam_detail": p["settings"]["detail_gsd_m"],
            }
            for i, alt in enumerate(alternatives):
                other = load_scene(scenes, row, alt, "pix2poly", "detail")[0]
                views[f"pix_alt_{i}"] = ("pix", other)
                scale_views[f"pix_alt_{i}"] = scene_identity(
                    row, alt, "pix2poly", "detail"
                )["target_gsd_m"]
            if p["settings"]["second_pass"]:
                views["sam_risk"] = ("sam", extra[0])
            objects, object_diag = timed(
                "object_competition",
                lambda: compete(coverage, views, fields, rgb, gsd),
            )
            boundary, court, refine_diag = timed(
                "object_courtyard",
                lambda: refine_objects(objects, views, fields, rgb, gsd),
            )
            compute["object_courtyard"] += compute["object_competition"]
            # Combined boundary/courtyard wall time is recorded together, not fabricated for the boundary ablation.
            diagnostic["object_refinement_seconds_combined"] = (
                compute["object_courtyard"] - compute["object_competition"]
            )
            diagnostic["object_competition"] = object_diag
            diagnostic["object_refinement"] = refine_diag
            local, local_diag = timed(
                "local_reconstruction",
                lambda: local_reconstruct(
                    objects, views, fields, rgb, gsd, view_scales=scale_views
                ),
            )
            local_boundary, local_court, local_refine = timed(
                "local_courtyard",
                lambda: optimize_local_geometry(local, views, fields, rgb, gsd),
            )
            compute["local_courtyard"] += (
                compute["local_reconstruction"] + compute["object_competition"]
            )
            compute["local_reconstruction"] += compute["object_competition"]
            diagnostic["local_reconstruction"] = local_diag
            diagnostic["local_refinement"] = local_refine
            diagnostic["local_geometry_seconds_combined"] = (
                compute["local_courtyard"] - compute["local_reconstruction"]
            )
            candidates = dict(
                zip(
                    names,
                    (
                        current,
                        coverage,
                        pix,
                        sam,
                        context,
                        multiscale,
                        rebuilt,
                        risk_final,
                        guarded,
                        objects,
                        boundary,
                        court,
                        local,
                        local_boundary,
                        local_court,
                    ),
                )
            )
            with rasterio.open(row["paths"]["labels"]) as src:
                eligible = valid & (
                    src.read_masks(1, window=raster_window(row)) > 0
                )
            with rasterio.open(row["paths"]["instances"]) as src:
                truth = src.read(1, window=raster_window(row))
            scores = {}
            for name, ids in candidates.items():
                scores[name] = {
                    "sample_id": row["id"],
                    "region": row["region"],
                    "group": row["group"],
                    "metrics": counts(ids, truth, eligible, gsd),
                    "urban": {
                        key: urban_score(
                            ids,
                            truth,
                            eligible,
                            gsd,
                            threshold=t,
                            complete_only=c,
                            core_area_m2=core,
                        )
                        for key, t, c in (
                            ("complete50", 0.5, True),
                            ("complete75", 0.75, True),
                            ("visible50", 0.5, False),
                            ("visible75", 0.75, False),
                        )
                    },
                    "postprocess_seconds": compute.get(name, 0.0),
                }
            examples = identity_examples(
                risk_final,
                truth,
                fields["probability"],
                valid,
                eligible,
                gsd,
                (pix, sam, context, rebuilt, multiscale),
            )
            examples = [
                {**e, "split": "validation", "group": row["region"]}
                for e in examples
            ]
            from geospatial_vision.building_risk_model import descriptors
            from geospatial_vision.building_identity_metrics import identity_score

            desc = descriptors(
                pix,
                fields["probability"],
                valid,
                gsd,
                (pix, sam, context, np.zeros_like(pix), np.zeros_like(pix)),
            )
            positive = identity_score(
                pix,
                truth,
                eligible,
                0.75,
                minimum_pixels=9,
                return_matches=True,
            )["matched_prediction_ids"]
            values = np.unique(np.where(eligible, pix, 0))
            offset = int(values[0] != 0)
            correct = {int(values[i - offset]) for i in positive}
            training = [
                {
                    **r,
                    "correct75": int(r["instance_id"] in correct),
                    "split": "validation",
                    "group": row["region"],
                    "sample_id": row["id"],
                }
                for r in desc
                if (pix == r["instance_id"]).sum() >= 9
                and eligible[pix == r["instance_id"]].mean() >= 0.95
            ]
            if a.vectors:
                dest = out / "vectors" / f"sample-{index:04d}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(
                    prefix=".vectors-", dir=dest.parent
                ) as temp:
                    stage = Path(temp) / "result"
                    stage.mkdir()
                    diagnostic["vector_export"] = export_footprints(
                        stage,
                        court,
                        valid,
                        vector_source(row, rgb, valid, Path(temp)),
                        probability=fields["probability"],
                        outline_mode="orthogonal",
                    )
                    local_stage = stage / "local-courtyard"
                    local_stage.mkdir()
                    diagnostic["local_vector_export"] = export_footprints(
                        local_stage,
                        local_court,
                        valid,
                        vector_source(row, rgb, valid, Path(temp)),
                        probability=fields["probability"],
                        outline_mode="orthogonal",
                    )
                    if dest.exists():
                        # A vector export completed before a sample checkpoint.
                        import shutil

                        shutil.rmtree(dest)
                    stage.replace(dest)
            from geospatial_vision.building_identity_metrics import reference_integrity

            source_receipt = (
                a.dataset.parent
                / "sites"
                / row["id"].removeprefix("massgis2025-")
                / "receipt.json"
            )
            source_audit = (
                read_sealed(source_receipt)["stats"]
                if source_receipt.is_file()
                else {}
            )
            payload = {
                "records": scores,
                "risk": examples,
                "router_training": training,
                "diagnostics": diagnostic,
                "audit": {
                    "sample_id": row["id"],
                    **alignment_diagnostic(fast, truth, eligible, gsd),
                    "reference_integrity": reference_integrity(truth, eligible),
                    "reference_source_dates": source_audit.get("source_dates"),
                    "reference_source_types": source_audit.get("source_types"),
                },
                "inference": {"pix": pd, "sam": sd, "context": cd},
                "evaluation_seconds": time.monotonic() - start,
            }
            work.put(receipt_key, court, payload)
        for name, record in payload["records"].items():
            records[name].append(record)
        risk_examples.extend(payload["risk"])
        diagnostics.append({"sample_id": row["id"], **payload["diagnostics"]})
        audits.append(payload["audit"])
        timings.append(
            {
                "sample_id": row["id"],
                "inference": payload["inference"],
                "evaluation_seconds": payload["evaluation_seconds"],
            }
        )
        print(
            f"Upgrade evaluation {index+1}/{len(rows)}: {row['id']}", flush=True
        )
    candidates = {}
    for name, rr in records.items():
        regions = {
            g: summarize_urban([r for r in rr if r["region"] == g])
            for g in sorted({r["region"] for r in rr})
        }
        candidates[name] = {
            "all": summarize_urban(rr),
            "regions": regions,
            "macro": macro(regions),
        }
    screens = {
        name: compare(candidates[name], candidates["coverage_only"])
        for name in (
            "multiscale",
            "reconstructed",
            "risk_refined",
            "guarded",
            "object_competition",
            "object_boundary",
            "object_courtyard",
            "local_reconstruction",
            "local_boundary",
            "local_courtyard",
        )
    }
    if p["scope"] in ROI_SCOPES:
        # Local, image-selected crops cannot pass full-scene development gates.
        for screen in screens.values():
            screen["development_screen_passed"] = False
            screen["scope"] = "roi_diagnostic_only"
    report = sealed(
        {
            "evaluation_sha256": identity["sha256"],
            "plan_sha256": p["sha256"],
            "dataset_fingerprint": ds["fingerprint"],
            "models": p["models"],
            "source_images": {r["id"]: r["image_sha256"] for r in rows},
            "scope": p["scope"],
            "samples": len(rows),
            "core_area_m2": core,
            "qualification": p["qualification"],
            "test_evaluated": False,
            "model_promoted": False,
            **(
                {
                    "roi_windows": {r["id"]: r["roi"] for r in rows},
                    "roi_profile": p["settings"].get("roi_profile", "legacy"),
                    "roi_reference_inventory": {
                        r["id"]: r.get("reference_inventory")
                        for r in p["samples"]
                    },
                }
                if p["scope"] in ROI_SCOPES
                else {}
            ),
            "candidates": candidates,
            "screens_vs_coverage_only": screens,
            "alternate_plans": [alt["sha256"] for alt in alternatives],
            "export_candidate": "object_courtyard",
            "additional_export_candidate": "local_courtyard",
            "risk": {
                k: structural_calibration(
                    risk_examples, k, feature_names=FEATURES
                )
                for k in ("correct", "correct75")
            },
            "reference_alignment": audits,
            "reconstruction": diagnostics,
            "runtime": timings,
            "limitations": [
                "Pilot results cannot establish full-scene or independent generalization.",
                "MassGIS references have mixed vintages; alignment diagnostics do not prove label errors.",
                "Risk priorities are uncalibrated; no objects are deleted by a confidence cutoff.",
                "Resampling cannot invent fine detail; effective GSD and clipping are recorded.",
            ],
        }
    )
    atomic_json(out / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(out / "report.json"),
                "scope": p["scope"],
                "screens": screens,
                "qualified": False,
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def main(a):
    if a.action in ("infer", "infer-risk"):
        if a.plan is None:
            raise ValueError("Worker requires --plan.")
        return infer(a) if a.action == "infer" else infer_risk(a)
    if a.action == "evaluate" and a.plan is not None:
        ds, rows, p = verify_plan(a)
        path = a.plan
    else:
        ds, rows, p, path = plan(a)
    scenes = PredictionCache(a.output / "cache" / "scenes")
    cached = {
        name: sum(
            scenes.get(scene_identity(row, p, name, tag)) is not None
            for row in rows
            for tag in (
                ("detail", "context") if name == "pix2poly" else ("detail",)
            )
        )
        for name in ("pix2poly", "sampolybuild")
    }
    print(
        json.dumps(
            {
                "plan": str(path),
                "scope": p["scope"],
                "samples": len(rows),
                "regions": dict(Counter(r["region"] for r in rows)),
                "tiles": {
                    k: sum(r[k]["tiles"] for r in p["samples"])
                    for k in ("pix_detail", "pix_context", "sam_detail")
                },
                "cached_scene_passes": cached,
                "second_pass_pixel_fraction": p["settings"][
                    "risk_pixel_fraction"
                ],
                "qualified": False,
            },
            indent=2,
        ),
        flush=True,
    )
    if a.action == "plan":
        return
    if a.action == "all":
        if not a.authorized:
            raise ValueError(
                "Explicit authorization is required for model execution."
            )
        for name in ("pix2poly", "sampolybuild"):
            arguments = [
                str(Path(__file__).resolve()),
                "infer",
                "--plan",
                str(path),
                "--model",
                name,
                "--dataset",
                str(a.dataset),
                "--results",
                str(a.results),
                "--study",
                str(a.study),
                "--data",
                str(a.data),
                "--output",
                str(a.output),
                "--authorized",
            ]
            subprocess.run(
                conda_command(MODELS[name][2], arguments), cwd=ROOT, check=True
            )
        if p["settings"]["second_pass"]:
            arguments[1] = "infer-risk"
            subprocess.run(
                conda_command(MODELS["sampolybuild"][2], arguments),
                cwd=ROOT,
                check=True,
            )
    return evaluate(a, ds, rows, p)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "all", "evaluate", "infer", "infer-risk")
    )
    p.add_argument(
        "--scope", choices=("smoke", "quick", "pilot", "full"), default="pilot"
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/building-urban48-development/dataset.json",
    )
    p.add_argument(
        "--results", type=Path, default=ROOT / "data/building-urban48-results"
    )
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument(
        "--output", type=Path, default=ROOT / "data/building-urban48-upgrade"
    )
    p.add_argument("--detail-gsd", type=float, default=0.30)
    p.add_argument(
        "--roi-profile",
        choices=("legacy", "complete", "courtyard", "courtyard-legacy"),
        default="legacy",
        help="Reference-stratified diagnostics only; legacy preserves existing crop cache.",
    )
    p.add_argument(
        "--pix-scale-policy",
        choices=("fixed", "native", "adaptive"),
        default="fixed",
        help="Use native source GSD for Pix detail, with adaptive coarse context.",
    )
    p.add_argument(
        "--alternate-plan",
        type=Path,
        action="append",
        default=[],
        help="Reuse Pix detail from a matching cached plan (maximum three).",
    )
    p.add_argument(
        "--pix-detail-gsd",
        type=float,
        help="Change only Pix detail GSD for controlled ablation; SAM and context caches remain valid.",
    )
    p.add_argument("--context-gsd", type=float, default=0.60)
    p.add_argument("--sam-tile", type=int, choices=(512, 1024), default=1024)
    p.add_argument("--sam-max-instances", type=int, default=512)
    p.add_argument("--guided", action="store_true")
    p.add_argument("--no-second-pass", action="store_true")
    p.add_argument("--vectors", action="store_true")
    p.add_argument("--authorized", action="store_true")
    p.add_argument("--plan", type=Path)
    p.add_argument(
        "--router", type=Path, help="Sealed development-trained failure router."
    )
    p.add_argument(
        "--model", choices=("pix2poly", "sampolybuild"), default="pix2poly"
    )
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    args.alternate_plan = [p.resolve() for p in args.alternate_plan]
    for key in (
        "dataset",
        "results",
        "study",
        "data",
        "output",
        "plan",
        "router",
    ):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    if not 100 <= args.sam_max_instances <= 1000:
        raise ValueError("SAM tile capacity must be between 100 and 1000.")
    main(args)
