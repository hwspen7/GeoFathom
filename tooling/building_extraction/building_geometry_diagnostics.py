"""Matched native reconstruction diagnostics and reproducible vector artifacts."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import Polygon, box, mapping
from shapely.affinity import affine_transform
from rasterio.warp import transform_geom
from tooling import building_urban_upgrade as u
from geospatial_vision.building_candidate_pool import mask, window, clip_candidate, oracle, features
from geospatial_vision.building_accuracy import reference_trace, grid_contract, registration_audit
from geospatial_vision.building_vector_reconstruction import polygon_of
from geospatial_vision.building_dataset import canonical_sha
from geospatial_vision.building_study_cache import sealed


def suite_rows(a, ds, p, old):
    """Frozen pilot sites and image-only ROI selection. Old raw ROI kept separate.

    Parent plan's model identities and full original prediction bundle are
    reused. No reference-driven choice of sites, windows or parameters.
    """
    _, receipt, reader = u.read_bundle(a.results / "unibuild", ds, lazy=True)
    if receipt["sha256"] != p["semantic_bundle_sha256"]:
        raise ValueError("Semantic bundle differs.")
    by_id = {r["id"]: r for r in ds["samples"] if r["split"] == "validation"}
    out = list(old)
    used = {r["id"] for r in old}
    for site in u.PILOT:
        key = "massgis2025-" + site
        if key in used:
            continue
        row = by_id[key]
        fields = reader[key][0]
        with rasterio.open(row["paths"]["image"]) as src:
            gsd = u.ground_sampling(src)
            roi = u.roi_window(
                src.shape,
                gsd,
                fields["probability"],
                fields["valid"],
                background=site.startswith("background-"),
            )
        out.append({**row, "roi": roi, "resolved_only": True})
    return out


def diagnose(
    base,
    reconstructed,
    joint,
    pool,
    predictions,
    truth,
    eligible,
    valid,
    core,
    gsd,
    area,
):
    clipped = []
    index_map = {}
    for i, c in enumerate(pool):
        alt = clip_candidate(c, core, valid)
        if alt is not None:
            index_map[i] = len(clipped)
            clipped.append(alt)
    variants = {}
    for name, limit in (
        ("old", len(base)),
        ("vector", len(base) + len(reconstructed)),
        ("joint", len(pool)),
    ):
        sub = [clipped[j] for i, j in index_map.items() if i < limit]
        variants[name], _ = oracle(sub, truth, eligible, gsd, core_area_m2=area)
    for threshold, old in variants["old"]["thresholds"].items():
        if (
            variants["joint"]["thresholds"][threshold]["matched"]
            < old["matched"]
        ):
            raise ValueError("Additive oracle regression.")
    traces = {}
    for name in (
        "identity_selector_only",
        "native_vector_reconstruction",
        "joint_identity_reconstruction",
    ):
        _, info = predictions[name]
        selected = [
            {"candidate_index": index_map[i]}
            for i in info["selected_indices"]
            if i in index_map
        ]
        dispositions = [
            {
                **d,
                "candidate_index": index_map[d["candidate_index"]],
                "blocking_candidates": [
                    index_map[j]
                    for j in d["blocking_candidates"]
                    if j in index_map
                ],
            }
            for d in info["dispositions"]
            if d["candidate_index"] in index_map
        ]
        limit = {
            "identity_selector_only": len(base),
            "native_vector_reconstruction": len(base) + len(reconstructed),
            "joint_identity_reconstruction": len(pool),
        }[name]
        sub = [clipped[j] for i, j in index_map.items() if i < limit]
        traces[name] = reference_trace(
            sub,
            truth,
            eligible,
            gsd,
            {"selected": selected, "dispositions": dispositions},
            minimum_area=area,
        )
    return {
        "oracles": variants,
        "per_reference": traces,
        "reference_used_only_after_prediction": True,
    }


def export_vectors(output, row, extent, core, pool, prediction, valid):
    """Keep continuous fitted rings when they reproduce the chosen native mask.

    Export WGS84 geometry for interoperability and retain the native pixel
    geometry separately. Never claim fractional coordinates are survey accuracy.
    """
    pred, info = prediction
    cy, cx, h, w = core
    ey, ex = extent[:2]
    cut = pred[cy : cy + h, cx : cx + w]
    features = []
    counts = {
        "continuous": 0,
        "native_polygon": 0,
        "skipped_empty": 0,
        "invalid_vector": 0,
    }
    with rasterio.open(row["paths"]["image"]) as src:
        transform = src.transform * Affine.translation(ex + cx, ey + cy)
        crs = src.crs
    for j, i in enumerate(info["selected_indices"], 1):
        m = (cut == j) & valid
        if not m.any():
            counts["skipped_empty"] += 1
            continue
        c = pool[i]
        rings = c.get("metadata", {}).get("rings_xy")
        poly = None
        if rings:
            p = Polygon(rings[0], rings[1:])
            p = affine_transform(
                p.intersection(box(cx, cy, cx + w, cy + h)),
                [1, 0, 0, 1, -cx, -cy],
            )
            if (
                p.is_valid
                and not p.is_empty
                and np.array_equal(
                    rasterize(
                        [(mapping(p), 1)], out_shape=m.shape, dtype="uint8"
                    ).astype(bool),
                    m,
                )
            ):
                poly = p
                counts["continuous"] += 1
        if poly is None:
            from rasterio.features import shapes
            from shapely.geometry import shape, MultiPolygon

            parts = [
                shape(g)
                for g, n in shapes(m.astype(np.uint8), mask=m, connectivity=4)
                if n == 1
            ]
            poly = parts[0] if len(parts) == 1 else MultiPolygon(parts)
            if not poly.is_valid:
                counts["invalid_vector"] += 1
                continue
            counts["native_polygon"] += 1
        world = affine_transform(
            poly,
            [
                transform.a,
                transform.b,
                transform.d,
                transform.e,
                transform.c,
                transform.f,
            ],
        )
        geo = transform_geom(crs, "EPSG:4326", mapping(world))
        features.append(
            {
                "type": "Feature",
                "geometry": geo,
                "properties": {
                    "instance": j,
                    "source": c["source"],
                    "candidate_index": i,
                    "native_pixel_geometry": mapping(poly),
                },
            }
        )
    identity = {
        "sample": row["id"],
        "source": row["image_sha256"],
        "extent": extent,
        "core": core,
        "features": features,
        "counts": counts,
    }
    # JSON receipt, with GeoJSON FeatureCollection inside, makes native
    # geometry and original source identity auditable together.
    report = sealed(
        {
            "schema": "native-vector-reconstruction-1",
            **identity,
            "geojson": {"type": "FeatureCollection", "features": features},
            "native_grid_transform": list(transform)[:6],
            "native_crs": str(crs),
            "qualified": False,
        }
    )
    # Canonical JSON converts Shapely coordinate tuples to arrays before
    # comparing immutable receipts on repeated runs.
    report = sealed(
        json.loads(
            json.dumps(
                {k: v for k, v in report.items() if k != "sha256"},
                allow_nan=False,
            )
        )
    )
    path = Path(output) / "native-vectors" / report["sha256"] / "vectors.json"
    u.atomic_json(path, report)
    return {
        "path": str(path),
        "sha256": report["sha256"],
        "counts": counts,
        "all_nonempty_instances_exported": counts["invalid_vector"] == 0,
    }


def alignment_template(row, extent, core):
    return {
        "schema": "native-reference-control-template-1",
        "sample": row["id"],
        "image_sha256": row["image_sha256"],
        "labels_sha256": row["labels_sha256"],
        "instances_sha256": row.get("instances_sha256"),
        "extent": extent,
        "core": core,
        "reviewer": "",
        "imagery_acquisition": "",
        "reference_acquisition": "",
        "evidence": "",
        "ties": [],
        "independent_alignment_verified": False,
    }


def reference_audit(output, row, extent, core, truth, eligible, views):
    """Separate numerical grid consistency and physical provenance."""
    from imagery.store import file_sha256
    from PIL import Image

    with (
        rasterio.open(row["paths"]["image"]) as src,
        rasterio.open(row["paths"]["labels"]) as lab,
        rasterio.open(row["paths"]["instances"]) as inst,
    ):
        roi = row["roi"]
        grid = grid_contract(src, lab, inst, roi)
        transform = src.transform * Affine.translation(roi[1], roi[0])
        relative = registration_audit(
            views, truth, eligible, transform, src.crs, radius=12
        )
        rgb = np.moveaxis(
            src.read([1, 2, 3], window=u.raster_window(row)), 0, -1
        )
    from geospatial_vision.building_object_competition import instance_edges

    overlay = rgb.copy()
    overlay[instance_edges(np.where(eligible, truth, 0))] = [255, 80, 30]
    pred = views[-1][1]
    overlay[instance_edges(pred) & eligible] = [40, 230, 255]
    template = alignment_template(row, extent, core)
    identity = canonical_sha(
        {"template": template, "predicted": canonical_sha(pred.tolist())}
    )
    path = Path(output) / "reference-controls" / identity
    path.mkdir(parents=True, exist_ok=True)
    template_path = path / "template.json"
    if not template_path.exists():
        template_path.write_text(
            json.dumps(template, indent=2), encoding="utf-8"
        )
    Image.fromarray(rgb).save(path / "rgb.png")
    Image.fromarray(overlay).save(path / "overlay.png")
    return {
        "grid": grid,
        "relative_alignment": relative,
        "physical_alignment_verified": False,
        "reference_adjusted": False,
        "control_template": str(template_path),
        "artifacts": {
            "rgb": file_sha256(path / "rgb.png"),
            "overlay": file_sha256(path / "overlay.png"),
        },
    }


def quality_rows(
    pool, uni, lora, rgb, valid, core, truth, eligible, gsd, area, row
):
    """Use complete in-core candidates only; full-halo features at inference."""
    q = np.where(
        valid, 0.8 * np.maximum(uni, 0) + 0.2 * np.maximum(lora, 0), 0.0
    )
    x = features(pool, q, valid, rgb, gsd)
    cut = np.unique(
        truth[eligible & ~ndi.binary_erosion(eligible, border_value=0)]
    )
    cy, cx, h, w = core
    usable = []
    indices = []
    for i, c in enumerate(pool):
        y, z, ch, cw = c["box"]
        if y <= cy or z <= cx or y + ch >= cy + h or z + cw >= cx + w:
            continue
        m = mask(c)
        ww = (slice(y - cy, y - cy + ch), slice(z - cx, z - cx + cw))
        if (
            m.sum() < 9
            or not eligible[ww][m].all()
            or np.isin(truth[ww][m], cut[cut > 0]).any()
        ):
            continue
        alt = clip_candidate(c, core, eligible)
        if alt is not None:
            usable.append(alt)
            indices.append(i)
    _, best = oracle(usable, truth, eligible, gsd, core_area_m2=area)
    return [
        {
            "sample_id": row["id"],
            "region": row["region"],
            "split": "validation",
            "features": x[i].tolist(),
            "correct75": int(b >= 0.75),
        }
        for i, b in zip(indices, best)
    ]
