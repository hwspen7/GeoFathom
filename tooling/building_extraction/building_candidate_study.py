"""Explicit raw candidate capture + offline ceiling diagnosis on frozen Urban48 plans."""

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
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import rasterio
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tooling import building_urban_upgrade as u
from geospatial_vision.building_candidate_pool import (
    candidate,
    mask,
    from_ids,
    oracle,
    features,
    select_candidates,
    records_to_candidates,
    clip_candidate,
    validate_pool,
    window,
)
from geospatial_vision.building_candidate_quality import fit_quality
from geospatial_vision.building_study_cache import sealed, read_sealed
from geospatial_vision.building_upgrade_cache import PredictionCache
from geospatial_vision.building_scale_adaptive import resize_observed
from geospatial_vision.building_external import windows
from geospatial_vision.building_dataset import canonical_sha
from imagery.store import file_sha256

RAW_FILES = (
    "tooling/building_extraction/building_raw_candidate_adapter.py",
    "tooling/building_extraction/building_raw_sam_worker.py",
    "tooling/building_extraction/building_external_predict.py",
    "geospatial_vision/reconstruction/building_pix2poly.py",
    "geospatial_vision/inference/building_scale_adaptive.py",
)
EVAL_FILES = (
    "geospatial_vision/evaluation/building_accuracy.py",
    "geospatial_vision/models/building_candidate_pool.py",
    "geospatial_vision/evaluation/building_candidate_quality.py",
    "geospatial_vision/evaluation/building_upgrade_audit.py",
    "geospatial_vision/evaluation/building_urban_metrics.py",
    "tooling/building_extraction/building_candidate_study.py",
)


def raw_adapter_hash():
    # Geometry/evaluation edits do not invalidate raw neural capture.
    sources = {
        "tooling/building_extraction/building_candidate_study.py": {
            "context",
            "capture",
            "sam_batch",
        },
        "geospatial_vision/models/building_candidate_pool.py": {
            "encode_mask",
            "decode_mask",
            "candidate",
            "records_to_candidates",
            "mask",
            "window",
        },
    }
    material = {}
    for path, names in sources.items():
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        material[path] = {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if getattr(node, "name", None) in names
        }
    return canonical_sha({"files": u.hashes(RAW_FILES), "functions": material})


def context(row, halo):
    rgb, valid, gsd = u.source_image(row)
    y, x, h, w = row.get("roi", [0, 0, *valid.shape])
    yy = max(0, y - halo)
    xx = max(0, x - halo)
    ey = min(valid.shape[0], y + h + halo)
    ex = min(valid.shape[1], x + w + halo)
    if (ey - yy) * (ex - xx) > 1_048_576:
        raise ValueError(
            "Raw study currently requires a bounded diagnostic ROI."
        )
    return (
        rgb[yy:ey, xx:ex],
        valid[yy:ey, xx:ex],
        gsd,
        [yy, xx, ey - yy, ex - xx],
        [y - yy, x - xx, h, w],
    )


def jobs(a, rows, p):
    for row in rows:
        rgb, v, gsd, extent, core = context(row, a.halo)
        passes = [
            ("pix2poly", "detail"),
            ("pix2poly", "context"),
            ("sampolybuild", "detail"),
        ]
        if getattr(a, "small_pass", False):
            passes.append(("pix2poly", "small"))
        for name, tag in passes:
            key = u.scene_identity(
                row, p, name, "detail" if tag == "small" else tag
            )
            target = (
                max(0.20, float(np.sqrt(gsd[0] * gsd[1])) / 2.0)
                if tag == "small"
                else key["target_gsd_m"]
            )
            layout = u.physical_plan(
                v.shape,
                gsd,
                target,
                size=key["tile_size"],
                stride=key["stride"],
            )
            identity = {
                "schema": "raw-candidate-pool-1",
                "source": row["image_sha256"],
                "extent": extent,
                "layout": layout,
                "model": key["model"],
                "adapter": raw_adapter_hash(),
                "tag": tag,
            }
            yield row, name, tag, identity, rgb, v, core


def raw_path(a, key):
    return a.output / "candidate-pools" / canonical_sha(key) / "pool.json"


def capture(a, rows, p):
    if not a.authorized:
        raise ValueError("Explicit authorization required.")
    jobs_list = list(jobs(a, rows, p))
    if (
        sum(key["layout"]["tiles"] for _, _, _, key, *_ in jobs_list)
        > a.max_tiles
    ):
        raise ValueError("Raw capture exceeds explicit tile budget.")
    import torch
    from tooling.building_raw_candidate_adapter import raw_pix_loader, safe_load
    from geospatial_vision.building_external import upstream_identity

    if not torch.cuda.is_available():
        raise ValueError("CUDA required.")
    name = a.model
    root = (a.data / "upstream" / u.MODELS[name][1]).resolve()
    checkpoint = u.find_weights(a.data, p["models"][name]["checkpoint_sha256"])
    if (
        upstream_identity(name, root, checkpoint, authorized=True)
        != p["models"][name]
    ):
        raise ValueError("Pinned model identity differs.")
    safe_load(torch)
    torch.manual_seed(731)
    np.random.seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    predict = None
    tile_root = a.output / "raw-candidate-tiles"
    for row, model, tag, key, rgb, v, core in jobs_list:
        if model != name:
            continue
        path = raw_path(a, key)
        if path.exists():
            old = read_sealed(path)
            if old["identity"] != key:
                raise ValueError("Raw pool identity differs.")
            continue
        layout = key["layout"]
        shape = tuple(layout["shape"])
        image, support = resize_observed(rgb, v, shape)
        tiles = windows(shape, layout["tile_size"], layout["stride"])
        pool = []
        counts = []
        new_tiles = 0
        pending = []

        def flush():
            nonlocal predict, new_tiles
            if not pending:
                return
            if name == "pix2poly":
                if predict is None:
                    old = Path.cwd()
                    sys.path.insert(0, str(root))
                    os.chdir(root)
                    try:
                        predict = raw_pix_loader(
                            checkpoint,
                            "cuda",
                            p.get("pix_variant", "inria"),
                            True,
                        )
                    finally:
                        os.chdir(old)
                        sys.path.remove(str(root))
                values = [predict(item[1]) for item in pending]
            else:
                values = sam_batch(
                    a, p, root, checkpoint, [item[1] for item in pending]
                )
            if len(values) != len(pending):
                raise ValueError("Incomplete raw candidate batch.")
            for (tilekey, patch), records in zip(pending, values):
                u.atomic_json(
                    tile_root / canonical_sha(tilekey) / "records.json",
                    sealed({"identity": tilekey, "records": records}),
                )
                new_tiles += 1
            pending.clear()

        tilekeys = {}
        for y, x, h, w in tiles:
            patch = image[y : y + h, x : x + w]
            if not support[y : y + h, x : x + w].any():
                continue
            import hashlib

            tilekey = {
                "schema": "raw-candidate-tile-1",
                "model": key["model"],
                "adapter": key["adapter"],
                "rgb_sha256": hashlib.sha256(
                    np.ascontiguousarray(patch).tobytes()
                ).hexdigest(),
                "shape": [h, w],
            }
            tilekeys[(y, x)] = tilekey
            receipt = tile_root / canonical_sha(tilekey) / "records.json"
            if not receipt.exists():
                pending.append((tilekey, patch.copy()))
                if len(pending) >= (8 if name == "sampolybuild" else 1):
                    flush()
        flush()
        # Native-grid mapping of each mask independently (not a winning ID raster).
        iy = np.minimum(
            shape[0] - 1,
            ((np.arange(v.shape[0]) + 0.5) * shape[0] / v.shape[0]).astype(int),
        )
        ix = np.minimum(
            shape[1] - 1,
            ((np.arange(v.shape[1]) + 0.5) * shape[1] / v.shape[1]).astype(int),
        )
        for y, x, h, w in tiles:
            tilekey = tilekeys.get((y, x))
            if tilekey is None:
                continue
            receipt = read_sealed(
                tile_root / canonical_sha(tilekey) / "records.json"
            )
            if receipt["identity"] != tilekey:
                raise ValueError("Raw tile receipt differs.")
            records = receipt["records"]
            local, diag = records_to_candidates(
                records,
                (h, w),
                family="pix" if name == "pix2poly" else "sam",
                source=name + "-" + tag,
                offset=(y, x),
            )
            counts.append(diag)
            for c in local:
                cy, cx, ch, cw = c["box"]
                ys = np.flatnonzero((iy >= cy) & (iy < cy + ch))
                xs = np.flatnonzero((ix >= cx) & (ix < cx + cw))
                if not len(ys) or not len(xs):
                    continue
                m = (
                    mask(c)[np.ix_(iy[ys] - cy, ix[xs] - cx)]
                    & v[np.ix_(ys, xs)]
                )
                new = candidate(
                    m,
                    offset=(int(ys[0]), int(xs[0])),
                    family=c["family"],
                    source=c["source"],
                    representation=c["representation"],
                    score=c["native_score"],
                    metadata={
                        **c["metadata"],
                        "tile": [y, x, h, w],
                        "target_gsd_m": layout["target_gsd_m"],
                    },
                )
                if new:
                    pool.append(new)
        validate_pool(pool, v.shape)
        u.atomic_json(
            path,
            sealed(
                {
                    "identity": key,
                    "candidates": pool,
                    "tiles": counts,
                    "new_tiles": new_tiles,
                    "core": core,
                    "qualified": False,
                }
            ),
        )
        print(
            json.dumps(
                {
                    "pool": str(path),
                    "candidates": len(pool),
                    "new_tiles": new_tiles,
                }
            ),
            flush=True,
        )


def sam_batch(a, p, root, checkpoint, patches):
    with TemporaryDirectory(prefix=".raw-sam-", dir=a.output) as tmp:
        stage = Path(tmp)
        rows = []
        for i, patch in enumerate(patches):
            path = stage / f"tile-{i:03d}.tif"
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
        job = {
            "rows": rows,
            "seed": 731,
            "score_threshold": 0.1,
            "model": p["models"]["sampolybuild"],
            "inference_policy": {
                "name": "urban-tiled-v1",
                "max_instances": p["settings"]["sam_max_instances"],
            },
        }
        job["sha256"] = canonical_sha(job)
        req = stage / "request.json"
        res = stage / "response.json"
        req.write_text(json.dumps(job), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                str(
                    ROOT
                    / "tooling/building_extraction/building_raw_sam_worker.py"
                ),
                "--request",
                str(req),
                "--response",
                str(res),
                "--upstream",
                str(root),
                "--checkpoint",
                str(checkpoint),
                "--authorized",
            ],
            cwd=root,
            check=True,
        )
        value = read_sealed(res)
        if value["request_sha256"] != job["sha256"] or set(
            value["predictions"]
        ) != {str(i) for i in range(len(rows))}:
            raise ValueError("Raw SAM response mismatch.")
        return [value["predictions"][str(i)] for i in range(len(rows))]


def evaluate(a, ds, rows, p, *, raw=False):
    from tooling.building_object_refinement import counts
    from geospatial_vision.building_urban_metrics import urban_score
    from geospatial_vision.building_upgrade_audit import alignment_diagnostic
    from geospatial_vision.building_instances import separate_components
    from geospatial_vision.building_external import vector_consensus
    from geospatial_vision.building_urban_fusion import recover_coverage

    readers = {}
    for name in u.MODELS:
        _, receipt, reader = u.read_bundle(a.results / name, ds, lazy=True)
        if receipt["model"] != p["models"][name]:
            raise ValueError("Legacy bundle differs from frozen model.")
        if (
            name == "unibuild"
            and receipt["sha256"] != p["semantic_bundle_sha256"]
        ):
            raise ValueError("Semantic receipt differs.")
        readers[name] = reader
    cache = PredictionCache(a.output / "cache" / "scenes")
    quality = read_sealed(a.quality) if a.quality else None
    if quality is not None and quality.get("dataset") != ds["fingerprint"]:
        raise ValueError("Quality learner dataset identity differs.")
    if quality is not None and any(
        row["region"] in quality["regions"] for row in rows
    ):
        raise ValueError(
            "Learned quality evaluation requires regions not used in its fit."
        )
    accuracy = getattr(a, "accuracy", False)
    result = []
    training = []
    raw_jobs = {}
    if raw:
        for row, name, tag, key, _, _, core in jobs(a, rows, p):
            raw_jobs.setdefault(row["id"], []).append((key, core))
    for row in rows:
        rgb, v, gsd = u.selected_image(row)
        fields = u.selected_fields(row, readers["unibuild"][row["id"]][0])
        q = fields["probability"]
        if not np.array_equal(v, fields["valid"]):
            raise ValueError("Source validity differs.")
        pix0 = u.selected_instances(row, readers["pix2poly"][row["id"]][1])
        sam0 = u.selected_instances(row, readers["sampolybuild"][row["id"]][1])
        fast = separate_components(
            v & (q >= 0.5), np.maximum(q, 0), seed_distance=6, graph=True
        ).astype(np.int32)
        base = recover_coverage(
            vector_consensus(sam0, pix0, fields)[0], fast, fields, gsd
        )[0]
        views = [
            ("pix", "original_pix", pix0),
            ("sam", "original_sam", sam0),
            ("semantic", "unibuild", fast),
            ("baseline", "coverage", base),
        ]
        for model, tag, family in (
            ("pix2poly", "detail", "pix"),
            ("pix2poly", "context", "pix"),
            ("sampolybuild", "detail", "sam"),
        ):
            ids, _ = u.load_scene(cache, row, p, model, tag)
            views.append((family, model + "-" + tag, ids))
        old_pool = [
            c
            for family, name, ids in views
            for c in from_ids(ids, family, name)
        ]
        pool = list(old_pool)
        raw_receipts = []
        halo_pool = []
        selection_context = None
        if raw:
            for key, core in raw_jobs[row["id"]]:
                receipt = read_sealed(raw_path(a, key))
                if receipt["identity"] != key:
                    raise ValueError("Raw scene mismatch.")
                raw_receipts.append(receipt["sha256"])
                halo_pool.extend(receipt["candidates"])
                selection_context = (key["extent"], core)
                # Keep all halo candidates, then clip ONLY for scoring/selection
                # on the original frozen ROI. Full masks remain in the pool receipt.
                for c in receipt["candidates"]:
                    clipped = clip_candidate(c, core, v)
                    if clipped:
                        pool.append(clipped)
        x = features(pool, q, v, rgb, gsd)
        ids, selection = select_candidates(
            pool, x, v, quality=quality, trace=accuracy
        )
        halo_ids = None
        halo_selection = None
        expanded_ids = None
        expanded_selection = None
        expanded_pool = None
        expansion = None
        if raw:
            extent, core = selection_context
            rgb_h, v_h, gsd_h, actual, actual_core = context(row, a.halo)
            if extent != actual or core != actual_core:
                raise ValueError("Halo extent differs.")
            fields_h = u.selected_fields(
                {**row, "roi": extent}, readers["unibuild"][row["id"]][0]
            )
            if not np.array_equal(v_h, fields_h["valid"]):
                raise ValueError("Halo validity differs.")
            # Score and resolve conflicts before clipping to the diagnostic ROI.
            # Legacy cropped objects are intentionally excluded here; their full
            # source versions and the semantic partition are available instead.
            for family, model in (("pix", "pix2poly"), ("sam", "sampolybuild")):
                whole = u.selected_instances(
                    {**row, "roi": extent}, readers[model][row["id"]][1]
                )
                halo_pool.extend(
                    from_ids(whole, family, "halo_original_" + family)
                )
            fast_h = separate_components(
                v_h & (fields_h["probability"] >= 0.5),
                np.maximum(fields_h["probability"], 0),
                seed_distance=6,
                graph=True,
            ).astype(np.int32)
            halo_pool.extend(from_ids(fast_h, "semantic", "halo_semantic"))
            hx = features(halo_pool, fields_h["probability"], v_h, rgb_h, gsd_h)
            whole, halo_selection = select_candidates(
                halo_pool, hx, v_h, quality=quality, trace=accuracy
            )
            halo_ids = u.selected_instances({"roi": core}, whole)
            if accuracy:
                from geospatial_vision.building_accuracy import expand_candidates

                generated, expansion = expand_candidates(
                    halo_pool, fields_h["probability"], v_h, rgb_h, gsd_h
                )
                combined = halo_pool + generated
                ex = features(
                    combined, fields_h["probability"], v_h, rgb_h, gsd_h
                )
                pred, expanded_selection = select_candidates(
                    combined, ex, v_h, quality=quality, trace=True
                )
                expanded_ids = u.selected_instances({"roi": core}, pred)
                expanded_pool = []
                index_map = {}
                for i, c in enumerate(combined):
                    clipped = clip_candidate(c, core, v)
                    if clipped:
                        index_map[i] = len(expanded_pool)
                        expanded_pool.append(clipped)

                def remap(items):
                    return [
                        {
                            **d,
                            "candidate_index": index_map[d["candidate_index"]],
                            **(
                                {
                                    "blocking_candidates": [
                                        index_map[j]
                                        for j in d.get(
                                            "blocking_candidates", []
                                        )
                                        if j in index_map
                                    ]
                                }
                                if "blocking_candidates" in d
                                else {}
                            ),
                        }
                        for d in items
                        if d["candidate_index"] in index_map
                    ]

                expanded_selection = {
                    **expanded_selection,
                    "selected": remap(expanded_selection["selected"]),
                    "dispositions": remap(expanded_selection["dispositions"]),
                }
        with rasterio.open(row["paths"]["labels"]) as src:
            eligible = v & (src.read_masks(1, window=u.raster_window(row)) > 0)
        with rasterio.open(row["paths"]["instances"]) as src:
            truth = src.read(1, window=u.raster_window(row))
        core_area = ds["definition"]["provenance"]["core_area_m2"]
        before, _ = oracle(
            old_pool, truth, eligible, gsd, core_area_m2=core_area
        )
        after, best = oracle(pool, truth, eligible, gsd, core_area_m2=core_area)
        audit = alignment_diagnostic(fast, truth, eligible, gsd)
        source_receipt = (
            a.dataset.parent
            / "sites"
            / row["id"].removeprefix("massgis2025-")
            / "receipt.json"
        )
        stats = (
            read_sealed(source_receipt)["stats"]
            if source_receipt.exists()
            else {}
        )
        from geospatial_vision.building_identity_metrics import reference_integrity

        audit["reference_integrity"] = reference_integrity(truth, eligible)
        audit["model_alignment"] = {
            name: alignment_diagnostic(pred, truth, eligible, gsd)
            for _, name, pred in views
        }
        audit["source_dates"] = stats.get("source_dates")
        audit["source_types"] = stats.get("source_types")
        audit["manual_temporal_and_footprint_review_required"] = True
        accuracy_details = None
        if accuracy:
            from geospatial_vision.building_accuracy import grid_contract, registration_audit, reference_trace

            with (
                rasterio.open(row["paths"]["image"]) as image,
                rasterio.open(row["paths"]["labels"]) as labels,
                rasterio.open(row["paths"]["instances"]) as instances,
            ):
                roi = row.get("roi", [0, 0, *v.shape])
                grid = grid_contract(image, labels, instances, roi)
                transform = image.transform * rasterio.Affine.translation(
                    roi[1], roi[0]
                )
                alignment = registration_audit(
                    [(name, pred) for _, name, pred in views],
                    truth,
                    eligible,
                    transform,
                    image.crs,
                )
            accuracy_details = {
                "grid": grid,
                "registration": alignment,
                "candidate_trace": reference_trace(
                    pool,
                    truth,
                    eligible,
                    gsd,
                    selection,
                    minimum_area=core_area,
                ),
            }
            if expanded_pool is not None:
                ex_oracle, _ = oracle(
                    expanded_pool, truth, eligible, gsd, core_area_m2=core_area
                )
                accuracy_details.update(
                    {
                        "expanded_oracle": ex_oracle,
                        "expansion": expansion,
                        "expanded_trace": reference_trace(
                            expanded_pool,
                            truth,
                            eligible,
                            gsd,
                            expanded_selection,
                            minimum_area=core_area,
                        ),
                    }
                )
        scores = {}
        evaluation_views = [
            ("coverage_only", base),
            ("candidate_selection", ids),
        ]
        if halo_ids is not None:
            evaluation_views.append(("halo_candidate_selection", halo_ids))
        if expanded_ids is not None:
            evaluation_views.append(("expanded_halo_selection", expanded_ids))
        for name, pred in evaluation_views:
            scores[name] = {
                "metrics": counts(pred, truth, eligible, gsd),
                "complete75": urban_score(
                    pred, truth, eligible, gsd, core_area_m2=core_area
                ),
                "complete50": urban_score(
                    pred,
                    truth,
                    eligible,
                    gsd,
                    threshold=0.5,
                    core_area_m2=core_area,
                ),
            }
        cut_ids = np.unique(
            truth[eligible & ~ndi.binary_erosion(eligible, border_value=0)]
        )
        cut_ids = cut_ids[cut_ids > 0]
        for i, c in enumerate(pool):
            w = window(c)
            m = mask(c)
            if (
                x[i, 9]
                or m.sum() < 9
                or not eligible[w][m].all()
                or np.isin(truth[w][m], cut_ids).any()
            ):
                continue
            training.append(
                {
                    "sample_id": row["id"],
                    "region": row["region"],
                    "split": row["split"],
                    "features": x[i].tolist(),
                    "correct75": int(best[i] >= 0.75),
                }
            )
        by_source = {}
        for source in sorted({c["source"] for c in pool}):
            source_pool = [c for c in pool if c["source"] == source]
            d, _ = oracle(
                source_pool, truth, eligible, gsd, core_area_m2=core_area
            )
            by_source[source] = d["thresholds"]
        raw_only = None
        if raw:
            raw_only, _ = oracle(
                pool[len(old_pool) :],
                truth,
                eligible,
                gsd,
                core_area_m2=core_area,
            )
        # Human-auditable RGB/label/selected boundaries, with native ROI coordinates.
        from PIL import Image
        from geospatial_vision.building_object_competition import instance_edges

        audit_identity = canonical_sha(
            {
                "plan": p["sha256"],
                "sample": row["id"],
                "raw_receipts": raw_receipts,
                "implementation": u.hashes(EVAL_FILES),
                "quality": quality["sha256"] if quality else None,
                "accuracy": accuracy,
            }
        )
        audit_dir = a.output / "candidate-audits" / audit_identity
        audit_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(audit_dir / "rgb.png")
        overlay = rgb.copy()
        overlay[instance_edges(np.where(eligible, truth, 0))] = [255, 80, 30]
        overlay[instance_edges(ids) & eligible] = [40, 230, 255]
        Image.fromarray(overlay).save(audit_dir / "reference-vs-candidate.png")
        names = ["rgb.png", "reference-vs-candidate.png"]
        if accuracy:
            from PIL import ImageDraw

            annotated = Image.fromarray(overlay).resize(
                (rgb.shape[1] * 3, rgb.shape[0] * 3), Image.Resampling.NEAREST
            )
            draw = ImageDraw.Draw(annotated)
            for item in accuracy_details["candidate_trace"]:
                yy, xx = np.where(truth == item["reference_id"])
                if len(yy):
                    draw.text(
                        (int(xx.mean() * 3), int(yy.mean() * 3)),
                        str(item["reference_id"]),
                        fill="yellow",
                        stroke_width=1,
                        stroke_fill="black",
                    )
            annotated.save(audit_dir / "reference-ids.png")
            names.append("reference-ids.png")
            if expanded_ids is not None:
                overlay2 = rgb.copy()
                overlay2[instance_edges(np.where(eligible, truth, 0))] = [
                    255,
                    80,
                    30,
                ]
                overlay2[instance_edges(expanded_ids) & eligible] = [
                    40,
                    230,
                    255,
                ]
                Image.fromarray(overlay2).save(audit_dir / "expanded-halo.png")
                names.append("expanded-halo.png")
        audit["artifacts"] = {
            name: file_sha256(audit_dir / name) for name in names
        }
        audit["artifact_directory"] = str(audit_dir)
        result.append(
            {
                "sample": row["id"],
                "raw_receipts": raw_receipts,
                "resolved_oracle": before,
                "raw_only_oracle": raw_only,
                "oracle_by_source": by_source,
                "halo_selection": halo_selection,
                "available_oracle": after,
                "scores": scores,
                "selection": selection,
                "reference_audit": audit,
                **({"accuracy": accuracy_details} if accuracy else {}),
            }
        )
        print(
            json.dumps(
                {
                    "sample": row["id"],
                    "resolved_oracle75": before["thresholds"]["0.75"],
                    "available_oracle75": after["thresholds"]["0.75"],
                    "courtyard_oracle75": sum(
                        r["courtyard_oracle75"] for r in after["references"]
                    ),
                    **(
                        {
                            "expanded_oracle75": accuracy_details[
                                "expanded_oracle"
                            ]["thresholds"]["0.75"],
                            "expansion": expansion,
                        }
                        if accuracy and expanded_pool is not None
                        else {}
                    ),
                }
            ),
            flush=True,
        )
    report = sealed(
        {
            "schema": "candidate-study-1",
            "dataset": ds["fingerprint"],
            "plan": p["sha256"],
            "implementation": u.hashes(EVAL_FILES),
            "raw_candidates_available": raw,
            "quality_sha256": quality["sha256"] if quality else None,
            "samples": result,
            "training": training,
            "qualified": False,
            "model_promoted": False,
            "test_evaluated": False,
            "limitations": [
                "Resolved-raster oracle cannot recover lost raw proposals.",
                "Oracle ignores mutual overlaps, and is only a ceiling for selecting existing candidates.",
                "Raw masks are captured after upstream detector NMS; pre-NMS logits are not available.",
                "Selection is experimental; reference labels are used only after prediction.",
            ],
        }
    )
    dest = a.output / "candidate-studies" / report["sha256"] / "report.json"
    u.atomic_json(dest, report)
    print(json.dumps({"report": str(dest), "qualified": False}), flush=True)
    return report


def main(a):
    if a.action == "fit":
        reports = [read_sealed(p) for p in a.training_report]
        if not reports or any(
            r["schema"] != "candidate-study-1"
            or r["test_evaluated"]
            or not r["raw_candidates_available"]
            for r in reports
        ):
            raise ValueError("Need raw development candidate reports.")
        if len({r["dataset"] for r in reports}) != 1:
            raise ValueError("Training datasets differ.")
        rows = []
        seen = set()
        for report in reports:
            for sample in report["samples"]:
                if sample["sample"] in seen:
                    raise ValueError(
                        "Duplicate training sample across reports."
                    )
                seen.add(sample["sample"])
            rows.extend(report["training"])
        model = fit_quality(rows)
        model = sealed(
            {
                **{k: v for k, v in model.items() if k != "sha256"},
                "dataset": reports[0]["dataset"],
                "training_reports": [r["sha256"] for r in reports],
            }
        )
        if not model["development_supported"]:
            raise ValueError(
                "Quality learner did not improve held-region Brier score."
            )
        dest = a.output / "candidate-quality" / model["sha256"] / "model.json"
        u.atomic_json(dest, model)
        print(
            json.dumps({"model": str(dest), "oof_brier": model["oof_brier"]}),
            flush=True,
        )
        return
    if not a.plan:
        raise ValueError("Explicit frozen --plan required.")
    ds, rows, p = u.verify_plan(a)
    if ds["definition"]["provenance"].get("development_only") is not True:
        raise ValueError("Candidate diagnostics require development data.")
    if a.action == "cached":
        return evaluate(a, ds, rows, p)
    if a.action == "evaluate":
        return evaluate(a, ds, rows, p, raw=True)
    if a.action == "capture":
        return capture(a, rows, p)
    specs = [
        (row["id"], name, tag, key)
        for row, name, tag, key, *_ in jobs(a, rows, p)
    ]
    tiles = sum(key["layout"]["tiles"] for _, _, _, key in specs)
    if tiles > a.max_tiles:
        raise ValueError(
            f"Raw capture would use {tiles} tiles; explicit budget {a.max_tiles}."
        )
    print(
        json.dumps(
            {
                "plan": str(a.plan),
                "halo_pixels": a.halo,
                "tiles": tiles,
                "cached_pools": sum(
                    raw_path(a, key).exists() for _, _, _, key in specs
                ),
                "qualified": False,
            },
            indent=2,
        ),
        flush=True,
    )
    if a.action == "plan":
        return
    if not a.authorized:
        raise ValueError("Explicit authorization required.")
    for name in ("pix2poly", "sampolybuild"):
        args = [
            str(Path(__file__).resolve()),
            "capture",
            "--plan",
            str(a.plan),
            "--model",
            name,
            "--halo",
            str(a.halo),
            "--max-tiles",
            str(a.max_tiles),
            "--authorized",
        ]
        if getattr(a, "small_pass", False):
            args.append("--small-pass")
        for k in ("dataset", "results", "study", "data", "output"):
            args.extend(["--" + k, str(getattr(a, k))])
        subprocess.run(
            u.conda_command(u.MODELS[name][2], args), cwd=ROOT, check=True
        )
    return evaluate(a, ds, rows, p, raw=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("cached", "plan", "capture", "all", "evaluate", "fit"),
    )
    for k, default in (
        ("dataset", ROOT / "data/building-urban48-development/dataset.json"),
        ("results", ROOT / "data/building-urban48-results"),
        ("study", ROOT / "data/building-qualification-20261128-144423"),
        ("data", ROOT / "data"),
        ("output", ROOT / "data/building-urban48-upgrade"),
    ):
        p.add_argument("--" + k, type=Path, default=default)
    p.add_argument("--plan", type=Path)
    p.add_argument("--quality", type=Path)
    p.add_argument("--training-report", type=Path, action="append", default=[])
    p.add_argument(
        "--model", choices=("pix2poly", "sampolybuild"), default="pix2poly"
    )
    p.add_argument("--halo", type=int, default=96)
    p.add_argument("--max-tiles", type=int, default=64)
    p.add_argument("--authorized", action="store_true")
    p.add_argument(
        "--small-pass",
        action="store_true",
        help="Optional bounded finer Pix pass on the same halo; interpolation adds no physical detail.",
    )
    p.add_argument(
        "--accuracy",
        action="store_true",
        help="Extended registration, per-candidate trace and image-only proposal expansion.",
    )
    a = p.parse_args()
    if not 0 <= a.halo <= 256 or not 1 <= a.max_tiles <= 512:
        raise ValueError("Invalid explicit diagnostic budget.")
    for k in (
        "dataset",
        "results",
        "study",
        "data",
        "output",
        "plan",
        "quality",
    ):
        if getattr(a, k) is not None:
            setattr(a, k, getattr(a, k).resolve())
    a.output.mkdir(parents=True, exist_ok=True)
    main(a)
