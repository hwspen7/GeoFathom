"""Large disk fusion, learned routing, threshold studies and frozen validation."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import load_dataset, canonical_sha
from geospatial_vision.building_study_cache import sealed, read_sealed
from geospatial_vision.building_upgrade_cache import PredictionCache
from geospatial_vision.building_upgrade_stream import (
    infer_disk_instances,
    fuse_disk,
    raster_profile,
    physical_disk_plan,
    object_index,
)
from tooling.building_urban_upgrade import (
    Producer,
    atomic_json,
    inference_identity,
    scene_identity,
    source_image,
    load_scene,
    hashes,
)
from tooling.building_multiregion import reference_identity, MODELS, conda_command, find_weights
from tooling.building_urban_audit import ground_sampling

POLICIES = {
    f"iou{overlap:.2f}-court{area}": {
        "context_min_iou": overlap,
        "courtyard_min_area_m2": area,
    }
    for overlap in (0.68, 0.72, 0.80)
    for area in (2.0, 4.0, 8.0)
}


def configuration(a):
    return {
        "detail_gsd_m": a.detail_gsd,
        "context_gsd_m": a.context_gsd,
        "sam_tile": 1024,
        "sam_max_instances": 512,
        "risk_gsd_m": 0.20,
        "risk_pixel_fraction": 0.25,
        "risk_max_regions": 64,
        "guided": False,
        "second_pass": not a.no_second_pass,
        **(
            {"object_reconstruction": True}
            if getattr(a, "object_reconstruction", False)
            else {}
        ),
    }


def models(a):
    return {n: reference_identity(a.study, n)[0] for n in MODELS}


def source_dependencies(source):
    source = Path(source)
    return {
        suffix: file_sha256(Path(str(source) + suffix))
        for suffix in (".msk", ".ovr", ".aux.xml")
        if Path(str(source) + suffix).is_file()
    }


def neural_stage_identity(spec, name, tag):
    return {
        "source_sha256": spec["source_sha256"],
        "source_sidecars": spec.get("source_sidecars", {}),
        "model": inference_identity(spec, name),
        "target_gsd_m": None
        if name == "unibuild"
        else spec["settings"][
            "context_gsd_m" if tag == "context" else "detail_gsd_m"
        ],
        "stream_code": hashes(
            (
                "geospatial_vision/inference/building_upgrade_stream.py",
                "geospatial_vision/inference/building_stream.py",
                "geospatial_vision/reconstruction/building_stream_instances.py",
                "geospatial_vision/inference/building_mosaic.py",
            )
        ),
        "name": name,
        "tag": tag,
    }


def adaptive_context_target(probability, gsd, minimum):
    """Estimate roof extent from a bounded overview, without reading labels."""
    with rasterio.open(probability) as src:
        shape = (min(1024, src.height), min(1024, src.width))
        p = src.read(
            1,
            out_shape=shape,
            masked=True,
            resampling=rasterio.enums.Resampling.average,
        ).filled(0)
        components, _ = ndi.label(p >= 0.65)
        sy, sx = src.height / shape[0] * gsd[1], src.width / shape[1] * gsd[0]
    span = max(
        (
            max((w[0].stop - w[0].start) * sy, (w[1].stop - w[1].start) * sx)
            for w in ndi.find_objects(components)
            if w is not None
        ),
        default=0.0,
    )
    return max(minimum, min(3.0, span / 180.0)), float(span)


def risk_stage_identity(spec, route):
    return {
        "source_sha256": spec["source_sha256"],
        "source_sidecars": spec.get("source_sidecars", {}),
        "route_sha256": route["sha256"],
        "model": inference_identity(spec, "sampolybuild"),
        "target_gsd_m": 0.20,
        "risk_code": hashes(
            (
                "tooling/building_extraction/building_urban_deep.py",
                "geospatial_vision/models/building_upgrade_inference.py",
            )
        ),
    }


def _stage_ready(path, identity):
    if not (path / "manifest.json").exists():
        return None
    receipt = read_sealed(path / "manifest.json")
    if receipt["identity"] != identity or any(
        file_sha256(path / k) != v for k, v in receipt["artifacts"].items()
    ):
        raise ValueError("Immutable large stage identity or bytes differ.")
    return receipt


def neural(a):
    spec = read_sealed(a.spec)
    name, tag = a.model, a.tag
    identity = neural_stage_identity(spec, name, tag)
    if _stage_ready(a.stage, identity):
        return
    if (
        not a.authorized
        or file_sha256(a.source) != spec["source_sha256"]
        or source_dependencies(a.source) != spec.get("source_sidecars", {})
    ):
        raise ValueError(
            "Large source changed or model execution is unauthorized."
        )
    a.stage.parent.mkdir(parents=True, exist_ok=True)
    cache = PredictionCache(a.output / "cache" / "raw-tiles")
    start = time.monotonic()
    with TemporaryDirectory(
        prefix=".large-neural-", dir=a.stage.parent
    ) as temp:
        dest = Path(temp) / "result"
        dest.mkdir()
        with rasterio.open(a.source) as src:
            gsd = ground_sampling(src)
        if name == "unibuild":
            import torch
            from tooling.building_external_predict import unibuild_loader, safe_load
            from geospatial_vision.building_external import upstream_identity
            from geospatial_vision.building_stream import stream_semantic

            root = (a.data / "upstream" / MODELS[name][1]).resolve()
            weight = find_weights(
                a.data, spec["models"][name]["checkpoint_sha256"]
            )
            if (
                upstream_identity(name, root, weight, authorized=True)
                != spec["models"][name]
            ):
                raise ValueError(
                    "Verified real CUDA UniBuild checkpoint is required."
                )
            safe_load(torch)
            predict = None

            def semantic_tile(payload):
                nonlocal predict
                rgb, valid = payload
                import hashlib

                digest = lambda a: hashlib.sha256(
                    np.ascontiguousarray(a).tobytes()
                ).hexdigest()
                key = {
                    "schema": "building-raw-tile-1",
                    "model": identity["model"],
                    "rgb_sha256": digest(rgb),
                    "valid_sha256": digest(valid),
                    "shape": list(valid.shape),
                }
                prior = cache.get(key)
                if prior is not None:
                    values = prior[0]
                    if (
                        values.dtype != np.float32
                        or values.shape != valid.shape
                        or np.any((values < 0) | (values > 1))
                    ):
                        raise ValueError("Cached semantic tile differs.")
                    return values
                if predict is None:
                    if not torch.cuda.is_available():
                        raise ValueError(
                            "Missing real CUDA for uncached semantic inference."
                        )
                    old = Path.cwd()
                    sys.path.insert(0, str(root))
                    os.chdir(root)
                    try:
                        predict = unibuild_loader(weight, "cuda")
                    finally:
                        os.chdir(old)
                        sys.path.remove(str(root))
                values = np.asarray(predict(rgb), np.float32)
                cache.put(key, values)
                return values

            with (
                rasterio.open(a.source) as src,
                rasterio.open(
                    dest / "probability.tif",
                    "w",
                    **raster_profile(src),
                    dtype="float32",
                    nodata=-1,
                ) as out,
            ):

                def read(y, x, h, w):
                    data = src.read(
                        [1, 2, 3], window=Window(x, y, w, h), masked=True
                    )
                    valid = ~np.ma.getmaskarray(data).any(0)
                    return (np.moveaxis(data.filled(0), 0, -1), valid), valid

                def write(y, p, valid):
                    out.write(p, 1, window=Window(0, y, src.width, len(p)))

                diagnostic = stream_semantic(
                    src.shape, semantic_tile, read, write
                )
        else:
            producer = Producer(a, spec, name)
            size = 1024 if name == "sampolybuild" else 224
            diagnostic = infer_disk_instances(
                a.source,
                dest / "instances.tif",
                gsd,
                identity["target_gsd_m"],
                producer,
                cache,
                identity["model"],
                a.output,
                size=size,
                stride=size * 3 // 4,
                batch_size=16 if name == "sampolybuild" else 1,
                progress=lambda d: print(
                    json.dumps({"model": name, "tag": tag, **d}), flush=True
                ),
            )
        if file_sha256(a.source) != spec[
            "source_sha256"
        ] or source_dependencies(a.source) != spec.get("source_sidecars", {}):
            raise ValueError("Large source changed during inference.")
        receipt = sealed(
            {
                "identity": identity,
                "diagnostics": diagnostic,
                "seconds": time.monotonic() - start,
                "artifacts": {p.name: file_sha256(p) for p in dest.iterdir()},
            }
        )
        atomic_json(dest / "manifest.json", receipt)
        dest.replace(a.stage)


def plan_disk_risk(
    source, probability, pix, sam, context, gsd, settings, router=None
):
    """One full-object descriptor at a time, with one global scene budget."""
    from geospatial_vision.building_risk_model import descriptors, rank_objects

    indices = [object_index(p) for p in (pix, sam, context)]
    candidates = []
    skipped = 0
    with ExitStack() as stack:
        image, pro, px, sa, co = [
            stack.enter_context(rasterio.open(p))
            for p in (source, probability, pix, sam, context)
        ]
        budget = int(
            image.width * image.height * settings["risk_pixel_fraction"]
        )
        for identifier in indices[0]["ids"]:
            j = int(identifier)
            index = indices[0]
            pad = min(32, max(2, int(np.ceil(3 / min(gsd)))))
            x = max(0, int(index["left"][j]) - pad)
            y = max(0, int(index["top"][j]) - pad)
            w = min(image.width, int(index["right"][j]) + 1 + pad) - x
            h = min(image.height, int(index["bottom"][j]) + 1 + pad) - y
            if h * w > 1_048_576 or max(h, w) > 1024:
                skipped += 1
                continue
            window = Window(x, y, w, h)
            valid = (image.read_masks([1, 2, 3], window=window) == 255).all(0)
            original = px.read(1, window=window)
            mask = (original == j).astype(np.int32)
            p = pro.read(1, window=window)
            other = [
                np.maximum(s.read(1, window=window), 0) for s in (px, sa, co)
            ]
            zeros = np.zeros((h, w), np.int32)
            row = descriptors(
                mask,
                p,
                valid,
                gsd,
                (*other, zeros, zeros),
                origin=(y, x),
                scene_shape=image.shape,
                other_counts=tuple(i["count"] for i in indices)
                + (np.zeros(1), np.zeros(1)),
            )[0]
            row["instance_id"] = j
            edge = (mask > 0) & ~ndi.binary_erosion(mask > 0)
            fallback = 0.65 * (1 - row["features"][7]) + 0.35 * float(
                (p[edge] < 0.5).mean()
            )
            candidates.append(
                {
                    **row,
                    "window": [y, x, h, w],
                    "priority": fallback,
                    "routing_method": "heuristic_fallback",
                }
            )
        if router is not None and candidates:
            learned = {
                r["instance_id"]: r for r in rank_objects(candidates, router)
            }
            for row in candidates:
                prediction = learned[row["instance_id"]]
                if prediction["usable"]:
                    row["priority"] = prediction["failure_probability"]
                    row["routing_method"] = "region_trained_failure_model"
        selected, consumed = [], 0
        for row in sorted(
            candidates, key=lambda r: (-r["priority"], r["instance_id"])
        ):
            _, _, h, w = row["window"]
            if (
                row["priority"] < 0.05
                or consumed + h * w > budget
                or len(selected) >= settings["risk_max_regions"]
            ):
                continue
            selected.append(row)
            consumed += h * w
    return sealed(
        {
            "regions": selected,
            "selected_pixels": consumed,
            "pixel_budget": budget,
            "oversized_objects_not_routed": skipped,
            "router_sha256": router["sha256"] if router else None,
            "reference_labels_used": False,
        }
    )


def risk_neural(a):
    from geospatial_vision.building_upgrade_inference import infer_tiled

    spec, route = read_sealed(a.spec), read_sealed(a.route)
    identity = risk_stage_identity(spec, route)
    if _stage_ready(a.stage, identity):
        return
    if (
        not a.authorized
        or file_sha256(a.source) != spec["source_sha256"]
        or source_dependencies(a.source) != spec.get("source_sidecars", {})
    ):
        raise ValueError("Risk source changed or execution is unauthorized.")
    cache = PredictionCache(a.output / "cache" / "raw-tiles")
    producer = Producer(a, spec, "sampolybuild")
    a.stage.parent.mkdir(parents=True, exist_ok=True)
    measurements = []
    with TemporaryDirectory(prefix=".risk-raster-", dir=a.stage.parent) as temp:
        dest = Path(temp) / "result"
        dest.mkdir()
        with (
            rasterio.open(a.source) as src,
            rasterio.open(
                dest / "instances.tif",
                "w+",
                **raster_profile(src),
                dtype="int32",
                nodata=-1,
            ) as out,
        ):
            gsd = ground_sampling(src)
            for y in range(0, src.height, 256):
                w0 = Window(0, y, src.width, min(256, src.height - y))
                valid = (src.read_masks([1, 2, 3], window=w0) == 255).all(0)
                out.write(np.where(valid, 0, -1).astype(np.int32), 1, window=w0)
            next_id = 1
            for row in route["regions"]:
                y, x, h, w = row["window"]
                window = Window(x, y, w, h)
                data = src.read([1, 2, 3], window=window, masked=True)
                valid = ~np.ma.getmaskarray(data).any(0)
                ids, diagnostic = infer_tiled(
                    np.moveaxis(data.filled(0), 0, -1),
                    valid,
                    gsd,
                    0.20,
                    producer,
                    cache,
                    identity["model"],
                    a.output,
                    size=1024,
                    stride=768,
                    batch_size=16,
                )
                previous = out.read(1, window=window)
                cut = np.unique(
                    ids[valid & ~ndi.binary_erosion(valid, border_value=0)]
                )
                for j in np.unique(ids[ids > 0]):
                    mask = ids == j
                    if j in cut or np.any(previous[mask] != 0):
                        continue
                    previous[mask] = next_id
                    next_id += 1
                out.write(previous, 1, window=window)
                measurements.append(diagnostic)
        if file_sha256(a.source) != spec[
            "source_sha256"
        ] or source_dependencies(a.source) != spec.get("source_sidecars", {}):
            raise ValueError("Risk source changed during inference.")
        atomic_json(
            dest / "manifest.json",
            sealed(
                {
                    "identity": identity,
                    "measurements": measurements,
                    "artifacts": {
                        "instances.tif": file_sha256(dest / "instances.tif")
                    },
                }
            ),
        )
        dest.replace(a.stage)


def large(a, *, frozen=None):
    if a.source is None:
        a.source = (
            ROOT
            / "data/building-urban48-results/large-stream/transport-logan/source/image.tif"
        )
    a.output.mkdir(parents=True, exist_ok=True)
    settings = dict(frozen["settings"]) if frozen else configuration(a)
    policy = (
        frozen["policy"]
        if frozen
        else (read_sealed(a.policy)["selected_policy"] if a.policy else {})
    )
    router = (
        frozen["router"]
        if frozen
        else (read_sealed(a.router) if a.router else None)
    )
    if "reconstruction" in policy:
        settings.update(
            {
                "detail_gsd_m": policy["detail_gsd_m"],
                "context_gsd_m": policy["context_gsd_m"],
            }
        )
        policy = policy["reconstruction"]
    identity = sealed(
        {
            "schema": "building-large-upgrade-2",
            "source_sha256": file_sha256(a.source),
            "source_sidecars": source_dependencies(a.source),
            "models": frozen["models"] if frozen else models(a),
            "settings": settings,
            "pix_variant": "inria",
            "policy": policy,
            "router": router,
        }
    )
    spec = a.output / "plans" / (identity["sha256"] + ".json")
    atomic_json(spec, identity)
    with rasterio.open(a.source) as src:
        gsd, shape = ground_sampling(src), src.shape
    layouts = {
        name
        + "-"
        + tag: physical_disk_plan(
            shape,
            gsd,
            settings["context_gsd_m" if tag == "context" else "detail_gsd_m"],
            1024 if name == "sampolybuild" else 224,
            768 if name == "sampolybuild" else 168,
        )
        for name, tag in (
            ("pix2poly", "detail"),
            ("pix2poly", "context"),
            ("sampolybuild", "detail"),
        )
    }
    print(
        json.dumps(
            {"source": str(a.source), "layouts": layouts, "disk_backed": True},
            indent=2,
        ),
        flush=True,
    )
    if a.action == "large-plan":
        return
    if not a.authorized:
        raise ValueError(
            "Large neural execution requires explicit authorization."
        )
    stages = {}
    for name, tag in (
        ("unibuild", "detail"),
        ("pix2poly", "detail"),
        ("pix2poly", "context"),
        ("sampolybuild", "detail"),
    ):
        if name == "pix2poly" and tag == "context":
            target, span = adaptive_context_target(
                stages["probability"], gsd, settings["context_gsd_m"]
            )
            print(
                json.dumps(
                    {
                        "adaptive_context_gsd_m": target,
                        "semantic_roof_extent_m": span,
                    }
                ),
                flush=True,
            )
            if target != settings["context_gsd_m"]:
                settings = {**settings, "context_gsd_m": target}
                identity = sealed(
                    {
                        **{k: v for k, v in identity.items() if k != "sha256"},
                        "settings": settings,
                    }
                )
                spec = a.output / "plans" / (identity["sha256"] + ".json")
                atomic_json(spec, identity)
        key = neural_stage_identity(identity, name, tag)
        stage = a.output / "neural" / canonical_sha(key)
        if name == "unibuild" and a.semantic is not None:
            receipt = read_sealed(a.semantic.parent / "manifest.json")
            previous_model = receipt.get("model") or receipt.get(
                "identity", {}
            ).get("model", {}).get("model")
            previous_source = receipt.get("source_sha256") or receipt.get(
                "identity", {}
            ).get("source_sha256")
            if (
                previous_model != identity["models"]["unibuild"]
                or previous_source != identity["source_sha256"]
                or receipt.get("artifacts", {}).get(a.semantic.name)
                != file_sha256(a.semantic)
            ):
                raise ValueError(
                    "Reused semantic prediction is not bound to this source/checkpoint."
                )
            stages["probability"] = a.semantic
            continue
        command = [
            str(Path(__file__).resolve()),
            "neural",
            "--spec",
            str(spec),
            "--source",
            str(a.source),
            "--stage",
            str(stage),
            "--output",
            str(a.output),
            "--data",
            str(a.data),
            "--model",
            name,
            "--tag",
            tag,
            "--authorized",
        ]
        if _stage_ready(stage, key) is None:
            subprocess.run(
                conda_command(MODELS[name][2], command), cwd=ROOT, check=True
            )
        if _stage_ready(stage, key) is None:
            raise ValueError(
                "Large neural stage did not publish a complete verified result."
            )
        stages["probability" if name == "unibuild" else name + "-" + tag] = (
            stage
            / ("probability.tif" if name == "unibuild" else "instances.tif")
        )
    from geospatial_vision.building_upgrade_validation import implementation_hash

    run_identity = {
        "plan": identity["sha256"],
        "pipeline_code": implementation_hash(),
        "inputs": {k: file_sha256(p) for k, p in stages.items()},
        "vectors": a.vectors,
        "features": file_sha256(a.features) if a.features else None,
    }
    result = a.output / "runs" / canonical_sha(run_identity)
    prior = _stage_ready(result, run_identity)
    if prior:
        print(
            json.dumps(
                {"manifest": str(result / "manifest.json"), "reused": True}
            ),
            flush=True,
        )
        return prior
    result.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fusion-", dir=result.parent) as temp:
        dest = Path(temp) / "result"
        dest.mkdir()
        risk_path = None
        route = None
        if settings["second_pass"]:
            route = plan_disk_risk(
                a.source,
                stages["probability"],
                stages["pix2poly-detail"],
                stages["sampolybuild-detail"],
                stages["pix2poly-context"],
                gsd,
                settings,
                router,
            )
            route_path = a.output / "routes" / (route["sha256"] + ".json")
            atomic_json(route_path, route)
            stage = (
                a.output
                / "risk"
                / canonical_sha(
                    {"route": route["sha256"], "plan": identity["sha256"]}
                )
            )
            command = [
                str(Path(__file__).resolve()),
                "risk-neural",
                "--spec",
                str(spec),
                "--route",
                str(route_path),
                "--source",
                str(a.source),
                "--stage",
                str(stage),
                "--output",
                str(a.output),
                "--data",
                str(a.data),
                "--authorized",
            ]
            subprocess.run(
                conda_command(MODELS["sampolybuild"][2], command),
                cwd=ROOT,
                check=True,
            )
            if (
                _stage_ready(stage, risk_stage_identity(identity, route))
                is None
            ):
                raise ValueError(
                    "Risk stage did not publish a verified result."
                )
            risk_path = stage / "instances.tif"
        start = time.monotonic()
        fusion = fuse_disk
        if settings.get("object_reconstruction", False):
            from geospatial_vision.building_local_stream import fuse_local_disk

            fusion = fuse_local_disk
        diagnostic = fusion(
            a.source,
            stages["probability"],
            stages["pix2poly-detail"],
            stages["sampolybuild-detail"],
            stages["pix2poly-context"],
            dest / "instances.tif",
            temp,
            gsd,
            risk=risk_path,
            policy=policy,
            router=router,
        )
        geometry = None
        if a.vectors:
            from geospatial_vision.building_stream_vectors import export_stream_vectors
            from geospatial_vision.building_urban_outline import orthogonal_outline

            geometry = export_stream_vectors(
                dest / "instances.tif",
                dest,
                diagnostic["mosaic"]["instances"],
                outline=orthogonal_outline,
                maximum_object_window=16_777_216,
            )
        accuracy = None
        if a.features:
            from tooling.building_urban96_large_eval import evaluate

            features = json.loads(a.features.read_text(encoding="utf-8"))
            accuracy = {
                name: evaluate(
                    a.source,
                    stages["probability"],
                    path,
                    features,
                    core_area_m2=15,
                )
                for name, path in (
                    ("tiled_pix", stages["pix2poly-detail"]),
                    ("fused", dest / "instances.tif"),
                )
            }
        if (
            file_sha256(a.source) != identity["source_sha256"]
            or source_dependencies(a.source)
            != identity.get("source_sidecars", {})
            or any(
                file_sha256(path) != run_identity["inputs"][name]
                for name, path in stages.items()
            )
        ):
            raise ValueError(
                "Large reconstruction input changed before publication."
            )
        receipt = sealed(
            {
                "identity": run_identity,
                "source_sha256": identity["source_sha256"],
                "stage_paths": {k: str(p) for k, p in stages.items()},
                "models": identity["models"],
                "settings": settings,
                "diagnostics": diagnostic,
                "routing": route,
                "geometry": geometry,
                "accuracy": accuracy,
                "fusion_seconds": time.monotonic() - start,
                "test_evaluated": False,
                "qualification": "operator_local_large_development_only",
                "artifacts": {p.name: file_sha256(p) for p in dest.iterdir()},
            }
        )
        atomic_json(dest / "manifest.json", receipt)
        dest.replace(result)
    print(
        json.dumps(
            {
                "manifest": str(result / "manifest.json"),
                "diagnostics": diagnostic,
            },
            indent=2,
        ),
        flush=True,
    )
    return receipt


def fit_router(a):
    from geospatial_vision.building_risk_model import fit_failure_model

    report = read_sealed(a.evaluation / "report.json")
    if (
        report.get("qualification") != "validation_only"
        or report.get("test_evaluated") is not False
    ):
        raise ValueError("Router fitting cannot consume test reports.")
    rows = []
    for path in sorted((a.evaluation / "samples").glob("*/*/receipt.json")):
        receipt = read_sealed(path)
        if receipt["identity"]["evaluation"] != report["evaluation_sha256"]:
            raise ValueError("Router sample comes from a different evaluation.")
        rows.extend(receipt["diagnostics"].get("router_training", []))
    router = fit_failure_model(
        rows, development_fingerprint=report["dataset_fingerprint"]
    )
    atomic_json(a.output, router)
    print(
        json.dumps(
            {
                "router": str(a.output),
                "supported": router["development_supported"],
                "brier": router["oof_brier"],
                "auc": router["oof_auc"],
            },
            indent=2,
        )
    )


def sweep(a):
    from tooling.building_external_study import read_bundle
    from geospatial_vision.building_upgrade_geometry import reconstruct
    from geospatial_vision.building_scale_adaptive import fuse_scales
    from geospatial_vision.building_urban_metrics import urban_score
    from geospatial_vision.building_upgrade_validation import select_development_policy, implementation_hash

    ds = load_dataset(a.dataset)
    if ds["definition"]["provenance"].get("development_only") is not True:
        raise ValueError("Threshold sweeps require a development dataset.")
    plans = [read_sealed(p) for p in a.plans]
    if any(p.get("qualification") != "validation_only" for p in plans):
        raise ValueError("ROI diagnostics cannot select full-scene policies.")
    sample_ids = [s["id"] for s in plans[0]["samples"]]
    if any(
        p["dataset_fingerprint"] != ds["fingerprint"]
        or [s["id"] for s in p["samples"]] != sample_ids
        for p in plans
    ):
        raise ValueError(
            "Scale experiments must use identical frozen scenes and labels."
        )
    rows = {r["id"]: r for r in ds["samples"] if r["split"] == "validation"}
    if not set(sample_ids) <= set(rows):
        raise ValueError("A sweep cannot score test scenes.")
    _, _, semantic = read_bundle(a.results / "unibuild", ds, lazy=True)
    scenes = PredictionCache(a.upgrade_output / "cache" / "scenes")
    measurements = PredictionCache(a.output / "measurements")
    policy_specs, results = {}, {key: {} for key in sample_ids}
    for plan in plans:
        scale_name = (
            f"gsd{plan['settings']['detail_gsd_m']:.3f}-{plan['sha256'][:8]}"
        )
        for name, policy in POLICIES.items():
            policy_specs[scale_name + ":" + name] = {
                "reconstruction": policy,
                "detail_gsd_m": plan["settings"]["detail_gsd_m"],
                "context_gsd_m": plan["settings"]["context_gsd_m"],
            }
        for key in sample_ids:
            row = rows[key]
            rgb, valid, gsd = source_image(row)
            pix = load_scene(scenes, row, plan, "pix2poly", "detail")[0]
            sam = load_scene(scenes, row, plan, "sampolybuild", "detail")[0]
            context = load_scene(scenes, row, plan, "pix2poly", "context")[0]
            fields = semantic[key][0]
            with rasterio.open(row["paths"]["labels"]) as src:
                eligible = valid & (src.read_masks(1) > 0)
            with rasterio.open(row["paths"]["instances"]) as src:
                truth = src.read(1)
            for name, policy in POLICIES.items():
                identity = {
                    "plan": plan["sha256"],
                    "sample": key,
                    "dataset": ds["fingerprint"],
                    "policy": policy,
                    "implementation": implementation_hash(),
                }
                saved = measurements.get(identity)
                if saved is None:
                    ids, diagnostic = reconstruct(
                        pix, sam, context, fields, rgb, gsd, policy=policy
                    )
                    score = urban_score(
                        ids, truth, eligible, gsd, core_area_m2=15
                    )
                    if not eligible.any():
                        raise ValueError(
                            "A threshold-study scene has no eligible reference pixels."
                        )
                    f1 = (
                        (
                            2
                            * score["core_tp"]
                            / max(
                                1,
                                2 * score["core_tp"]
                                + score["core_fp"]
                                + score["core_fn"],
                            )
                        )
                        if np.any(truth[eligible])
                        else 1 - float((ids[eligible] > 0).mean())
                    )
                    measurements.put(
                        identity,
                        np.asarray([f1]),
                        {"metrics": score, "diagnostics": diagnostic},
                    )
                else:
                    f1 = float(saved[0][0])
                results[key][scale_name + ":" + name] = f1
    evidence = [
        {
            "sample_id": key,
            "region": rows[key]["region"],
            "split": "validation",
            "scores": results[key],
        }
        for key in sample_ids
    ]
    selected = select_development_policy(evidence, policy_specs)
    atomic_json(a.output / "selection.json", selected)
    print(
        json.dumps(
            {
                "selection": str(a.output / "selection.json"),
                "policy": selected["selected_policy"],
                "held_out_region_score": selected[
                    "held_out_region_macro_score"
                ],
            },
            indent=2,
        )
    )


def probe(a):
    import torch
    from geospatial_vision.building_cuda_evidence import measure_cuda
    from tooling.building_external_predict import safe_load, pix2poly_loader, unibuild_loader, isolated_sam_predict
    from geospatial_vision.building_external import upstream_identity

    identity = reference_identity(a.study, a.model)[0]
    if not torch.cuda.is_available():
        atomic_json(
            a.stage,
            sealed(
                {
                    "model": identity,
                    "device_type": "unavailable",
                    "cuda_events": 0,
                    "source_image_sha256": file_sha256(a.source),
                    "hardware_verified": False,
                    "reason": "CUDA unavailable.",
                }
            ),
        )
        return
    if not a.authorized:
        raise ValueError("GPU probing requires explicit model authorization.")
    root = (a.data / "upstream" / MODELS[a.model][1]).resolve()
    weight = find_weights(a.data, identity["checkpoint_sha256"])
    if upstream_identity(a.model, root, weight, authorized=True) != identity:
        raise ValueError("GPU probe checkpoint or upstream changed.")
    safe_load(torch)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    size = {"unibuild": 512, "pix2poly": 224, "sampolybuild": 1024}[a.model]
    with rasterio.open(a.source) as src:
        h, w = min(size, src.height), min(size, src.width)
        window = Window((src.width - w) // 2, (src.height - h) // 2, w, h)
        data = src.read([1, 2, 3], window=window, masked=True)
        valid = ~np.ma.getmaskarray(data).any(0)
        if not valid.any():
            for _, window in src.block_windows(1):
                data = src.read([1, 2, 3], window=window, masked=True)
                valid = ~np.ma.getmaskarray(data).any(0)
                if valid.any():
                    break
            else:
                raise ValueError(
                    "GPU evidence requires observed source imagery."
                )
        patch = np.moveaxis(data.filled(0), 0, -1)
        h, w = patch.shape[:2]
        if a.model == "sampolybuild" and max(h, w) > 1024:
            raise ValueError(
                "Choose a source with bounded raster blocks for GPU probing."
            )
    old = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        if a.model == "sampolybuild":
            with TemporaryDirectory(prefix=".gpu-probe-", dir=a.output) as temp:
                stage = Path(temp)
                tile = stage / "probe.tif"
                canvas = np.zeros((1024, 1024, 3), np.uint8)
                canvas[:h, :w] = patch
                with rasterio.open(
                    tile,
                    "w",
                    driver="GTiff",
                    width=1024,
                    height=1024,
                    count=3,
                    dtype="uint8",
                    transform=rasterio.Affine.translation(1, 1),
                ) as dst:
                    dst.write(np.moveaxis(canvas, -1, 0))
                rows = [
                    {
                        "index": 0,
                        "paths": {"image": str(tile)},
                        "image_sha256": file_sha256(tile),
                    }
                ]
                result, _ = isolated_sam_predict(
                    weight,
                    root,
                    rows,
                    stage,
                    0.1,
                    731,
                    identity,
                    max_instances=512,
                    profile_cuda=True,
                )
                evidence = json.loads((stage / "response.json").read_text())[
                    "gpu_evidence"
                ]
                digest = canonical_sha(result)
        else:

            def operation():
                predict = (
                    unibuild_loader(weight, "cuda")
                    if a.model == "unibuild"
                    else pix2poly_loader(weight, "cuda", "inria", True)
                )
                return predict(patch)

            result, evidence = measure_cuda(operation)
            digest = (
                canonical_sha(result)
                if isinstance(result, list)
                else __import__("hashlib").sha256(result.tobytes()).hexdigest()
            )
    finally:
        os.chdir(old)
        sys.path.remove(str(root))
    atomic_json(
        a.stage,
        sealed(
            {
                **evidence,
                "model": identity,
                "source_image_sha256": file_sha256(a.source),
                "observed_source_pixels": int(valid.sum()),
                "source_window": list(window.flatten()),
                "output_sha256": digest,
            }
        ),
    )


def probes(a):
    if not a.authorized:
        raise ValueError("GPU probes require explicit model authorization.")
    if a.source is None:
        ds = load_dataset(a.dataset)
        a.source = next(
            r["paths"]["image"]
            for r in ds["samples"]
            if r["split"] == "validation"
        )
    a.output.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        target = a.output / (name + ".json")
        if target.exists():
            existing = read_sealed(target)
            if (
                existing.get("source_image_sha256") != file_sha256(a.source)
                or existing["model"] != reference_identity(a.study, name)[0]
            ):
                raise ValueError(
                    "GPU probe output already belongs to another source/model; choose a new output."
                )
            continue
        command = [
            str(Path(__file__).resolve()),
            "probe",
            "--model",
            name,
            "--source",
            str(a.source),
            "--stage",
            str(target),
            "--output",
            str(a.output),
            "--study",
            str(a.study),
            "--data",
            str(a.data),
            "--authorized",
        ]
        subprocess.run(
            conda_command(MODELS[name][2], command), cwd=ROOT, check=True
        )
    print(
        json.dumps(
            {
                n: read_sealed(a.output / (n + ".json")).get(
                    "hardware_verified", False
                )
                for n in MODELS
            },
            indent=2,
        )
    )


def independent(a):
    from geospatial_vision.building_upgrade_validation import freeze_independent, check_protocol
    from geospatial_vision.building_urban_metrics import urban_score

    development, dataset = load_dataset(a.development), load_dataset(a.holdout)
    if a.action == "freeze-independent":
        policy = read_sealed(a.policy)["selected_policy"] if a.policy else {}
        if "reconstruction" in policy:
            settings = configuration(a)
            settings.update(
                {
                    "detail_gsd_m": policy["detail_gsd_m"],
                    "context_gsd_m": policy["context_gsd_m"],
                }
            )
            policy = policy["reconstruction"]
        else:
            settings = configuration(a)
        protocol = freeze_independent(
            development,
            dataset,
            models(a),
            settings,
            policy,
            router=read_sealed(a.router) if a.router else None,
            audit=json.loads(a.source_audit.read_text())
            if a.source_audit
            else None,
        )
        atomic_json(a.output, protocol)
        return
    protocol = check_protocol(read_sealed(a.protocol), dataset)
    if protocol["development_fingerprint"] != development["fingerprint"]:
        raise ValueError("Development identity changed after freeze.")
    a.output.mkdir(parents=True, exist_ok=True)
    # The ledger binds this target dataset to one fixed policy/model selection.
    atomic_json(
        a.output / "test-ledger.json",
        sealed(
            {"dataset": dataset["fingerprint"], "protocol": protocol["sha256"]}
        ),
    )
    if (a.output / "report.json").exists():
        return read_sealed(a.output / "report.json")
    records = []
    for row in dataset["samples"]:
        if row["split"] != "test":
            continue
        options = SimpleNamespace(**vars(a))
        options.source = row["paths"]["image"]
        options.output = a.output / "scenes" / row["id"]
        options.action = "large"
        result = large(options, frozen=protocol)
        with rasterio.open(row["paths"]["image"]) as src:
            valid = (src.read_masks([1, 2, 3]) == 255).all(0)
            gsd = ground_sampling(src)
        with rasterio.open(row["paths"]["labels"]) as src:
            valid &= src.read_masks(1) > 0
        with rasterio.open(row["paths"]["instances"]) as src:
            truth = src.read(1)
        root = options.output / "runs" / canonical_sha(result["identity"])
        with rasterio.open(root / "instances.tif") as src:
            ids = np.maximum(src.read(1), 0)
        score = urban_score(ids, truth, valid, gsd, core_area_m2=15)
        with rasterio.open(result["stage_paths"]["pix2poly-detail"]) as src:
            baseline = urban_score(
                np.maximum(src.read(1), 0), truth, valid, gsd, core_area_m2=15
            )
        records.append(
            {
                "sample_id": row["id"],
                "region": row["region"],
                "metrics": score,
                "baseline_metrics": baseline,
                "large_manifest_sha256": result["sha256"],
            }
        )
    regional = []
    for region in sorted({r["region"] for r in records}):
        local = [r for r in records if r["region"] == region]

        def regional_f1(key):
            tp, fp, fn = (
                sum(r[key][k] for r in local)
                for k in ("core_tp", "core_fp", "core_fn")
            )
            return 2 * tp / max(1, 2 * tp + fp + fn)

        regional.append(
            {
                "region": region,
                "baseline_core75": regional_f1("baseline_metrics"),
                "candidate_core75": regional_f1("metrics"),
            }
        )
    gains = np.asarray(
        [r["candidate_core75"] - r["baseline_core75"] for r in regional]
    )
    bootstrap = (
        np.random.default_rng(731)
        .choice(gains, size=(2000, len(gains)), replace=True)
        .mean(1)
    )
    report = sealed(
        {
            "schema": "building-independent-result-1",
            "protocol_sha256": protocol["sha256"],
            "models": protocol["models"],
            "dataset_fingerprint": dataset["fingerprint"],
            "geographic_isolation": protocol["geographic_isolation"],
            "source_audit": protocol["source_audit"],
            "test_evaluated": True,
            "test_used_for_selection": False,
            "model_promoted": False,
            "records": records,
            "regions": regional,
            "region_macro_core75_gain": float(gains.mean()),
            "paired_region_bootstrap_95pct": np.quantile(
                bootstrap, [0.025, 0.975]
            ).tolist(),
            "interval_limitation": "Few regions can yield unstable intervals; no automatic qualification.",
        }
    )
    atomic_json(a.output / "report.json", report)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "large-plan",
            "large",
            "neural",
            "risk-neural",
            "fit-router",
            "sweep",
            "probe",
            "probes",
            "freeze-independent",
            "independent",
            "acceptance",
        ),
    )
    for name, default in (
        ("source", None),
        ("semantic", None),
        ("features", None),
        ("stage", None),
        ("spec", None),
        ("route", None),
        ("router", None),
        ("policy", None),
        ("evaluation", None),
        ("protocol", None),
        ("holdout", None),
        ("source-audit", None),
        ("independent-report", None),
        ("probe-directory", None),
        (
            "development",
            ROOT / "data/building-urban48-development/dataset.json",
        ),
        ("dataset", ROOT / "data/building-urban48-development/dataset.json"),
        ("results", ROOT / "data/building-urban48-results"),
        ("upgrade-output", ROOT / "data/building-urban48-upgrade"),
        ("study", ROOT / "data/building-qualification-20261128-144423"),
        ("data", ROOT / "data"),
        ("output", ROOT / "data/building-urban-deep"),
    ):
        p.add_argument("--" + name, type=Path, default=default)
    p.add_argument("--plans", type=Path, nargs="+")
    p.add_argument("--detail-gsd", type=float, default=0.30)
    p.add_argument(
        "--object-reconstruction",
        action="store_true",
        help="Opt in to bounded local object reconstruction in disk-backed fusion.",
    )
    p.add_argument("--context-gsd", type=float, default=0.60)
    p.add_argument("--model", choices=tuple(MODELS), default="pix2poly")
    p.add_argument("--tag", choices=("detail", "context"), default="detail")
    p.add_argument("--vectors", action="store_true")
    p.add_argument("--no-second-pass", action="store_true")
    p.add_argument("--authorized", action="store_true")
    return p


def main(a):
    required = {
        "neural": ("spec", "stage", "source"),
        "risk-neural": ("spec", "route", "stage", "source"),
        "fit-router": ("evaluation",),
        "sweep": ("plans",),
        "probe": ("source", "stage"),
        "freeze-independent": ("holdout", "source_audit"),
        "independent": ("holdout", "protocol"),
        "acceptance": ("evaluation", "probe_directory"),
    }
    missing = [
        key
        for key in required.get(a.action, ())
        if getattr(a, key, None) is None
    ]
    if missing:
        raise ValueError(
            "Missing required arguments: "
            + ", ".join("--" + key.replace("_", "-") for key in missing)
        )
    if a.action in ("large", "large-plan"):
        return large(a)
    if a.action == "neural":
        return neural(a)
    if a.action == "risk-neural":
        return risk_neural(a)
    if a.action == "fit-router":
        return fit_router(a)
    if a.action == "sweep":
        return sweep(a)
    if a.action == "probe":
        return probe(a)
    if a.action == "probes":
        return probes(a)
    if a.action in ("freeze-independent", "independent"):
        return independent(a)
    from geospatial_vision.building_upgrade_validation import acceptance_report

    evaluation = read_sealed(a.evaluation / "report.json")
    probes_data = {
        n: read_sealed(a.probe_directory / (n + ".json")) for n in MODELS
    }
    independent_report = (
        read_sealed(a.independent_report) if a.independent_report else None
    )
    result = acceptance_report(
        evaluation, probes_data, independent=independent_report
    )
    atomic_json(a.output, result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    args = parser().parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024**2):
        main(args)
