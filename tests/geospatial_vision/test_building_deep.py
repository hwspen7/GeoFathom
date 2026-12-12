"""Deep reconstruction regressions; neural accuracy is never mocked into reports."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_origin
from rasterio.windows import Window

from imagery.store import file_sha256
from geospatial_vision.building_upgrade_cache import PredictionCache
from geospatial_vision.building_upgrade_stream import infer_disk_instances, physical_disk_plan, fuse_disk, object_index
from geospatial_vision.building_upgrade_geometry import recover_courtyards, risk_regions
from geospatial_vision.building_risk_model import descriptors, fit_failure_model, rank_objects, validate_router
from geospatial_vision.building_upgrade_validation import (
    geographic_isolation,
    freeze_independent,
    check_protocol,
    select_development_policy,
    acceptance_report,
)


def write_rgb(path, rgb, valid=None, *, x=500000, y=4500000, gsd=0.3):
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=3,
            height=rgb.shape[0],
            width=rgb.shape[1],
            dtype="uint8",
            crs="EPSG:32617",
            transform=from_origin(x, y, gsd, gsd),
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
        ) as dst:
            dst.write(np.moveaxis(rgb, -1, 0))
            if valid is not None:
                dst.write_mask(valid.astype(np.uint8) * 255)


def write_grid(path, values, source):
    with rasterio.open(source) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype=str(values.dtype), nodata=-1)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values, 1)


def polygons(patches):
    output = []
    for patch in patches:
        ids = np.zeros(patch.shape[:2], np.int32)
        ids[patch[..., 0] == 120] = 1
        ids[patch[..., 0] == 200] = 2
        output.append(
            [
                {
                    "rings": [np.asarray(g["coordinates"][0]).ravel().tolist()],
                    "score": 0.9,
                }
                for g, _ in shapes(ids, mask=ids > 0)
            ]
        )
    return output


def test_disk_physical_plan_accepts_real_8192_and_more_than_4096_windows():
    plan = physical_disk_plan((8192, 8192), (0.44, 0.44), 0.3, 224, 168)
    assert plan["height"] * plan["width"] > 16_777_216
    assert plan["windows"] > 4096 and not plan["full_scene_array_allocated"]
    with pytest.raises(ValueError):
        physical_disk_plan((20000, 20000), (0.44, 0.44), 0.3, 224, 168)


def test_disk_inference_preserves_native_ids_masks_and_reuses_raw_tiles(
    tmp_path,
):
    rgb = np.zeros((128, 256, 3), np.uint8)
    rgb[20:90, 20:175, 0] = 120
    rgb[20:90, 175:230, 0] = 200
    valid = np.ones(rgb.shape[:2], bool)
    valid[:3] = False
    valid[40:50, 50:60] = False
    source = tmp_path / "source.tif"
    write_rgb(source, rgb, valid)
    cache = PredictionCache(tmp_path / "cache")
    calls = []

    def predict(patches):
        calls.append(len(patches))
        return polygons(patches)

    out = tmp_path / "instances.tif"
    diagnostic = infer_disk_instances(
        source,
        out,
        (0.3, 0.3),
        0.3,
        predict,
        cache,
        {"name": "fixture"},
        tmp_path,
        size=64,
        stride=48,
        batch_size=4,
    )
    with rasterio.open(out) as src:
        ids = src.read(1)
        assert src.transform == from_origin(500000, 4500000, 0.3, 0.3)
    assert (ids[~valid] == -1).all()
    np.testing.assert_array_equal((ids > 0) & valid, (rgb[..., 0] > 0) & valid)
    assert ids[30, 30] == ids[80, 170] and ids[30, 174] != ids[30, 175]
    previous = len(calls)
    again = infer_disk_instances(
        source,
        tmp_path / "repeat.tif",
        (0.3, 0.3),
        0.3,
        predict,
        cache,
        {"name": "fixture"},
        tmp_path,
        size=64,
        stride=48,
        batch_size=4,
    )
    assert len(calls) == previous and again["new_tiles"] == 0
    assert diagnostic["native_mosaic"]["instances"] == 2


def test_disk_fusion_uses_complete_object_halos_and_recovers_courtyard(
    tmp_path,
):
    rgb = np.full((256, 384, 3), 180, np.uint8)
    ids = np.zeros((256, 384), np.int32)
    ids[20:170, 60:320] = 1
    p = np.where(ids > 0, 0.95, 0.05).astype(np.float32)
    p[65:110, 165:210] = 0.05
    rgb[65:110, 165:210] = [30, 100, 40]
    source = tmp_path / "rgb.tif"
    write_rgb(source, rgb)
    paths = []
    for name in ("pix", "sam", "context"):
        path = tmp_path / (name + ".tif")
        write_grid(path, ids, source)
        paths.append(path)
    probability = tmp_path / "p.tif"
    write_grid(probability, p, source)
    result = tmp_path / "fused.tif"
    diagnostic = fuse_disk(
        source,
        probability,
        *paths,
        result,
        tmp_path,
        (0.3, 0.3),
        size=128,
        stride=96,
        halo=16,
    )
    with rasterio.open(result) as src:
        output = src.read(1)
    assert not output[65:110, 165:210].any()
    assert output[30, 70] == output[160, 310] > 0
    assert (
        object_index(result)["objects"] == 1
        and diagnostic["expanded_windows"] > 0
    )


def test_multiplicative_roof_shadow_is_not_a_courtyard():
    ids = np.zeros((80, 80), np.int32)
    ids[5:75, 5:75] = 1
    valid = np.ones(ids.shape, bool)
    p = np.where(ids > 0, 0.95, 0.05).astype(np.float32)
    p[25:50, 25:50] = 0.05
    rgb = np.full((80, 80, 3), [180, 150, 120], np.uint8)
    rgb[25:50, 25:50] = [54, 45, 36]
    result, diagnostic = recover_courtyards(ids, p, valid, rgb, (0.3, 0.3))
    np.testing.assert_array_equal(result, ids)
    assert diagnostic["shadow_rejected"] == 1
    corroborated = ids.copy()
    corroborated[25:50, 25:50] = 0
    result, diagnostic = recover_courtyards(
        ids,
        p,
        valid,
        rgb,
        (0.3, 0.3),
        evidence=(corroborated, corroborated.copy()),
    )
    assert (
        not result[25:50, 25:50].any()
        and diagnostic["corroborated_dark_courtyards"] == 1
    )


def training_rows():
    rows = []
    for g in range(4):
        for i in range(20):
            correct = i % 2
            x = np.zeros(16)
            x[0] = 0.9 if correct else 0.2
            x[1] = 0.03
            x[2:4] = [5.0, 0.8]
            x[4] = x[0]
            x[5] = 0.1
            x[6:11] = 0.95 if correct else 0.1
            x[11:14] = [3.0, 1.0, 4.0]
            rows.append(
                {
                    "features": x.tolist(),
                    "correct75": correct,
                    "split": "validation",
                    "group": f"region{g}",
                }
            )
    return rows


def test_learned_failure_router_holds_out_regions_and_abstains_on_shift():
    rows = training_rows()
    router = fit_failure_model(rows, development_fingerprint="development")
    assert router["development_supported"] and router["oof_auc"] > 0.99
    assert router["oof_brier"] < router["oof_prior_brier"]
    ranked = rank_objects(
        [
            {"instance_id": i + 1, "features": row["features"]}
            for i, row in enumerate(rows[:2])
        ],
        router,
    )
    assert ranked[0]["failure_probability"] > ranked[1]["failure_probability"]
    assert (
        all(r["usable"] for r in ranked) and not router["test_used_for_fitting"]
    )
    outside = rank_objects(
        [{"instance_id": 1, "features": [1000.0] * 16}], router
    )
    assert not outside[0]["usable"]
    with pytest.raises(ValueError, match="forbidden"):
        fit_failure_model(
            [{**r, "split": "test"} for r in rows],
            development_fingerprint="test",
        )
    with pytest.raises(ValueError):
        validate_router({**router, "oof_auc": 0.0})


def test_descriptors_use_global_other_area_not_a_cropped_agreement():
    ids = np.zeros((32, 32), np.int32)
    ids[8:24, 8:24] = 1
    valid = np.ones(ids.shape, bool)
    p = np.full(ids.shape, 0.8, np.float32)
    rows = descriptors(
        ids,
        p,
        valid,
        (0.3, 0.3),
        (ids,) * 5,
        other_counts=(np.asarray([0, 512]),) * 5,
    )
    assert rows[0]["features"][6:11] == [0.5] * 5


def spatial_dataset(root, name, locations, *, split="test"):
    root.mkdir(parents=True)
    rows = []
    for i, x in enumerate(locations):
        path = root / f"{i}.tif"
        write_rgb(path, np.full((32, 32, 3), i + 30, np.uint8), x=x)
        rows.append(
            {
                "id": f"{name}-{i}",
                "region": f"{name}-region{i}",
                "group": f"{name}-group{i}",
                "split": split,
                "image_sha256": file_sha256(path),
                "paths": {"image": path},
            }
        )
    return {"fingerprint": name, "samples": rows}


def test_independence_checks_real_footprints_and_all_development_splits(
    tmp_path,
):
    dev = spatial_dataset(tmp_path / "dev", "dev", [500000], split="test")
    overlapping = spatial_dataset(tmp_path / "spoof", "spoof", [500005, 510000])
    with pytest.raises(ValueError, match="overlaps"):
        geographic_isolation(dev, overlapping)
    independent = spatial_dataset(
        tmp_path / "independent", "ind", [510000, 520000]
    )
    result = geographic_isolation(dev, independent)
    assert (
        result["all_development_splits_checked"]
        and result["nearest_projected_gap_m"] > 1000
    )


def test_frozen_independent_protocol_requires_provenance_and_rejects_retuning(
    tmp_path, monkeypatch
):
    import geospatial_vision.building_upgrade_validation as validation

    dev = spatial_dataset(tmp_path / "dev", "dev", [500000], split="validation")
    heldout = spatial_dataset(tmp_path / "held", "held", [510000, 520000])
    models = {
        name: {"name": name}
        for name in ("unibuild", "pix2poly", "sampolybuild")
    }
    with pytest.raises(ValueError, match="review"):
        freeze_independent(dev, heldout, models, {}, {})
    audit = {
        "dataset_fingerprint": heldout["fingerprint"],
        "groups": {
            r["group"]: {
                "source": "reviewed orthophoto",
                "acquisition": "2025",
                "label_source": "manual reviewed",
                "license": "reviewed",
                "training_overlap_review": "reviewed against training inventory",
                "status": "reviewed_disjoint",
            }
            for r in heldout["samples"]
        },
    }
    protocol = freeze_independent(dev, heldout, models, {}, {}, audit=audit)
    assert check_protocol(protocol, heldout) == protocol
    monkeypatch.setattr(
        validation, "implementation_hash", lambda: "changed-after-freeze"
    )
    with pytest.raises(ValueError, match="retune"):
        check_protocol(protocol, heldout)


def test_threshold_selection_never_selects_on_held_out_region_or_test_labels():
    policies = {"a": {"context_min_iou": 0.68}, "b": {"context_min_iou": 0.8}}
    rows = [
        {
            "region": "north",
            "split": "validation",
            "scores": {"a": 1.0, "b": 0.0},
        },
        {
            "region": "south",
            "split": "validation",
            "scores": {"a": 0.9, "b": 0.2},
        },
        {
            "region": "east",
            "split": "validation",
            "scores": {"a": 0.0, "b": 1.0},
        },
    ]
    result = select_development_policy(rows, policies)
    assert (
        next(f for f in result["folds"] if f["region"] == "north")["policy"]
        == "b"
    )
    assert not result["test_used_for_selection"]
    with pytest.raises(ValueError, match="forbidden"):
        select_development_policy(
            [{**r, "split": "test"} for r in rows], policies
        )


def test_acceptance_requires_real_bound_hardware_and_geographic_evidence():
    models = {
        n: {"name": n, "checkpoint_sha256": "checkpoint"}
        for n in ("unibuild", "pix2poly", "sampolybuild")
    }
    evaluation = {
        "qualification": "validation_only",
        "samples": 48,
        "scope": "full",
        "models": models,
        "source_images": {"one": "image"},
        "sha256": "evaluation",
    }
    probes = {
        n: {
            "model": model,
            "source_image_sha256": "image",
            "device_type": "cuda",
            "cuda_events": 12,
            "checkpoint_loading": "weights_only",
        }
        for n, model in models.items()
    }
    result = acceptance_report(evaluation, probes)
    assert (
        result["checks"]["three_models_hardware_observed"]
        and not result["complete_evidence"]
    )
    probes["pix2poly"]["source_image_sha256"] = "unrelated-image"
    assert not acceptance_report(evaluation, probes)["checks"][
        "three_models_hardware_observed"
    ]


def test_large_cli_runs_all_stages_and_resumes_without_neural_work(
    tmp_path, monkeypatch
):
    import tooling.building_urban_deep as deep
    from geospatial_vision.building_external import CATALOG
    from geospatial_vision.building_study_cache import read_sealed, sealed
    from tooling.building_urban_upgrade import atomic_json

    rgb = np.full((256, 384, 3), 20, np.uint8)
    rgb[60:180, 100:250] = [120, 100, 80]
    rgb[100:130, 155:190] = [30, 100, 40]
    source = tmp_path / "source.tif"
    write_rgb(source, rgb)
    args = deep.parser().parse_args(
        [
            "large",
            "--source",
            str(source),
            "--output",
            str(tmp_path / "output"),
            "--vectors",
            "--authorized",
        ]
    )
    identities = {
        n: {"name": n, **v, "checkpoint_sha256": "a" * 64}
        for n, v in CATALOG.items()
    }
    monkeypatch.setattr(deep, "models", lambda a: identities)
    calls = []

    class FakeProducer:

        def __init__(self, a, p, name):
            self.name = name

        def __call__(self, patches):
            calls.append(self.name)
            result = polygons(patches)
            if self.name == "sampolybuild":
                for batch in result:
                    for record in batch:
                        ring = record["rings"][0]
                        for i in range(0, len(ring), 2):
                            ring[i] += 12
            return result

    monkeypatch.setattr(deep, "Producer", FakeProducer)
    monkeypatch.setattr(deep, "conda_command", lambda env, args: args)

    def worker(command, **kwargs):
        a = deep.parser().parse_args(command[1:])
        if a.action == "neural" and a.model == "unibuild":
            spec = read_sealed(a.spec)
            a.stage.mkdir(parents=True)
            p = np.where(rgb[..., 0] == 120, 0.95, 0.05).astype(np.float32)
            path = a.stage / "probability.tif"
            write_grid(path, p, source)
            atomic_json(
                a.stage / "manifest.json",
                sealed(
                    {
                        "identity": deep.neural_stage_identity(
                            spec, "unibuild", "detail"
                        ),
                        "artifacts": {"probability.tif": file_sha256(path)},
                    }
                ),
            )
        else:
            deep.main(a)

    monkeypatch.setattr(deep.subprocess, "run", worker)
    first = deep.large(args)
    assert first["diagnostics"]["native_scene_pixels"] == 256 * 384
    assert first["geometry"]["features"] > 0
    assert first["routing"]["regions"] and not first["test_evaluated"]
    previous = len(calls)
    assert deep.large(args) == first and len(calls) == previous


@pytest.mark.skipif(
    os.environ.get("GEOFATHOM_8192_RECONSTRUCTION") != "1",
    reason="Explicit 8192 disk regression",
)
def test_real_8192_complete_fusion_is_bounded_and_keeps_connected_arms_and_courtyard(
    tmp_path,
):
    from contextlib import ExitStack
    from geospatial_vision.building_upgrade_stream import raster_profile

    side = 8192
    source = tmp_path / "8192.tif"
    profile = dict(
        driver="GTiff",
        height=side,
        width=side,
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, 0.3, 0.3),
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )
    paths = [tmp_path / (n + ".tif") for n in ("pix", "sam", "context")]
    probability = tmp_path / "p.tif"
    with ExitStack() as stack:
        image = stack.enter_context(
            rasterio.open(source, "w", **profile, count=3, dtype="uint8")
        )
        pro = stack.enter_context(
            rasterio.open(
                probability, "w", **profile, count=1, dtype="float32", nodata=-1
            )
        )
        model = [
            stack.enter_context(
                rasterio.open(
                    p, "w", **profile, count=1, dtype="int32", nodata=-1
                )
            )
            for p in paths
        ]
        for y in range(0, side, 256):
            yy = np.arange(y, y + 256)[:, None]
            xx = np.arange(side)[None, :]
            ids = np.zeros((256, side), np.int32)
            # One C-shaped building exceeds the local full-object budget and
            # has two disconnected visible arms inside some processing tiles.
            giant = (
                (xx >= 128)
                & (xx < 7136)
                & (((yy >= 256) & (yy < 272)) | ((yy >= 1040) & (yy < 1056)))
            ) | ((xx >= 128) & (xx < 144) & (yy >= 256) & (yy < 1056))
            ids[giant] = 1
            court_roof = (xx >= 990) & (xx < 1090) & (yy >= 4100) & (yy < 4200)
            court = (xx >= 1025) & (xx < 1055) & (yy >= 4135) & (yy < 4165)
            ids[court_roof] = 2
            p = np.where(ids > 0, 0.95, 0.05).astype(np.float32)
            p[court] = 0.05
            rgb = np.full((3, 256, side), 180, np.uint8)
            rgb[:, court] = np.asarray([30, 100, 40])[:, None]
            valid = np.broadcast_to(yy >= 8, ids.shape)
            image.write(rgb, window=Window(0, y, side, 256))
            image.write_mask(
                valid.astype(np.uint8) * 255, window=Window(0, y, side, 256)
            )
            pro.write(np.where(valid, p, -1), 1, window=Window(0, y, side, 256))
            for out in model:
                out.write(
                    np.where(valid, ids, -1).astype(np.int32),
                    1,
                    window=Window(0, y, side, 256),
                )
    result = tmp_path / "fused8192.tif"
    diagnostic = fuse_disk(
        source, probability, *paths, result, tmp_path, (0.3, 0.3), halo=64
    )
    with rasterio.open(result) as src:
        assert src.shape == (8192, 8192)
        top = src.read(1, window=Window(3000, 260, 1, 1))[0, 0]
        bottom = src.read(1, window=Window(3000, 1045, 1, 1))[0, 0]
        assert top == bottom > 0
        assert not src.read(1, window=Window(1025, 4135, 30, 30)).any()
        assert (src.read(1, window=Window(0, 0, 8192, 8)) == -1).all()
    assert diagnostic["native_scene_pixels"] == 67_108_864
    assert diagnostic["maximum_window_pixels"] <= 4_194_304
    assert not diagnostic["full_scene_array_allocated"]
    assert object_index(result)["objects"] == 2
    from geospatial_vision.building_stream_vectors import export_stream_vectors
    from geospatial_vision.building_urban_outline import orthogonal_outline

    geometry = export_stream_vectors(
        result,
        tmp_path,
        2,
        outline=orthogonal_outline,
        maximum_object_window=16_777_216,
    )
    assert geometry["features"] == 2 and geometry["exact_native_pixel_support"]
    features = json.loads((tmp_path / "footprints-native.json").read_text())[
        "features"
    ]
    assert any(len(f["geometry"]["coordinates"]) == 2 for f in features)


def test_opt_in_local_disk_fusion_preserves_holes_and_global_identity(tmp_path):
    from geospatial_vision.building_local_stream import fuse_local_disk

    rgb = np.full((128, 192, 3), 180, np.uint8)
    ids = np.zeros((128, 192), np.int32)
    ids[12:112, 16:176] = 1
    p = np.where(ids > 0, 0.95, 0.05).astype(np.float32)
    p[45:75, 80:110] = 0.05
    rgb[45:75, 80:110] = [30, 100, 40]
    src = tmp_path / "rgb.tif"
    write_rgb(src, rgb)
    paths = []
    for name in ("pix", "sam", "context"):
        path = tmp_path / (name + ".tif")
        write_grid(path, ids, src)
        paths.append(path)
    pro = tmp_path / "p.tif"
    write_grid(pro, p, src)
    dest = tmp_path / "fused.tif"
    diag = fuse_local_disk(
        src, pro, *paths, dest, tmp_path, (0.3, 0.3), size=64, stride=48, halo=8
    )
    with rasterio.open(dest) as ras:
        out = ras.read(1)
    assert out[20, 20] == out[100, 160] > 0
    assert not out[45:75, 80:110].any()
    assert object_index(dest)["objects"] == 1
    assert (
        diag["object_reconstruction_enabled"]
        and not diag["full_scene_array_allocated"]
    )
    assert diag["maximum_window_pixels"] <= 4_194_304
