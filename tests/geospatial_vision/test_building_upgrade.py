"""Behavioral regression tests for the shared incremental reconstruction path."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import shape

from imagery.store import file_sha256
from geospatial_vision.building_upgrade_cache import PredictionCache
from geospatial_vision.building_upgrade_inference import physical_plan, infer_tiled
from geospatial_vision.building_upgrade_geometry import (
    add_supported,
    reconstruct_context,
    recover_courtyards,
    refine_boundaries,
    risk_regions,
    reconstruct,
)
from geospatial_vision.building_upgrade_audit import alignment_diagnostic
from geospatial_vision.building_urban_fusion import topology


def polygon_producer(patches):
    results = []
    for patch in patches:
        ids = np.zeros(patch.shape[:2], np.int32)
        ids[patch[..., 0] == 120] = 1
        ids[patch[..., 0] == 200] = 2
        records = []
        for geometry, value in shapes(ids, mask=ids > 0):
            records.append(
                {
                    "rings": [
                        np.asarray(geometry["coordinates"][0]).ravel().tolist()
                    ],
                    "score": 0.9,
                }
            )
        results.append(records)
    return results


def test_scale_plan_preserves_anisotropic_ground_dimensions_and_budget():
    p = physical_plan((100, 200), (0.3, 0.6), 0.3, size=64, stride=48)
    assert p["shape"] == [200, 200] and p["effective_gsd_m"] == [0.3, 0.3]
    p = physical_plan((100, 100), (1.0, 1.0), 0.1, size=64, stride=48)
    assert p["resampling_limited"] and p["effective_gsd_m"] == [0.5, 0.5]
    with pytest.raises(ValueError, match="GSD"):
        physical_plan((100, 100), (None, None), 0.3, size=64, stride=48)
    with pytest.raises(ValueError, match="budget"):
        physical_plan((4096, 4096), (1.0, 1.0), 0.1, size=64, stride=48)


def test_cross_tile_building_is_one_instance_and_touching_neighbor_stays_distinct(
    tmp_path,
):
    rgb = np.zeros((96, 192, 3), np.uint8)
    rgb[20:70, 30:150, 0] = 120
    rgb[20:70, 150:175, 0] = 200
    valid = np.ones(rgb.shape[:2], bool)
    cache = PredictionCache(tmp_path / "cache")
    calls = []

    def producer(patches):
        calls.append(len(patches))
        return polygon_producer(patches)

    ids, d = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        producer,
        cache,
        {"model": "test"},
        tmp_path,
        size=64,
        stride=48,
        batch_size=4,
    )
    assert np.array_equal(ids > 0, rgb[..., 0] > 0)
    assert len(np.unique(ids[20:70, 30:150])) == 1
    assert ids[30, 149] != ids[30, 150] and ids.max() == 2
    assert d["mosaic"]["accepted_links"] > 0
    previous_calls = len(calls)
    again, d = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        producer,
        cache,
        {"model": "test"},
        tmp_path,
        size=64,
        stride=48,
        batch_size=4,
    )
    np.testing.assert_array_equal(ids, again)
    assert len(calls) == previous_calls and d["new_tiles"] == 0


def test_tile_restart_reuses_completed_work_and_cannot_reuse_changed_model(
    tmp_path,
):
    rgb = np.zeros((64, 112, 3), np.uint8)
    rgb[8:20, 10:30, 0] = 120
    rgb[32:50, 80:95, 0] = 200
    valid = np.ones(rgb.shape[:2], bool)
    cache = PredictionCache(tmp_path / "cache")
    calls = []

    def interrupted(patches):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return polygon_producer(patches)

    with pytest.raises(RuntimeError, match="interrupted"):
        infer_tiled(
            rgb,
            valid,
            (0.3, 0.3),
            0.3,
            interrupted,
            cache,
            {"checkpoint": "a"},
            tmp_path,
            size=64,
            stride=48,
        )
    resumed, d = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        polygon_producer,
        cache,
        {"checkpoint": "a"},
        tmp_path,
        size=64,
        stride=48,
    )
    assert d["new_tiles"] == 1 and resumed.max() == 2
    _, d = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        polygon_producer,
        cache,
        {"checkpoint": "b"},
        tmp_path,
        size=64,
        stride=48,
    )
    assert d["new_tiles"] == 2


def test_cache_tampering_and_atomic_entries_are_not_silently_accepted(tmp_path):
    cache = PredictionCache(tmp_path)
    key = {"image": "a", "checkpoint": "b"}
    assert cache.get(key) is None
    cache.put(key, np.ones((8, 8), np.int32), {"measured": True})
    assert cache.get(key)[1]["measured"]
    with pytest.raises(ValueError, match="different"):
        cache.put(key, np.zeros((8, 8), np.int32))
    with (cache.path(key) / "values.npy").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        cache.get(key)


def test_unknown_pixels_never_become_buildings_and_guidance_is_opt_in(tmp_path):
    rgb = np.full((96, 192, 3), 120, np.uint8)
    valid = np.ones(rgb.shape[:2], bool)
    valid[30:50, 20:35] = False
    cache = PredictionCache(tmp_path / "raw")
    ids, _ = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        polygon_producer,
        cache,
        {},
        tmp_path,
        size=64,
        stride=48,
    )
    assert not ids[~valid].any() and ids[valid].min() > 0
    _, d = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        polygon_producer,
        PredictionCache(tmp_path / "guided"),
        {},
        tmp_path,
        size=64,
        stride=48,
        semantic=np.zeros(valid.shape),
        guided=True,
    )
    assert d["skipped_tiles"] > 0 and d["sentinel_tiles"] == 1
    # A warm unguided cache cannot change the guided coverage policy.
    warm, _ = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        polygon_producer,
        cache,
        {},
        tmp_path,
        size=64,
        stride=48,
        semantic=np.zeros(valid.shape),
        guided=True,
    )
    cold, _ = infer_tiled(
        rgb,
        valid,
        (0.3, 0.3),
        0.3,
        polygon_producer,
        PredictionCache(tmp_path / "cold-guided"),
        {},
        tmp_path,
        size=64,
        stride=48,
        semantic=np.zeros(valid.shape),
        guided=True,
    )
    np.testing.assert_array_equal(warm, cold)


def test_context_needs_second_source_to_merge_seam_fragments():
    ids = np.zeros((48, 64), np.int32)
    ids[8:35, 8:30] = 1
    ids[8:35, 31:53] = 2
    context = np.zeros_like(ids)
    context[8:35, 8:53] = 1
    v = np.ones(ids.shape, bool)
    p = np.where(context > 0, 0.95, 0.05).astype(np.float32)
    out, d = reconstruct_context(ids, context, ids, p, v, (0.3, 0.3))
    assert out.max() == 2 and d["reconstructed"] == 0
    out, d = reconstruct_context(ids, context, context, p, v, (0.3, 0.3))
    assert out.max() == 1 and d["reconstructed"] == 1
    np.testing.assert_array_equal(out > 0, context > 0)


def courtyard_scene():
    ids = np.zeros((64, 64), np.int32)
    ids[4:60, 4:60] = 1
    p = np.where(ids > 0, 0.95, 0.05).astype(np.float32)
    p[24:40, 24:40] = 0.05
    rgb = np.full((64, 64, 3), 180, np.uint8)
    rgb[24:40, 24:40] = [30, 100, 40]
    return ids, p, np.ones(ids.shape, bool), rgb


def test_courtyard_recovery_requires_enclosure_and_image_or_model_evidence():
    ids, p, v, rgb = courtyard_scene()
    out, d = recover_courtyards(ids, p, v, rgb, (0.3, 0.3))
    assert d["recovered"] == 1 and not out[24:40, 24:40].any()
    assert topology(out == 1) == (1, 1)
    rgb[:] = 180
    unchanged, d = recover_courtyards(ids, p, v, rgb, (0.3, 0.3))
    np.testing.assert_array_equal(unchanged, ids)
    assert d["recovered"] == 0
    recovered, _ = recover_courtyards(
        ids, p, v, rgb, (0.3, 0.3), evidence=(out, out.copy())
    )
    np.testing.assert_array_equal(recovered, out)
    # An uncertain region touching invalid source pixels is not a courtyard.
    v[28:32, 28:32] = False
    ids[~v] = 0
    unknown, d = recover_courtyards(ids, p, v, rgb, (0.3, 0.3), evidence=(out,))
    assert not unknown[~v].any() and d["recovered"] == 0


def test_small_supported_addition_is_kept_without_erasing_primary():
    primary = np.zeros((48, 48), np.int32)
    primary[3:15, 3:15] = 1
    secondary = primary.copy()
    secondary[28:38, 28:38] = 2
    p = np.full(primary.shape, 0.05, np.float32)
    p[secondary == 2] = 0.48
    v = np.ones(primary.shape, bool)
    out, d = add_supported(primary, secondary, p, v, (0.3, 0.3))
    assert d["added"] == 1 and np.array_equal(
        out[primary > 0], primary[primary > 0]
    )
    assert out[30, 30] > 0


def test_boundary_guards_prevent_overlap_and_preserve_existing_hole():
    ids, p, v, rgb = courtyard_scene()
    ids[24:40, 24:40] = 0
    ids[4:60, 60:64] = 2
    before = topology(ids == 1)
    result, _ = refine_boundaries(ids, p, v, rgb, (0.3, 0.3))
    assert topology(result == 1) == before
    assert not result[24:40, 24:40].any()
    assert (result[:, 60:][ids[:, 60:] == 2] == 2).all()


def test_risk_routing_obeys_pixel_budget_and_has_no_probability_claim():
    ids = np.zeros((64, 64), np.int32)
    ids[8:16, 8:16] = 1
    ids[40:48, 40:48] = 2
    p = np.full(ids.shape, 0.8, np.float32)
    result = risk_regions(
        ids,
        np.zeros_like(ids),
        p,
        np.ones(ids.shape, bool),
        (1.0, 1.0),
        maximum_regions=1,
        pixel_budget=256,
    )
    assert len(result["regions"]) == 1 and result["selected_pixels"] <= 256
    assert result["regions"][0]["probability_calibrated"] is False


def test_alignment_audit_keeps_original_score_and_identifies_sensitivity():
    truth = np.zeros((64, 64), np.int32)
    truth[20:36, 20:36] = 1
    pred = np.zeros_like(truth)
    pred[22:38, 19:35] = 1
    original = pred.copy()
    d = alignment_diagnostic(pred, truth, np.ones(pred.shape, bool), (0.3, 0.3))
    assert d["best_shift_pixel_f1"] == 1 and d[
        "diagnostic_shift_yx_pixels"
    ] == [-2, 1]
    assert d["suspected_alignment_sensitivity"] and not d["score_modified"]
    np.testing.assert_array_equal(pred, original)


def test_sam_upgrade_overrides_official_cap_without_changing_legacy_config():
    from tooling.building_external_predict import sam_upgrade_config

    test = SimpleNamespace(
        rcnn=SimpleNamespace(max_per_img=100),
        rpn=SimpleNamespace(max_per_img=1000, nms_pre=1000),
    )
    cfg = SimpleNamespace(
        model_cfg=SimpleNamespace(panoptic_head=SimpleNamespace(test_cfg=test))
    )
    sam_upgrade_config(cfg, 512)
    assert test.rcnn.max_per_img == 512 and test.rpn.max_per_img == 1000
    with pytest.raises(ValueError):
        sam_upgrade_config(cfg, 10000)


def test_reconstruction_exports_a_real_courtyard_on_original_crs(tmp_path):
    from geospatial_vision.building_geo_export import export_footprints

    ids, p, v, rgb = courtyard_scene()
    fields = {"probability": p, "valid": v}
    reconstructed, d = reconstruct(ids, ids, ids, fields, rgb, (0.3, 0.3))
    assert (
        not reconstructed[24:40, 24:40].any()
        and d["courtyards"]["recovered"] == 1
    )
    source = tmp_path / "source.tif"
    t = from_origin(500000, 4500000, 0.3, 0.3)
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=3,
        dtype="uint8",
        crs="EPSG:32617",
        transform=t,
    ) as dst:
        dst.write(np.moveaxis(rgb, -1, 0))
    out = tmp_path / "export"
    out.mkdir()
    export_footprints(
        out, reconstructed, v, source, probability=p, outline_mode="orthogonal"
    )
    with rasterio.open(out / "instances.tif") as src:
        assert src.crs.to_epsg() == 32617 and src.transform == t
        np.testing.assert_array_equal(src.read(1), reconstructed)
    features = json.loads((out / "footprints-native.json").read_text())[
        "features"
    ]
    assert (
        len(features) == 1
        and len(shape(features[0]["geometry"]).interiors) == 1
    )


def test_pilot_is_fixed_and_full_scope_does_not_change_cache_identity():
    from tooling.building_urban_upgrade import PILOT, select_samples, scene_identity, parser
    from tooling.building_urban48_sources import SITES
    # Exercise the actual 48-site manifest naming contract, not IDs
    # fabricated directly from the selector's internal constants.
    rows = [
        {"id": "massgis2025-" + site[0], "split": "validation"}
        for site in reversed(SITES)
    ]
    assert len(rows) == 48
    expected = ["massgis2025-" + key for key in PILOT]
    assert [r["id"] for r in select_samples(rows, "pilot")] == expected
    assert select_samples(rows, "full") == rows
    assert all(r["id"].startswith("massgis2025-") for r in rows)
    import pytest

    with pytest.raises(
        ValueError, match="missing: massgis2025-residential-somerville"
    ):
        select_samples([r for r in rows if r["id"] != expected[0]], "pilot")
    with pytest.raises(ValueError, match="Duplicate validation sample IDs"):
        select_samples(rows + [rows[0]], "pilot")
    assert parser().parse_args(["all"]).scope == "pilot"
    from geospatial_vision.building_external import CATALOG

    p = {
        "scope": "pilot",
        "models": {"pix2poly": CATALOG["pix2poly"]},
        "settings": {"detail_gsd_m": 0.3, "sam_tile": 1024, "guided": False},
    }
    first = scene_identity({"image_sha256": "image"}, p, "pix2poly", "detail")
    p["scope"] = "full"
    assert (
        scene_identity({"image_sha256": "image"}, p, "pix2poly", "detail")
        == first
    )


def synthetic_study(root):
    """Real GeoTIFFs, frozen dataset and authenticated external bundle layout."""
    from geospatial_vision.building_dataset import freeze_dataset, load_dataset
    from geospatial_vision.building_external import CATALOG, write_prediction
    from geospatial_vision.building_study_cache import sealed
    from tooling.building_multiregion import MODELS

    samples = []
    truth_by_id = {}
    root.mkdir()
    for i, split in enumerate(
        (
            "train",
            "validation",
            "validation",
            "validation",
            "validation",
            "test",
        )
    ):
        folder = root / f"source-{i}"
        folder.mkdir()
        truth = np.zeros((64, 64), np.int32)
        if i != 4:
            truth[16:48, 16:48] = 1
        rgb = np.full((64, 64, 3), 20 + i, np.uint8)
        rgb[truth > 0, 0] = 120
        transform = from_origin(500000 + i * 100, 4500000, 0.3, 0.3)
        row = {
            "id": f"sample-{i}",
            "region": f"region-{i}",
            "group": f"group-{i}",
            "split": split,
        }
        for key, values in (
            ("image", np.moveaxis(rgb, -1, 0)),
            ("labels", (truth > 0).astype(np.uint8)[None]),
            ("instances", truth[None]),
        ):
            path = folder / (key + ".tif")
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=64,
                height=64,
                count=len(values),
                dtype=values.dtype,
                crs="EPSG:32617",
                transform=transform,
            ) as dst:
                dst.write(values)
            row[key] = str(path.relative_to(root))
            row[key + "_sha256"] = file_sha256(path)
        truth_by_id[row["id"]] = truth
        samples.append(row)
    dataset = freeze_dataset(
        root, samples, provenance={"development_only": True, "core_area_m2": 15}
    )
    ds = load_dataset(dataset)
    results, study = root / "original-results", root / "original-study"
    for name, (legacy, _, _) in MODELS.items():
        identity = {
            "name": name,
            **CATALOG[name],
            "checkpoint_sha256": "c" * 64,
        }
        settings = {
            "split": "validation",
            "checkpoint_loading": "weights_only",
            "pix_variant": "inria",
        }
        entries = []
        for i, row in enumerate(
            r for r in ds["samples"] if r["split"] == "validation"
        ):
            truth = truth_by_id[row["id"]]
            payload = (
                np.where(truth > 0, 0.95, 0.05).astype(np.float32)
                if name == "unibuild"
                else (
                    [
                        {
                            "rings": [[16, 16, 48, 16, 48, 48, 16, 48]],
                            "score": 0.9,
                        }
                    ]
                    if truth.any()
                    else []
                )
            )
            folder = f"sample-{i:06d}"
            receipt = write_prediction(
                results / name / folder,
                row["paths"]["image"],
                name,
                payload,
                identity,
                settings,
            )
            entries.append(
                {
                    "id": row["id"],
                    "folder": folder,
                    "prediction_sha256": receipt["sha256"],
                }
            )
        manifest = sealed(
            {
                "model": identity,
                "settings": settings,
                "samples": entries,
                "dataset_fingerprint": ds["fingerprint"],
                "test_evaluated": False,
            }
        )
        (results / name / "manifest.json").write_text(json.dumps(manifest))
        (study / legacy).mkdir(parents=True)
        (study / legacy / "manifest.json").write_text(json.dumps(manifest))
    return dataset, results, study


def test_plan_workers_second_pass_evaluation_and_cached_repeat(
    tmp_path, monkeypatch
):
    import tooling.building_urban_upgrade as upgrade

    dataset, results, study = synthetic_study(tmp_path / "dataset")
    output = tmp_path / "upgrade"
    args = upgrade.parser().parse_args(
        [
            "all",
            "--scope",
            "full",
            "--dataset",
            str(dataset),
            "--results",
            str(results),
            "--study",
            str(study),
            "--output",
            str(output),
            "--vectors",
            "--authorized",
        ]
    )
    calls = []

    class FakeProducer:
        peak_mib = 0.0

        def __init__(self, a, p, name):
            self.name = name

        def __call__(self, patches):
            calls.append((self.name, len(patches)))
            return polygon_producer(patches)

    def run_worker(command, **kwargs):
        worker = upgrade.parser().parse_args(command[1:])
        return (
            upgrade.infer(worker)
            if worker.action == "infer"
            else upgrade.infer_risk(worker)
        )

    monkeypatch.setattr(upgrade, "Producer", FakeProducer)
    monkeypatch.setattr(
        upgrade, "conda_command", lambda environment, arguments: arguments
    )
    monkeypatch.setattr(upgrade.subprocess, "run", run_worker)
    report = upgrade.main(args)
    assert report["samples"] == 4 and report["scope"] == "full"
    assert {
        "object_competition",
        "object_boundary",
        "object_courtyard",
        "local_reconstruction",
        "local_boundary",
        "local_courtyard",
    } <= set(report["candidates"])
    assert report["export_candidate"] == "object_courtyard"
    assert (
        report["candidates"]["object_competition"]["all"]["urban"][
            "complete75"
        ]["f1"]
        == 1.0
    )
    assert (
        report["candidates"]["risk_refined"]["all"]["urban"]["complete75"]["f1"]
        == 1.0
    )
    assert (
        report["test_evaluated"] is False and report["model_promoted"] is False
    )
    assert len(report["reference_alignment"]) == 4 and calls
    original_calls = len(calls)
    repeated = upgrade.main(args)
    assert repeated == report and len(calls) == original_calls
    # Changing only evaluation dependencies creates a fresh report and keeps
    # all expensive model predictions, including selected ROI work.
    real_hashes = upgrade.hashes

    def changed_hashes(paths):
        if "tooling/building_extraction/building_urban_upgrade.py" in paths:
            return "evaluation-only-change"
        return real_hashes(paths)

    monkeypatch.setattr(upgrade, "hashes", changed_hashes)
    args.action = "evaluate"
    changed = upgrade.main(args)
    assert changed["evaluation_sha256"] != report["evaluation_sha256"]
    assert len(calls) == original_calls
    # The new oracle works on existing sealed scene caches without another
    # model invocation, including the empty-background validation sample.
    from tooling import building_candidate_study as candidate_study

    args.plan = output / "plans" / (report["plan_sha256"] + ".json")
    args.quality = None
    args.accuracy = True
    ds, rows, plan = upgrade.verify_plan(args)
    candidate_study.evaluate(args, ds, rows, plan)
    receipts = list((output / "candidate-studies").glob("*/report.json"))
    assert len(receipts) == 1
    from geospatial_vision.building_study_cache import read_sealed

    diagnosis = read_sealed(receipts[0])
    assert not diagnosis["raw_candidates_available"]
    assert diagnosis["samples"][0]["accuracy"]["grid"][
        "categorical_raster_roundtrip"
    ]
    assert (
        diagnosis["samples"][0]["resolved_oracle"]["thresholds"]["0.75"][
            "matched"
        ]
        == 1
    )
    assert len(calls) == original_calls


def test_upgraded_sam_worker_passes_capacity_after_request_validation(
    tmp_path, monkeypatch
):
    import tooling.building_sam_worker as worker
    import torch
    from geospatial_vision.building_study_cache import sealed

    image = tmp_path / "image.tif"
    image.write_bytes(b"source")
    identity = {"name": "sampolybuild", "checkpoint_sha256": "weights"}
    job = sealed(
        {
            "rows": [
                {
                    "index": 0,
                    "paths": {"image": str(image)},
                    "image_sha256": file_sha256(image),
                }
            ],
            "model": identity,
            "score_threshold": 0.1,
            "seed": 731,
            "inference_policy": {
                "name": "urban-tiled-v1",
                "max_instances": 512,
            },
        }
    )
    request = tmp_path / "request.json"
    request.write_text(json.dumps(job))
    calls = []

    def predict(*args, **kwargs):
        calls.append(kwargs)
        return {0: []}

    monkeypatch.setattr(worker, "upstream_identity", lambda *a, **kw: identity)
    monkeypatch.setattr(worker, "safe_load", lambda torch: None)
    monkeypatch.setattr(worker, "sam_predict", predict)
    for name, implementation in (
        ("is_available", lambda: True),
        ("reset_peak_memory_stats", lambda: None),
        ("synchronize", lambda: None),
        ("max_memory_allocated", lambda: 0),
    ):
        monkeypatch.setattr(torch.cuda, name, implementation)
    worker.run(
        request,
        tmp_path / "response.json",
        tmp_path,
        tmp_path / "weights",
        True,
    )
    assert calls == [{"max_instances": 512}]


def test_sam_roi_padding_prevents_official_resize_from_distorting_scale(
    tmp_path, monkeypatch
):
    from tooling.building_urban_upgrade import Producer
    import tooling.building_external_predict as external

    args = SimpleNamespace(output=tmp_path)
    plan = {
        "models": {"sampolybuild": {"name": "test"}},
        "settings": {"sam_max_instances": 512},
    }
    producer = Producer(args, plan, "sampolybuild")
    producer.checkpoint = tmp_path / "weights"
    producer.root = tmp_path
    inspected = []

    def isolated(
        checkpoint, root, rows, stage, threshold, seed, identity, **kwargs
    ):
        for row in rows:
            with rasterio.open(row["paths"]["image"]) as src:
                data = src.read()
                assert src.shape == (1024, 1024)
                assert (data[:, :32, :80] == 120).all() and not data[
                    :, 32:
                ].any()
            inspected.append(row)
        return {0: []}, 123.0

    monkeypatch.setattr(external, "isolated_sam_predict", isolated)
    assert producer([np.full((32, 80, 3), 120, np.uint8)]) == [[]]
    assert len(inspected) == 1 and producer.peak_mib == 123.0


def test_prediction_health_catches_empty_collapse_without_reference_labels():
    from tooling.building_urban_upgrade import prediction_health

    ids = np.zeros((128, 128), np.int32)
    valid = np.ones(ids.shape, bool)
    p = np.full(ids.shape, 0.9, np.float32)
    assert prediction_health(ids, p, valid)["empty_on_positive_scene"]
    p[:] = 0.05
    assert not prediction_health(ids, p, valid)["empty_on_positive_scene"]


def test_active_risk_pass_caches_work_and_rejects_roi_truncated_building(
    tmp_path, monkeypatch
):
    import tooling.building_urban_upgrade as upgrade

    dataset, results, study = synthetic_study(tmp_path / "dataset")
    args = upgrade.parser().parse_args(
        [
            "plan",
            "--scope",
            "full",
            "--dataset",
            str(dataset),
            "--results",
            str(results),
            "--study",
            str(study),
            "--output",
            str(tmp_path / "upgrade"),
            "--authorized",
        ]
    )
    _, rows, p, args.plan = upgrade.plan(args)
    scenes = PredictionCache(args.output / "cache" / "scenes")
    for index, row in enumerate(rows):
        pix = np.zeros((64, 64), np.int32)
        if index == 0:
            pix[20:28, 20:28] = 1
        scenes.put(upgrade.scene_identity(row, p, "pix2poly", "detail"), pix)
        scenes.put(
            upgrade.scene_identity(row, p, "sampolybuild", "detail"),
            np.zeros_like(pix),
        )
    calls = []

    class WholeROI:

        def __init__(self, *args):
            pass

        def __call__(self, patches):
            calls.append(len(patches))
            return [
                [
                    {
                        "rings": [
                            [
                                0,
                                0,
                                patch.shape[1],
                                0,
                                patch.shape[1],
                                patch.shape[0],
                                0,
                                patch.shape[0],
                            ]
                        ],
                        "score": 0.9,
                    }
                ]
                for patch in patches
            ]

    monkeypatch.setattr(upgrade, "Producer", WholeROI)
    upgrade.infer_risk(args)
    routed = PredictionCache(args.output / "cache" / "risk")
    ids, diagnostics = routed.get(upgrade.risk_identity(rows[0], p))
    assert diagnostics["route"]["regions"] and calls
    assert diagnostics["route"]["selected_pixels"] <= 64 * 64 * 0.25
    assert diagnostics["inference"][0]["roi_edge_or_unknown_rejected"] == 1
    assert not ids.any()
    previous = len(calls)
    upgrade.infer_risk(args)
    assert len(calls) == previous


def test_bounded_diagnostic_scopes_and_native_roi():
    from tooling.building_urban48_sources import SITES
    from tooling.building_urban_upgrade import (
        select_samples,
        roi_window,
        roi_slice,
        selected_fields,
        selected_instances,
        scene_identity,
        parser,
        ROI_SCOPES,
    )
    from geospatial_vision.building_upgrade_inference import physical_plan
    from geospatial_vision.building_external import CATALOG

    rows = [{"id": "massgis2025-" + s[0]} for s in SITES]
    smoke = select_samples(rows, "smoke")
    quick = select_samples(rows, "quick")
    assert len(smoke) == 1 and len(quick) == 4 and quick[0] == smoke[0]
    assert parser().parse_args(["all", "--scope", "smoke"]).scope == "smoke"
    for gsd in ((0.22, 0.22), (0.44, 0.44), (0.88, 0.88)):
        v = np.ones((1024, 1024), bool)
        p = np.zeros(v.shape, np.float32)
        p[700:, 700:] = 1
        roi = roi_window(v.shape, gsd, p, v)
        assert roi == roi_window(v.shape, gsd, p, v)
        assert p[roi_slice(roi)].mean() > 0
        shape = roi[2:]
        assert (
            sum(
                physical_plan(shape, gsd, target, size=size, stride=stride)[
                    "tiles"
                ]
                for target, size, stride in (
                    (0.3, 224, 168),
                    (0.6, 224, 168),
                    (0.3, 1024, 768),
                )
            )
            <= 24
        )
        row = {**smoke[0], "roi": roi, "image_sha256": "image"}
        fields = selected_fields(row, {"valid": v, "probability": p})
        assert fields["valid"].shape == tuple(shape)
        ids = selected_instances(row, p.astype(np.int32))
        assert ids.shape == tuple(shape)
        plan = {
            "models": {"pix2poly": CATALOG["pix2poly"]},
            "settings": {
                "detail_gsd_m": 0.3,
                "sam_tile": 1024,
                "guided": False,
            },
        }
        assert scene_identity(
            row, plan, "pix2poly", "detail"
        ) != scene_identity(
            {"image_sha256": "image"}, plan, "pix2poly", "detail"
        )
    roi = roi_window(v.shape, (0.44, 0.44), p, v, background=True)
    assert roi[0] == (1024 - roi[2]) // 2


def test_adaptive_model_quarantines_failed_pix_and_context():
    from geospatial_vision.building_upgrade_geometry import adaptive_sources, model_health, preserve_coverage

    v = np.ones((100, 100), bool)
    sam = np.zeros(v.shape, np.int32)
    sam[10:80, 10:80] = 1
    p = np.where(sam > 0, 0.95, 0.05).astype(np.float32)
    pix = np.zeros_like(sam)
    pix[10:15, 10:15] = 1
    context = np.ones_like(sam)
    fast = sam.copy()
    anchor, secondary, coarse, d = adaptive_sources(
        pix, sam, context, fast, p, v
    )
    assert d["anchor"] == "sam" and set(d["quarantined"]) == {"pix", "context"}
    np.testing.assert_array_equal(anchor, sam)
    assert not secondary.any() and not coarse.any()
    assert (
        "severe_semantic_undercoverage"
        in model_health(pix, p, v)["severe_flags"]
    )
    assert (
        "near_full_scene_single_object"
        in model_health(context, p, v)["severe_flags"]
    )
    kept, guard = preserve_coverage(sam, pix, p, v)
    assert guard["reverted"]
    np.testing.assert_array_equal(kept, sam)
    rgb = np.repeat(
        np.where(sam > 0, 180, 30).astype(np.uint8)[..., None], 3, axis=2
    )
    final, diag = reconstruct(
        pix, sam, context, {"probability": p, "valid": v}, rgb, (0.3, 0.3)
    )
    assert diag["source_selection"]["anchor"] == "sam"
    assert (final > 0).sum() >= 0.97 * (sam > 0).sum()


def test_only_pix_detail_scale_changes_cache_identity():
    from tooling.building_urban_upgrade import scene_identity
    from geospatial_vision.building_external import CATALOG

    p = {
        "models": {n: CATALOG[n] for n in ("pix2poly", "sampolybuild")},
        "settings": {
            "detail_gsd_m": 0.3,
            "context_gsd_m": 0.6,
            "sam_tile": 1024,
            "sam_max_instances": 512,
            "guided": False,
        },
    }
    row = {"id": "scene", "image_sha256": "digest"}
    keys = {
        (n, t): scene_identity(row, p, n, t)
        for n, t in (
            ("pix2poly", "detail"),
            ("pix2poly", "context"),
            ("sampolybuild", "detail"),
        )
    }
    p["settings"]["pix_detail_gsd_m"] = 0.44
    for (n, t), key in keys.items():
        assert (scene_identity(row, p, n, t) != key) == (
            n == "pix2poly" and t == "detail"
        )


def test_reference_diagnostic_roi_requires_complete_objects_and_real_holes():
    from tooling.building_urban_upgrade import reference_roi, roi_slice

    truth = np.zeros((512, 512), np.int32)
    valid = np.ones(truth.shape, bool)
    truth[0:40, 0:40] = 1  # clipped, must not count
    truth[100:140, 100:140] = 2
    truth[160:200, 160:200] = 3
    truth[220:290, 220:290] = 4
    truth[235:270, 235:270] = 0
    roi, inventory = reference_roi(truth, valid, (0.4, 0.4))
    assert (
        inventory["complete_core"] == 3
        and inventory["complete_courtyards"] == 1
    )
    roi2, inventory2 = reference_roi(truth, valid, (0.4, 0.4), courtyard=True)
    assert inventory2["complete_courtyards"] == 1
    assert (
        reference_roi(np.where(truth == 1, truth, 0), valid, (0.4, 0.4)) is None
    )
    valid[235:270, 235:270] = False
    assert reference_roi(truth, valid, (0.4, 0.4), courtyard=True) is None


def test_object_competition_is_identity_aware_and_requires_independent_votes():
    from geospatial_vision.building_object_competition import compete, partition_agreement

    v = np.ones((80, 80), bool)
    old = np.zeros(v.shape, np.int32)
    old[15:45, 15:55] = 1
    split = old.copy()
    split[15:45, 35:55] = 2
    p = np.where(old > 0, 0.95, 0.05).astype(np.float32)
    rgb = np.repeat(
        np.where(old > 0, 200, 30).astype(np.uint8)[..., None], 3, axis=2
    )
    fields = {"valid": v, "probability": p}
    assert partition_agreement(old, split) < partition_agreement(split, split)
    # Two scales of Pix are NOT independent evidence for a split.
    result, d = compete(
        old,
        {"pix1": ("pix", split), "pix2": ("pix", split)},
        fields,
        rgb,
        (0.4, 0.4),
    )
    np.testing.assert_array_equal(result, old)
    # Independent agreeing model family can support a complete split.
    result, d = compete(
        old,
        {"pix1": ("pix", split), "sam": ("sam", split)},
        fields,
        rgb,
        (0.4, 0.4),
    )
    assert result.max() == 2 and d["accepted"]["split"] == 1
    # Same pixel foreground, but a one-model erroneous merge must not erase IDs.
    result, d = compete(
        split,
        {"pix1": ("pix", old), "pix2": ("pix", old)},
        fields,
        rgb,
        (0.4, 0.4),
    )
    np.testing.assert_array_equal(result, split)


def test_object_competition_preserves_courtyards_and_cut_objects():
    from geospatial_vision.building_object_competition import compete

    v = np.ones((64, 64), bool)
    old = np.zeros(v.shape, np.int32)
    old[8:56, 8:56] = 1
    old[24:40, 24:40] = 0
    old[:6, :15] = 2
    bad = old.copy()
    bad[24:40, 24:40] = 1
    bad[:6, :20] = 2
    p = np.where(bad > 0, 0.95, 0.05).astype(np.float32)
    rgb = np.zeros((*v.shape, 3), np.uint8)
    result, d = compete(
        old,
        {"pix": ("pix", bad), "sam": ("sam", bad)},
        {"valid": v, "probability": p},
        rgb,
        (0.4, 0.4),
    )
    np.testing.assert_array_equal(result, old)
    assert d["rejected"]["existing_hole"] and d["rejected"]["cut_or_unknown"]


def test_native_scale_key_is_bound_to_selected_physical_plan():
    from tooling.building_urban_upgrade import scene_identity
    from geospatial_vision.building_external import CATALOG

    p = {
        "models": {"pix2poly": CATALOG["pix2poly"]},
        "settings": {
            "detail_gsd_m": 0.3,
            "context_gsd_m": 0.6,
            "sam_tile": 1024,
            "guided": False,
            "pix_scale_policy": "native",
        },
        "samples": [{"id": "scene", "pix_detail": {"target_gsd_m": 0.44}}],
    }
    assert (
        scene_identity(
            {"id": "scene", "image_sha256": "image"}, p, "pix2poly", "detail"
        )["target_gsd_m"]
        == 0.44
    )


def test_competition_quarantines_full_scene_proposal_without_losing_local_objects():
    from geospatial_vision.building_object_competition import compete

    v = np.ones((100, 100), bool)
    old = np.zeros(v.shape, np.int32)
    old[10:30, 10:30] = 1
    good = old.copy()
    good[60:80, 60:80] = 2
    p = np.where(good > 0, 0.95, 0.05).astype(np.float32)
    rgb = np.zeros((*v.shape, 3), np.uint8)
    giant = np.ones_like(old)
    result, d = compete(
        old,
        {"context": ("pix", giant), "pix": ("pix", good), "sam": ("sam", good)},
        {"valid": v, "probability": p},
        rgb,
        (0.4, 0.4),
    )
    assert d["input_rejections"]["context"]["near_full_scene_object"] == 1
    assert result.max() == 2 and d["accepted"]["addition"] == 1
    assert np.array_equal(result > 0, good > 0)


def test_local_reconstruction_preserves_unrelated_objects_and_splits_with_peer():
    from geospatial_vision.building_local_reconstruction import local_reconstruct, seeded_partition

    v = np.ones((96, 128), bool)
    base = np.zeros(v.shape, np.int32)
    base[10:40, 10:60] = 1
    base[55:80, 80:110] = 2
    split = base.copy()
    split[10:40, 35:60] = 3
    p = np.where(base > 0, 0.95, 0.05).astype(np.float32)
    rgb = np.repeat(
        np.where(base > 0, 180, 30).astype(np.uint8)[..., None], 3, axis=2
    )
    result, d = local_reconstruct(
        base,
        {"pix": ("pix", split), "sam": ("sam", split)},
        {"valid": v, "probability": p},
        rgb,
        (0.4, 0.4),
    )
    assert result.max() == 3 and sum(d["accepted"].values()) >= 1
    assert result[20, 20] != result[20, 45]
    assert result[60, 90] == result[70, 100] > 0
    np.testing.assert_array_equal(result > 0, base > 0)
    single, _ = local_reconstruct(
        base,
        {"p1": ("pix", split), "p2": ("pix", split)},
        {"valid": v, "probability": p},
        rgb,
        (0.4, 0.4),
    )
    np.testing.assert_array_equal(single, base)
    part = np.zeros((30, 50), np.int32)
    part[:, :25] = 1
    part[:, 25:] = 2
    candidates = seeded_partition(
        np.ones(part.shape, bool),
        {"pix": [part], "sam": [part]},
        np.full(part.shape, 0.9, np.float32),
        np.zeros(part.shape, np.float32),
    )
    assert candidates and candidates[0].max() == 2 and candidates[0].all()


def test_local_optimization_recovers_observed_color_distinct_courtyard():
    from geospatial_vision.building_local_reconstruction import optimize_local_geometry

    ids = np.zeros((80, 80), np.int32)
    ids[10:70, 10:70] = 1
    hole = ids.copy()
    hole[30:50, 30:50] = 0
    v = np.ones(ids.shape, bool)
    p = np.where(hole > 0, 0.95, 0.05).astype(np.float32)
    rgb = np.full((*v.shape, 3), 30, np.uint8)
    rgb[ids > 0] = [200, 180, 160]
    rgb[30:50, 30:50] = [30, 130, 40]
    boundary, court, d = optimize_local_geometry(
        ids,
        {"pix": ("pix", hole), "sam": ("sam", hole)},
        {"valid": v, "probability": p},
        rgb,
        (0.4, 0.4),
    )
    assert boundary[35, 35] > 0 and not court[30:50, 30:50].any()
    assert d["courtyards"]["recovered"] == 1 and topology(court > 0) == (1, 1)
    # One family duplicated at different scales cannot independently confirm shadow.
    rgb[ids > 0] = [200, 180, 160]
    rgb[30:50, 30:50] = [100, 90, 80]
    _, shadow, d = optimize_local_geometry(
        ids,
        {"p1": ("pix", hole), "p2": ("pix", hole)},
        {"valid": v, "probability": p},
        rgb,
        (0.4, 0.4),
    )
    assert shadow[35, 35] > 0 and d["courtyards"]["shadow_or_evidence"] >= 1


def test_courtyard_sampling_uses_same_eight_connected_background_as_metric():
    from tooling.building_urban_upgrade import reference_roi
    from geospatial_vision.building_urban_metrics import urban_score

    truth = np.zeros((128, 128), np.int32)
    truth[20:100, 20:100] = 1
    truth[40:80, 40:80] = 0
    # Diagonal zero-pixel chain connects the apparent hole to exterior.
    for k in range(20, 41):
        truth[k, k] = 0
    v = np.ones(truth.shape, bool)
    assert (
        reference_roi(truth, v, (0.4, 0.4), courtyard=True, legacy_holes=True)
        is not None
    )
    assert reference_roi(truth, v, (0.4, 0.4), courtyard=True) is None
    truth[20:40, 20:40] = 1
    roi, inventory = reference_roi(truth, v, (0.4, 0.4), courtyard=True)
    assert inventory["evaluation_courtyard_reference"] == 1
    assert (
        urban_score(truth, truth, v, (0.4, 0.4), core_area_m2=15)[
            "courtyard_preserved"
        ]
        == 1
    )


def test_adaptive_scale_plan_respects_source_resolution_and_roof_span():
    from geospatial_vision.building_local_reconstruction import physical_scale_targets

    p = np.zeros((512, 512), np.float32)
    v = np.ones(p.shape, bool)
    p[20:50, 20:50] = 0.95
    small = physical_scale_targets(p, v, (0.4, 0.4))
    p[100:500, 100:500] = 0.95
    p[20:50, 20:50] = 0
    large = physical_scale_targets(p, v, (0.4, 0.4))
    assert small["detail"] >= 0.4 and large["detail"] > small["detail"]
    assert large["context"] > small["context"] and large["detail"] <= 0.8
