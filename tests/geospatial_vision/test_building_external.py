import json
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from geospatial_vision.building_external import (
    CATALOG,
    windows,
    coco_polygons,
    native_instances,
    write_prediction,
    read_prediction,
    match_instances,
    supported_instances,
    vector_consensus,
)


def record(x0, y0, x1, y1, score=1.0):
    return {"rings": [[x0, y0, x1, y0, x1, y1, x0, y1]], "score": score}


def test_windows_cover_native_shape():
    a = np.zeros((509, 711), bool)
    for y, x, h, w in windows(a.shape, 224, 168):
        a[y : y + h, x : x + w] = True
    assert a.all()
    assert windows((32, 64), 512, 384) == [(0, 0, 32, 64)]


def test_native_instances_conflict_and_invalid():
    ids, d = native_instances(
        [
            record(0, 0, 10, 10, 0.9),
            record(8, 0, 18, 10, 0.8),
            {"rings": [[0, 0, 8, 8, 0, 8, 8, 0]], "score": 0.7},
        ],
        (20, 20),
    )
    assert d["accepted"] == 2 and d["invalid_rings"] == 1
    assert d["overlap_pixels_counted_with_multiplicity"] == 20
    assert (ids == 1).sum() == 100 and (ids == 2).sum() == 80
    assert ids[3, 9] == 1 and ids[3, 11] == 2
    with pytest.raises(ValueError, match="identity"):
        coco_polygons([{"image_id": "wrong", "segmentation": []}], "right")


def test_matching_support_and_consensus():
    a = np.zeros((32, 32), np.int32)
    b = a.copy()
    a[2:12, 2:12] = 1
    a[16:24, 2:12] = 2
    b[2:12, 3:13] = 1
    b[16:24, 16:24] = 2
    field = {
        "valid": np.ones(a.shape, bool),
        "probability": np.zeros(a.shape, np.float32),
    }
    field["probability"][b == 2] = 0.9
    assert match_instances(a, b) == [
        {"primary": 1, "secondary": 1, "iou": 90 / 110}
    ]
    assert not supported_instances(a, field).any()
    out, d = vector_consensus(a, b, field)
    assert d["matched"] == 1 and d["added"] == 1
    assert (out == 1).sum() == 100 and not out[18, 3] and out[18, 18] > 0


@pytest.mark.parametrize("name", ["unibuild", "sampolybuild", "pix2poly"])
def test_prediction_native_receipt_and_tamper(tmp_path, name):
    source = tmp_path / "source.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=32,
        height=24,
        count=3,
        dtype="uint8",
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, 1, 1),
    ) as dst:
        dst.write(np.ones((3, 24, 32), np.uint8))
    identity = {
        "name": name,
        "revision": CATALOG[name]["revision"],
        "checkpoint_sha256": "a" * 64,
    }
    payload = (
        np.full((24, 32), 0.7, np.float32)
        if name == "unibuild"
        else [record(2, 2, 10, 10)]
    )
    path = tmp_path / "pred"
    m = write_prediction(
        path, source, name, payload, identity, {"split": "validation"}
    )
    field, ids, receipt = read_prediction(path, source, name)
    assert receipt == m and field["valid"].all()
    if ids is not None:
        assert (ids > 0).sum() == 64 and field["probability"].sum() == 64
    else:
        np.testing.assert_allclose(field["probability"], 0.7)
    with (path / m["data"]).open("ab") as out:
        out.write(b"changed")
    with pytest.raises(ValueError, match="provenance"):
        read_prediction(path, source, name)


def test_candidate_grid_no_fake_model():
    from tooling.building_external_study import recipes

    r = recipes(["unibuild", "sampolybuild", "pix2poly"])
    assert r[0]["name"] == "baseline" and len(r) == 53
    assert sum(x["kind"] == "corroborated_additive" for x in r) == 1
    assert any(x["kind"] == "consensus" for x in r)
    assert all(
        x["name"] in ("baseline", "unibuild") for x in recipes(["unibuild"])
    )


def test_unibuild_export_probability_gate():
    from tooling.building_unibuild_export import parity

    p = np.full((1, 1, 512, 512), 0.8, np.float32)
    assert parity(p, p + 0.0001)["passed"]
    with pytest.raises(ValueError, match="parity"):
        parity(p, p - 0.01)
    p[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        parity(p, p)


def test_native_export_keeps_original_grid(tmp_path):
    from tooling.building_external_study import export_native

    src = tmp_path / "source.tif"
    transform = from_origin(500000, 4500000, 2, 2)
    with rasterio.open(
        src,
        "w",
        driver="GTiff",
        width=32,
        height=24,
        count=3,
        dtype="uint8",
        crs="EPSG:32617",
        transform=transform,
    ) as dst:
        dst.write(np.ones((3, 24, 32), np.uint8))
    ids = np.zeros((24, 32), np.int32)
    ids[2:8, 4:10] = 1
    fields = {
        "valid": np.ones(ids.shape, bool),
        "probability": (ids > 0).astype(np.float32),
    }
    path = tmp_path / "result"
    export_native(
        path,
        {"paths": {"image": src}},
        ids,
        fields,
        {"kind": "native_instances"},
    )
    with rasterio.open(path / "instances.tif") as ds:
        assert ds.transform == transform and ds.crs.to_epsg() == 32617
        np.testing.assert_array_equal(ds.read(1), ids)
    assert not (path / "probability.tif").exists()
    data = json.loads((path / "footprints.json").read_text())
    assert (
        data["coordinate_space"] == "native_crs"
        and data["features"][0]["properties"]["instance_id"] == 1
    )


def test_pix_encoder_cache_reuses_only_same_image_and_restores():
    import torch
    from torch import nn
    from geospatial_vision.building_pix2poly import cached_encoder

    class Encoder(nn.Module):

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return x * 2

    class Decoder(nn.Module):

        def predict(self, features, tokens):
            return features + tokens, features

    class Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.encoder = Encoder()
            self.decoder = Decoder()

        def predict(self, x, tokens):
            return self.decoder.predict(self.encoder(x), tokens)

    model = Model().eval()
    x = torch.ones(1, 2)
    t = torch.ones(1, 2)
    with torch.no_grad():
        expected = model.predict(x, t)
        model.encoder.calls = 0
        with cached_encoder(model, x):
            for _ in range(4):
                actual = model.predict(x, t)
                torch.testing.assert_close(actual[0], expected[0])
            assert model.encoder.calls == 1
            with pytest.raises(ValueError, match="another image"):
                model.predict(x.clone(), t)
        model.predict(x, t)
        assert model.encoder.calls == 2
        with pytest.raises(RuntimeError):
            with cached_encoder(model, x):
                raise RuntimeError("test")
        assert model.predict.__func__ is Model.predict


def test_pix_variant_config_capacity():
    from types import SimpleNamespace
    from geospatial_vision.building_pix2poly import configure_variant

    c = SimpleNamespace(
        INPUT_HEIGHT=224, INPUT_WIDTH=224, PATCH_SIZE=8, NUM_BINS=224
    )
    configure_variant(c, "whu")
    assert (c.N_VERTICES, c.MAX_LEN, c.generation_steps) == (144, 290, 289)
    configure_variant(c, "spacenet")
    assert (c.N_VERTICES, c.MAX_LEN, c.generation_steps) == (192, 386, 385)


def test_additive_fusion_never_filters_primary_or_clips_secondary():
    from geospatial_vision.building_external import additive_instances

    a = np.zeros((32, 32), np.int32)
    b = a.copy()
    a[1:8, 1:8] = 1
    b[5:12, 5:12] = 1
    b[16:22, 16:22] = 2
    b[24:28, 24:28] = 3
    fields = {
        "valid": np.ones(a.shape, bool),
        "probability": np.zeros(a.shape, np.float32),
    }
    fields["probability"][b == 1] = 0.9
    fields["probability"][b == 2] = 0.9
    ids, diag = additive_instances(a, b, fields)
    assert np.array_equal(ids[a > 0], a[a > 0])
    assert diag == {
        "added": 1,
        "overlap_rejected": 1,
        "unsupported": 1,
        "small": 0,
        "primary_preserved": True,
    }
    assert (ids == 2).sum() == 36 and ids[10, 10] == 0


def test_transfer_grid_keeps_same_architecture_checkpoints_distinct():
    from tooling.building_transfer_study import recipe_grid

    grid = recipe_grid(["pix-inria", "pix-spacenet", "pix-whu"])
    assert len(grid) == 22 and grid[0]["name"] == "baseline"
    assert {r["name"] for r in grid if r["kind"] == "native_instances"} == {
        "pix-inria",
        "pix-spacenet",
        "pix-whu",
    }


def test_sam_prediction_configuration_is_single_device():
    from types import SimpleNamespace
    from tooling.building_external_predict import sam_single_device_config

    roi = SimpleNamespace(multi_process=True)
    cfg = SimpleNamespace(
        datamodule_cfg={
            "predict_loader": {
                "batch_size": 6,
                "num_workers": 2,
                "persistent_workers": True,
            }
        },
        trainer_cfg={"strategy": "ddp", "devices": [0, 1]},
        model_cfg=SimpleNamespace(panoptic_head=SimpleNamespace(roi_head=roi)),
    )
    sam_single_device_config(cfg)
    assert cfg.datamodule_cfg["predict_loader"] == {
        "batch_size": 1,
        "num_workers": 0,
        "persistent_workers": False,
        "pin_memory": False,
    }
    assert (
        cfg.trainer_cfg["devices"] == [0]
        and cfg.trainer_cfg["strategy"] == "auto"
    )
    assert not cfg.trainer_cfg["enable_checkpointing"] and not roi.multi_process


class _UnsupportedCheckpointMetadata:

    def __reduce__(self):
        return eval, ("'unsupported metadata'",)


@pytest.mark.parametrize("legacy_alias", [False, True])
def test_unibuild_restricted_numpy_scalar_checkpoint(tmp_path, legacy_alias):
    import torch
    import zipfile
    from geospatial_vision.building_unibuild_checkpoint import load_unibuild_state

    original = tmp_path / "original.pth"
    torch.save(
        {
            "state_dict": {"weight": torch.arange(4)},
            "metric": np.float64(0.85),
            "loss": np.float32(0.1),
            "epoch": np.int64(9),
        },
        original,
    )
    path = original
    if legacy_alias:
        path = tmp_path / "legacy.pth"
        with (
            zipfile.ZipFile(original) as source,
            zipfile.ZipFile(path, "w") as target,
        ):
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename.endswith("/data.pkl"):
                    old = (
                        b"cnumpy._core.multiarray"
                        + bytes([10])
                        + b"scalar"
                        + bytes([10])
                    )
                    legacy = (
                        b"cnumpy.core.multiarray"
                        + bytes([10])
                        + b"scalar"
                        + bytes([10])
                    )
                    data = data.replace(old, legacy)
                    assert legacy in data
                target.writestr(item, data)
    before = set(torch.serialization.get_safe_globals())
    state = load_unibuild_state(path)
    torch.testing.assert_close(state["weight"], torch.arange(4))
    assert (
        set(state) == {"weight"}
        and set(torch.serialization.get_safe_globals()) == before
    )


def test_unibuild_rejects_unknown_globals_and_non_tensor_state(tmp_path):
    import torch
    from geospatial_vision.building_unibuild_checkpoint import load_unibuild_state

    path = tmp_path / "unknown.pth"
    torch.save(
        {
            "state_dict": {"w": torch.ones(1)},
            "metadata": _UnsupportedCheckpointMetadata(),
        },
        path,
    )
    before = set(torch.serialization.get_safe_globals())
    with pytest.raises(
        Exception, match="Unsupported global|not an allowed global"
    ):
        load_unibuild_state(path)
    assert set(torch.serialization.get_safe_globals()) == before
    torch.save({"state_dict": {"w": 1}}, path)
    with pytest.raises(ValueError, match="tensor-only"):
        load_unibuild_state(path)


def test_holdout_protocol_and_source_review(tmp_path, monkeypatch):
    from geospatial_vision import building_holdout as h
    from geospatial_vision.building_dataset import canonical_sha

    monkeypatch.setattr(h, "code_hash", lambda: "code")
    dataset = {
        "fingerprint": "dataset",
        "samples": [{"split": "test", "group": "scene"}],
    }
    models = {
        n: {"model": {"name": n}, "settings": {"device": "cuda"}, "sha256": n}
        for n in h.MODELS
    }
    plan = h.seal(dataset, [{"id": "a"}, {"id": "b"}], models)
    assert plan["source_audit"]["status"] == "unverified_training_overlap"
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(plan))
    assert h.read_protocol(path, dataset) == plan
    h.check_model(plan, {"name": "pix2poly"}, {"device": "cuda"})
    with pytest.raises(ValueError, match="runtime"):
        h.check_model(plan, {"name": "pix2poly"}, {"device": "cpu"})
    plan["modes"] = {}
    plan["sha256"] = canonical_sha(
        {k: v for k, v in plan.items() if k != "sha256"}
    )
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="protocol"):
        h.read_protocol(path, dataset)
    with pytest.raises(ValueError, match="every test"):
        h.source_audit(
            dataset, {"dataset_fingerprint": "dataset", "groups": {}}
        )


def test_sam_empty_results_require_complete_observed_coverage(tmp_path):
    from tooling.building_external_predict import verified_sam_results

    path = tmp_path / "results.json"
    assert verified_sam_results(path, {"a", "b"}, ["b", "a"], 0) == []
    with pytest.raises(ValueError, match="exactly once"):
        verified_sam_results(path, {"a", "b"}, ["a", "a"], 0)
    path.write_text(json.dumps([{"image_id": "a"}]))
    assert verified_sam_results(path, {"a", "b"}, ["a", "b"], 1) == [
        {"image_id": "a"}
    ]
    with pytest.raises(ValueError, match="coverage"):
        verified_sam_results(path, {"a", "b"}, ["a", "b"], 0)


def test_corroborated_additions_preserve_primary_and_reject_unconfirmed_objects():
    from geospatial_vision.building_external import corroborated_additions

    a = np.zeros((24, 32), np.int32)
    fast = a.copy()
    sam = a.copy()
    a[2:8, 2:8] = 1
    fast[2:8, 2:14] = 1
    sam[2:8, 8:14] = 1  # possible existing-building extension
    fast[12:18, 2:8] = 2
    sam[12:18, 2:8] = 2  # corroborated disjoint object
    sam[12:18, 12:18] = 3  # no semantic instance corroboration
    fast[12:18, 22:28] = 3
    sam[12:18, 22:28] = 4  # low probability evidence
    p = np.full(a.shape, 0.95, np.float32)
    p[12:18, 22:28] = 0.4
    out, d = corroborated_additions(
        a, fast, sam, {"valid": np.ones_like(a, bool), "probability": p}
    )
    assert np.array_equal(out[a > 0], a[a > 0])
    assert d["added"] == 1 and d["unsupported"] == 1
    assert d["secondary_objects_without_corroboration"] == 2
    assert (out[12:18, 2:8] > 0).all()
    assert not out[2:8, 8:14].any()
    assert not out[12:18, 12:18].any()
    assert not out[12:18, 22:28].any()


def test_shape_consensus_changes_only_supported_boundary_and_preserves_neighbors():
    from geospatial_vision.building_shape_consensus import refine_shapes

    a = np.zeros((24, 24), np.int32)
    b = a.copy()
    a[3:13, 3:13] = 1
    b[3:13, 4:14] = 1
    a[16:22, 16:22] = 2
    b[16:22, 16:22] = 2
    valid = np.ones_like(a, bool)
    p = np.full(a.shape, 0.5, np.float32)
    p[3:13, 3] = 0.1
    p[3:13, 13] = 0.9
    result, d = refine_shapes(a, b, {"valid": valid, "probability": p})
    np.testing.assert_array_equal(result, b)
    assert d["shape_replacements"] == 1
    p[3:13, 3] = 0.8
    result, d = refine_shapes(a, b, {"valid": valid, "probability": p})
    np.testing.assert_array_equal(result, a)
    assert d["shape_weak_evidence"] == 1


@pytest.mark.parametrize("name", ["unibuild", "pix2poly"])
def test_external_partial_source_support_and_reference_unknown(tmp_path, name):
    from geospatial_vision.building_external import source_rgb
    from geospatial_vision.building_study import score_fields

    source = tmp_path / "source.tif"
    valid = np.ones((32, 32), bool)
    valid[:4] = False
    profile = dict(
        driver="GTiff",
        width=32,
        height=32,
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, 1, 1),
    )
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            source, "w", **profile, count=3, dtype="uint8"
        ) as dst:
            dst.write(np.full((3, 32, 32), 100, np.uint8))
            dst.write_mask(valid.astype(np.uint8) * 255)
    assert not source_rgb(source)[:4].any()
    identity = {
        "name": name,
        "revision": CATALOG[name]["revision"],
        "checkpoint_sha256": "a" * 64,
    }
    payload = (
        np.full((32, 32), 0.7, np.float32)
        if name == "unibuild"
        else [record(0, 0, 16, 16)]
    )
    write_prediction(tmp_path / "pred", source, name, payload, identity, {})
    fields, ids, _ = read_prediction(tmp_path / "pred", source, name)
    assert (
        np.array_equal(fields["valid"], valid)
        and (fields["probability"][~valid] == -1).all()
    )
    if ids is not None:
        assert not ids[:4].any()
        labels = np.where(ids > 0, 1, 0).astype(np.uint8)
        labels[:8] = 255
        label_path = tmp_path / "labels.tif"
        with rasterio.open(
            label_path, "w", **profile, count=1, dtype="uint8", nodata=255
        ) as dst:
            dst.write(labels, 1)
        metrics, observed = score_fields(
            fields, {"paths": {"labels": label_path}}, instance_override=ids
        )
        assert not observed[:8].any() and metrics["classes"][1]["f1"] == 1.0


def test_resumable_sample_cache_checks_identity_and_bytes(tmp_path):
    from geospatial_vision.building_study_cache import open_workspace, save_sample, load_sample

    row = {"id": "a", "group": "g", "region": "r"}
    base = {
        "valid": np.ones((4, 4), bool),
        "probability": np.ones((4, 4), np.float32),
    }
    record = {"sample_id": "a", "group": "g", "region": "r", "metrics": {}}
    root, sha = open_workspace(tmp_path / "work", {"dataset": "x"}, False)
    save_sample(root, 0, sha, row, base, [record], [], [])
    assert open_workspace(root, {"dataset": "x"}, True)[1] == sha
    receipt, actual = load_sample(root, 0, sha, row, 1, arrays=True)
    np.testing.assert_array_equal(actual["probability"], base["probability"])
    with pytest.raises(ValueError, match="identity"):
        open_workspace(root, {"dataset": "y"}, True)
    with (root / "sample-000000" / "baseline.npz").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="bytes"):
        load_sample(root, 0, sha, row, 1)


def test_multiregion_launcher_verifies_original_checkpoint(tmp_path):
    from tooling.building_multiregion import reference_identity, find_weights
    from geospatial_vision.building_dataset import canonical_sha
    from imagery.store import file_sha256

    weights = tmp_path / "model.pt"
    weights.write_bytes(b"known")
    bundle = tmp_path / "unibuild-full"
    bundle.mkdir()
    model = {"name": "unibuild", "checkpoint_sha256": file_sha256(weights)}
    m = {
        "model": model,
        "settings": {
            "checkpoint_loading": "weights_only",
            "split": "validation",
        },
    }
    m["sha256"] = canonical_sha(m)
    (bundle / "manifest.json").write_text(json.dumps(m))
    assert reference_identity(tmp_path, "unibuild")[0] == model
    assert (
        find_weights(tmp_path, model["checkpoint_sha256"]) == weights.resolve()
    )
    with pytest.raises(ValueError, match="SHA-256"):
        find_weights(tmp_path, "wrong", weights)


def test_sam_polygon_output_avoids_upstream_parent_path_replacement():
    from types import SimpleNamespace
    from tooling.building_external_predict import sam_polygon_output_config

    evaluator = {
        "type": "CocoMetric",
        "result_pth": "data/building-multiregion-results/sam-work/results.json",
        "evaluate": False,
        "score_thr": 0.3,
        "result_type": ["mask", "polygon"],
    }
    original = dict(evaluator)
    cfg = SimpleNamespace(
        model_cfg=SimpleNamespace(
            hyperparameters=SimpleNamespace(
                evaluator={"predict_evaluator": evaluator}
            )
        )
    )
    assert sam_polygon_output_config(cfg) is cfg
    assert evaluator == {**original, "result_type": ["polygon"]}
    evaluator["evaluate"] = True
    with pytest.raises(ValueError, match="inference-only"):
        sam_polygon_output_config(cfg)


def test_isolated_sam_batch_starts_fresh_worker_and_verifies_response(
    tmp_path, monkeypatch
):
    import sys
    from tooling import building_external_predict as p
    from geospatial_vision.building_dataset import canonical_sha

    calls = []

    def fake_run(command, *, cwd, check):
        assert command[0] == sys.executable and command[1].endswith(
            "building_sam_worker.py"
        )
        assert check and cwd == tmp_path
        request = Path(command[command.index("--request") + 1])
        response = Path(command[command.index("--response") + 1])
        job = json.loads(request.read_text(encoding="utf-8"))
        assert job["sha256"] == canonical_sha(
            {k: v for k, v in job.items() if k != "sha256"}
        )
        calls.append(job)
        value = {
            "request_sha256": job["sha256"],
            "predictions": {str(r["index"]): [] for r in job["rows"]},
            "peak_torch_allocated_mib": 12.0,
        }
        value["sha256"] = canonical_sha(value)
        response.write_text(json.dumps(value), encoding="utf-8")

    from pathlib import Path

    monkeypatch.setattr(p.subprocess, "run", fake_run)
    for i in range(2):
        stage = tmp_path / str(i)
        stage.mkdir()
        rows = [
            {
                "index": i,
                "paths": {"image": tmp_path / "rgb.tif"},
                "image_sha256": "a" * 64,
            }
        ]
        result, peak = p.isolated_sam_predict(
            tmp_path / "weights",
            tmp_path,
            rows,
            stage,
            0.3,
            731 + i,
            {"name": "sampolybuild"},
        )
        assert result == {i: []} and peak == 12.0
    assert len(calls) == 2 and calls[0]["sha256"] != calls[1]["sha256"]


def test_reference_density_strata_preserve_all_samples():
    from tooling.building_urban_audit import density_stratum, subset_ids

    rows = [
        {"sample_id": str(i), "stratum": density_stratum(v, 1000)}
        for i, v in enumerate((0, 1, 10, 50, 200))
    ]
    s = subset_ids(rows)
    assert s["all"] == set("01234")
    assert s["all_positive"] == set("1234")
    assert s["reference_coverage_ge_5pct"] == set("34")
    assert s["no_reference_buildings"] == {"0"}
    assert s["dense"] == {"4"}
    with pytest.raises(ValueError):
        density_stratum(0, 0)


def test_reference_strata_background_reports_false_positives_not_building_f1(
    tmp_path,
):
    from tooling.building_urban_audit import metrics
    from geospatial_vision.building_study import score_fields

    path = tmp_path / "reference.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=1,
        dtype="uint8",
        transform=from_origin(500000, 4500000, 1, 1),
        crs="EPSG:32617",
    ) as dst:
        dst.write(np.zeros((32, 32), np.uint8), 1)
    prob = np.zeros((32, 32), np.float32)
    prob[0:4, 0:4] = 1
    m, _ = score_fields(
        {"valid": np.ones_like(prob, bool), "probability": prob},
        {"paths": {"labels": path}},
    )
    r = metrics([{"region": "r", "group": "g", "metrics": m}])
    assert (
        r["pixel_f1"] is None
        and r["object50"] is None
        and r["balanced"] is None
    )
    assert r["background_false_positive_pixels"] == 16
    assert r["background_false_positive_rate"] == 16 / 1024
    assert r["unmatched_objects_per_chip"] == 1.0
