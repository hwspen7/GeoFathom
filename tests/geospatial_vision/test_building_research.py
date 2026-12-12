"""Frozen split integrity, real adaptation/export and operator study lifecycle.

Compact numerical fixtures verify behavior; their scores are never public-data accuracy.
"""

import copy
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from imagery.raster import RasterError
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, freeze_dataset, load_dataset, audit_dataset
from geospatial_vision.building_research_store import package_dataset, import_dataset_package


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    rows = []
    for index in range(6):
        split = ("train", "validation", "test")[index // 2]
        image, label, instances = (
            root / f"image-{index}.tif",
            root / f"labels-{index}.tif",
            root / f"instances-{index}.tif",
        )
        rgb = np.full((3, 64, 64), 10 + index, np.uint8)
        rgb[0] = 0
        rgb[0, 16:48, 16:48] = 255
        ids = np.zeros((64, 64), np.int32)
        ids[16:48, 16:32] = 1
        ids[16:48, 32:48] = 2
        profile = dict(
            driver="GTiff",
            width=64,
            height=64,
            crs="EPSG:32617",
            transform=from_origin(500000 + index * 10000, 4500000, 1, 1),
        )
        for path, values in (
            (image, rgb),
            (label, (ids > 0).astype(np.uint8)[None]),
            (instances, ids[None]),
        ):
            with rasterio.open(
                path, "w", **profile, count=values.shape[0], dtype=values.dtype
            ) as dst:
                dst.write(values)
        row = {
            "id": f"scene-{index}",
            "region": split + "-city",
            "group": f"source-{index}",
            "split": split,
            "coordinate_space": "georeferenced",
            "image": image.name,
            "labels": label.name,
            "instances": instances.name,
        }
        for key, path in (
            ("image", image),
            ("labels", label),
            ("instances", instances),
        ):
            row[key + "_sha256"] = file_sha256(path)
        rows.append(row)
    path = freeze_dataset(
        root, rows, provenance={"source": "numerical regression fixture"}
    )
    monkeypatch.setenv(
        "GEOFATHOM_BUILDING_DATASETS_DIR", str(tmp_path / "catalog")
    )
    monkeypatch.setenv(
        "GEOFATHOM_BUILDING_RESEARCH_RESULTS_DIR", str(tmp_path / "runs")
    )
    monkeypatch.setenv("GEOFATHOM_VISION_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv(
        "GEOFATHOM_DATABASE_PATH", str(tmp_path / "projects.sqlite")
    )
    monkeypatch.setenv("GEOFATHOM_MODEL_ADMIN_TOKEN", "building-research-test")
    monkeypatch.setenv("GEOFATHOM_VISION_DEVICE", "cpu")
    monkeypatch.setenv("GEOFATHOM_RASTER_ISOLATE", "0")
    return path


@pytest.fixture
def models(dataset):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("safetensors")
    from geospatial_vision.building_training import make_network, export_model
    from geospatial_vision.semantic import model_directory

    root = model_directory()
    root.mkdir()
    torch.manual_seed(73)
    torch.set_num_threads(2)
    manifest = {
        "task": "building_extraction",
        "architecture": "compact_unet",
        "classes": ["background", "building"],
        "bands": [1, 2, 3],
        "tile_size": 128,
        "halo": 16,
        "input_scale": 255.0,
        "mean": [0, 0, 0],
        "std": [1, 1, 1],
        "output_type": "binary_logits",
        "output_channels": 3,
        "output_channel": 0,
        "boundary_channel": 1,
        "distance_channel": 2,
    }
    network = make_network("compact_unet")
    for index, identifier in enumerate(
        ("numerical-base", "numerical-alternative")
    ):
        with torch.no_grad():
            network.segmentation_head.bias[0] += index * 0.2
        directory = root / identifier
        export_model(network, directory, manifest)
        for name, suffix in (
            ("model.onnx", ".onnx"),
            ("model.json", ".json"),
            ("model.safetensors", ".safetensors"),
        ):
            (directory / name).replace(root / (identifier + suffix))
        directory.rmdir()
    return ["numerical-base", "numerical-alternative"]


@pytest.mark.parametrize("shared", ["region", "group"])
def test_cross_split_regions_and_source_scenes_are_rejected(dataset, shared):
    definition = json.loads(dataset.read_text())
    definition["samples"][-1][shared] = definition["samples"][0][shared]
    definition["fingerprint"] = canonical_sha(
        {k: v for k, v in definition.items() if k != "fingerprint"}
    )
    with pytest.raises(RasterError, match="leakage"):
        audit_dataset(definition, dataset.parent)


def test_source_bytes_and_assignments_are_frozen(dataset):
    value = load_dataset(dataset)
    assert value["counts"] == {"train": 2, "validation": 2, "test": 2}
    image = value["samples"][0]["paths"]["image"]
    with image.open("ab") as out:
        out.write(b"changed")
    with pytest.raises(RasterError, match="SHA-256"):
        load_dataset(dataset)


def test_duplicate_images_and_escaping_sources_are_rejected(dataset):
    definition = json.loads(dataset.read_text())
    row = definition["samples"][-1]
    row["image"] = definition["samples"][0]["image"]
    row["image_sha256"] = definition["samples"][0]["image_sha256"]
    with pytest.raises(RasterError, match="Duplicate image"):
        audit_dataset(definition, dataset.parent)
    row["image"] = "../outside.tif"
    with pytest.raises(RasterError, match="inside"):
        audit_dataset(definition, dataset.parent)


def test_dataset_package_rejects_zip_traversal_and_preserves_fingerprint(
    dataset, tmp_path
):
    package = tmp_path / "study.zip"
    package_dataset(dataset, package)
    result = import_dataset_package(package)
    assert result["id"] == load_dataset(dataset)["fingerprint"]
    assert import_dataset_package(package)["id"] == result["id"]
    malformed = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(malformed, "w") as archive:
        archive.writestr("../escaped", b"bad")
        archive.writestr("dataset.json", dataset.read_bytes())
    with pytest.raises(RasterError, match="unsafe"):
        import_dataset_package(malformed)
    assert not (tmp_path / "escaped").exists()


@pytest.mark.parametrize("enhanced", [False, True])
def test_real_decoder_adaptation_never_reads_test_samples_and_exports_verified_heads(
    dataset, models, monkeypatch, tmp_path, enhanced
):
    from geospatial_vision import building_training as training

    original = training.load_sample
    seen = []

    def checked(row, config):
        assert row["split"] != "test"
        seen.append(row["split"])
        return original(row, config)

    monkeypatch.setattr(training, "load_sample", checked)
    output = tmp_path / "fitted"
    result = training.train_model(
        dataset,
        {
            "initial_model_id": models[0],
            "mode": "decoder",
            "epochs": 4,
            "enhanced_training": enhanced,
            "objective": "hard_examples" if enhanced else "standard",
            "batch_size": 2,
            "learning_rate": 0.01,
        },
        output,
    )
    assert set(seen) == {"train", "validation"}
    assert result["test_used_for_training"] is False
    assert (
        result["selected_validation_loss"] <= result["initial_validation_loss"]
    )
    assert result["onnx_parity"]["passed"]
    assert result["parameters"]["objective"] == (
        "hard_examples" if enhanced else "standard"
    )
    assert result["trainable_parameters"] > 1000
    metadata = json.loads((output / "model.json").read_text())
    assert (
        metadata["boundary_channel"] == 1 and metadata["distance_channel"] == 2
    )
    from geospatial_vision.building_research_store import install_training_model

    installed = install_training_model(output, "adapted-numerical")
    assert installed["installed"]
    with pytest.raises(RasterError, match="exists"):
        install_training_model(output, "adapted-numerical")


def test_selection_receipt_is_frozen_before_any_test_image_is_predicted(
    dataset, models, monkeypatch, tmp_path
):
    from geospatial_vision import building_study as study

    original = study.predict_image
    audit = load_dataset(dataset)
    test_paths = {
        row["paths"]["image"]
        for row in audit["samples"]
        if row["split"] == "test"
    }
    receipts = []

    def checked(path, identifier, **kwargs):
        if path in test_paths:
            files = list(tmp_path.glob(".comparison-*/selection.json"))
            assert len(files) == 1
            receipt = json.loads(files[0].read_text())
            assert receipt["test_used_for_selection"] is False
            assert identifier in receipt["calibration"]
            assert (
                receipt["calibration"][identifier]["validation_pixels"]
                == 2 * 64 * 64
            )
            receipts.append(receipt["sha256"])
        return original(path, identifier, **kwargs)

    monkeypatch.setattr(study, "predict_image", checked)
    output = tmp_path / "comparison"
    result = study.compare_models(dataset, models, output)
    assert receipts and len(set(receipts)) == 1
    assert result["model_ranking_source"] == "validation only"
    assert result["test_evaluated"] and len(result["test"]) == 2
    assert result["selection"]["sha256"] == receipts[0]
    assert (
        result["selection"]["paired_baseline"]["probability_threshold"] == 0.5
    )
    for model in models:
        assert (
            result["test"][model]["paired_qualification"]["status"]
            == "insufficient_evidence"
        )
        assert len(result["test"][model]["fixed_baseline"]["records"]) == 2


@pytest.mark.parametrize("isolate", ["0", "1"])
def test_managed_training_download_install_and_project_isolation(
    dataset, models, tmp_path, monkeypatch, isolate
):
    from fastapi.testclient import TestClient
    from core.main import app

    monkeypatch.setenv("GEOFATHOM_RASTER_ISOLATE", isolate)
    client = TestClient(app)
    headers = {"X-GeoFathom-Admin-Token": "building-research-test"}
    package = tmp_path / "study.zip"
    package_dataset(dataset, package)
    assert client.get("/vision/buildings/research").status_code == 403
    response = client.post(
        "/vision/buildings/datasets",
        files={"file": ("study.zip", package.read_bytes(), "application/zip")},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    study_id = response.json()["id"]
    project = client.post("/projects", json={"name": "Training"}).json()["id"]
    other = client.post("/projects", json={"name": "Other"}).json()["id"]
    url = f"/projects/{project}/jobs"
    submitted = client.post(
        url,
        json={
            "kind": "building_train",
            "payload": {
                "dataset_id": study_id,
                "training": {
                    "initial_model_id": models[0],
                    "epochs": 1,
                    "batch_size": 2,
                },
            },
        },
        headers=headers,
    )
    assert submitted.status_code == 202, submitted.text
    uid = submitted.json()["id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get(url + "/" + uid).json()
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job
    assert job["result"]["test_used_for_training"] is False
    download = url + "/" + uid + "/download"
    assert client.get(download).headers["content-type"] == "application/zip"
    assert (
        client.get(f"/projects/{other}/jobs/{uid}/download").status_code == 404
    )
    installed = client.post(
        url + "/" + uid + "/install-building-model", headers=headers
    )
    assert installed.status_code == 200, installed.text
    assert (
        client.post(
            url + "/" + uid + "/install-building-model", headers=headers
        ).status_code
        == 422
    )
    assert client.get(download + "?asset=../outside").status_code == 404


def test_cpu_environment_is_never_reported_as_verified_cuda(
    monkeypatch, tmp_path
):
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    from tooling.building_gpu_acceptance import accept

    result = accept("not-loaded", "not-read.tif", output=tmp_path / "gpu.json")
    assert result["status"] == "unavailable"
    assert not result["passed"] and not result["hardware_verified"]


def test_sparse_instance_ids_have_bounded_training_targets():
    from geospatial_vision.building_training import targets

    ids = np.zeros((32, 32), np.int64)
    ids[4:20, 4:20] = 2**40
    compact = (ids > 0).astype(np.int32)
    assert np.array_equal(targets(compact, ids), targets(compact, compact))


def test_gpu_instance_partition_compares_geometry_not_ids():
    from tooling.building_gpu_acceptance import partition_agreement

    a = np.array([[1, 1, 0, 2, 2], [1, 1, 0, 2, 2]])
    b = np.where(a == 1, 2, np.where(a == 2, 1, 0))
    assert partition_agreement(a, b)["passed"]
    b[0, 0] = 0
    assert not partition_agreement(a, b)["passed"]


def test_joint_operating_point_balances_objects_without_large_pixel_loss():
    from geospatial_vision.building_study import choose_operating_point

    def candidate(threshold, pixel, objects, balanced):
        return {
            "probability_threshold": threshold,
            "seed_distance": 6,
            "instance_mode": "connected",
            "aggregate": {
                "classes": [{}, {"f1": pixel}],
                "objects_75": {"f1": objects},
            },
            "balanced": {
                "balanced_f1": balanced,
                "region_macro_object_f1": objects,
            },
        }

    highest_pixel = candidate(0.25, 0.82, 0.30, 0.44)
    balanced = candidate(0.5, 0.80, 0.65, 0.72)
    unacceptable = candidate(0.75, 0.70, 0.90, 0.79)
    assert (
        choose_operating_point([highest_pixel, balanced, unacceptable])
        is balanced
    )


def test_training_augmentation_preserves_supervision_and_is_seeded():
    from geospatial_vision.building_training import augment_training_pair
    import numpy as np

    x = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    y = x.copy()
    first = augment_training_pair(x, y, np.random.default_rng(731))
    second = augment_training_pair(x, y, np.random.default_rng(731))
    np.testing.assert_array_equal(first[0], first[1])
    np.testing.assert_array_equal(first[0], second[0])
    assert first[0].flags.c_contiguous and first[1].flags.c_contiguous
    np.testing.assert_array_equal(x, y)


def test_temperature_calibration_pools_validation_and_does_not_refit_test():
    from geospatial_vision.building_calibration import TemperatureFit, ProbabilityDiagnostics
    # The intentionally overconfident model is correct on three out of four
    # equally confident predictions. Smoothing should lower validation NLL.
    p = np.array([0.99, 0.99, 0.01, 0.01])
    y = np.array([1, 0, 0, 0])
    fit = TemperatureFit()
    fit.update(p[:2], y[:2])
    fit.update(p[2:], y[2:])
    receipt = fit.result()
    assert receipt["fitted"] and receipt["temperature"] > 1
    assert receipt["selected_nll"] < receipt["raw_nll"]
    raw, scaled = ProbabilityDiagnostics(), ProbabilityDiagnostics()
    raw.update(p, y)
    scaled.update(p, y, receipt["temperature"])
    assert (
        scaled.result()["negative_log_likelihood"]
        < raw.result()["negative_log_likelihood"]
    )
    assert (
        scaled.result()["selective_error"][0]["error_rate"]
        == raw.result()["selective_error"][0]["error_rate"]
    )
    assert sum(b["pixels"] for b in scaled.result()["bins"]) == 4
    assert fit.result() == receipt


def test_pooled_calibration_handles_empty_support_and_no_positive_labels():
    from geospatial_vision.building_calibration import TemperatureFit, ProbabilityDiagnostics

    fit, diagnostics = TemperatureFit(), ProbabilityDiagnostics()
    assert fit.result()["fitted"] is False
    assert diagnostics.result()["pooled_ece"] is None
    fit.update(np.array([0.2, 0.5]), np.array([0, 0]))
    assert fit.result()["temperature"] == 1.0
    diagnostics.update(np.array([0.2, 0.8]), np.array([0, 1]))
    assert diagnostics.result()["pooled_ece"] == pytest.approx(0.2)


def test_instance_boundary_metric_penalizes_missed_shared_wall():
    from geospatial_vision.building_study import boundary_scores

    reference = np.zeros((48, 48), np.int32)
    reference[4:44, 4:24] = 1
    reference[4:44, 24:44] = 2
    merged = (reference > 0).astype(np.int32)
    valid = np.ones(reference.shape, bool)
    assert boundary_scores(merged > 0, reference > 0, valid)["f1"] == 1.0
    assert boundary_scores(merged, reference, valid, instances=True)["f1"] < 1.0
    assert (
        boundary_scores(reference, reference, valid, instances=True)["f1"]
        == 1.0
    )


def test_paired_building_gate_uses_source_groups_and_rejects_regional_regression():
    from geospatial_vision.building_qualification import paired_gate

    def record(region, group, suffix, tp):
        return {
            "sample_id": f"{region}-{group}-{suffix}",
            "region": region,
            "group": f"{region}-{group}",
            "metrics": {
                "confusion_matrix": [[90, 10], [10, 90]],
                "object_reference": "independently_supplied_instance_labels",
                **{
                    key: {
                        "true_positive": tp,
                        "false_positive": 10 - tp,
                        "false_negative": 10 - tp,
                    }
                    for key in ("objects_50", "objects_75")
                },
            },
        }

    baseline = [record(r, i, 0, 6) for r in ("a", "b") for i in range(10)]
    candidate = [record(r, i, 0, 8) for r in ("a", "b") for i in range(10)]
    report = paired_gate(baseline, candidate)
    assert report["passed"] and report["metrics"]["object_f1"][
        "delta"
    ] == pytest.approx(0.2)
    assert report["metrics"]["object_f1"][
        "paired_group_bootstrap_95_interval"
    ] == pytest.approx([0.2, 0.2])
    assert (
        paired_gate(baseline[:10], candidate[:10])["status"]
        == "insufficient_evidence"
    )
    worse = [
        record(r, i, 0, 9 if r == "a" else 5)
        for r in ("a", "b")
        for i in range(10)
    ]
    assert not paired_gate(baseline, worse)["checks"]["regional_noninferiority"]
    with pytest.raises(ValueError, match="identical"):
        paired_gate(baseline, candidate[:-1])
    # Two chips from one source still count as only one source group.
    repeat_a = [record(r, 0, i, 6) for r in ("a", "b") for i in range(10)]
    repeat_b = [record(r, 0, i, 8) for r in ("a", "b") for i in range(10)]
    assert paired_gate(repeat_a, repeat_b)["status"] == "insufficient_evidence"


@pytest.mark.parametrize('foreground', ['empty', 'full', 'mixed'])
def test_objective_finite_and_all_heads_receive_gradient(foreground):
    torch = pytest.importorskip("torch")
    from geospatial_vision.building_objective import hard_example_loss

    torch.manual_seed(731)
    raw = torch.randn(2, 3, 16, 16, requires_grad=True)
    y = torch.zeros_like(raw)
    y[:, 2] = -1
    if foreground != 'empty':
        sl = slice(None) if foreground == 'full' else slice(4, 12)
        y[:, 0, sl, sl] = 1
        y[:, 1, sl, sl] = 1
        y[:, 2, sl, sl] = 0.25
    loss = hard_example_loss(raw, y, torch.tensor(2.0))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()
    assert (raw.grad.abs().sum(dim=(0, 2, 3)) > 0).all()


def test_wrong_small_building_increases_objective():
    torch = pytest.importorskip("torch")
    from geospatial_vision.building_objective import hard_example_loss

    y = torch.zeros(1, 3, 32, 32)
    y[:, 2] = -1
    y[:, 0, 10:13, 10:13] = 1
    y[:, 1, 10:13, 10:13] = 1
    y[:, 2, 10:13, 10:13] = 0.1
    correct = torch.where(y > 0, torch.tensor(8.0), torch.tensor(-8.0))
    missed = correct.clone()
    missed[:, 0, 10:13, 10:13] = -8
    assert hard_example_loss(missed, y, torch.tensor(2.0)) > hard_example_loss(
        correct, y, torch.tensor(2.0)
    )


def test_optimizer_decreases_objective_on_tiny_fixture():
    torch = pytest.importorskip("torch")
    from geospatial_vision.building_objective import hard_example_loss

    torch.manual_seed(731)
    torch.set_num_threads(2)
    y = torch.zeros(1, 3, 16, 16)
    y[:, 2] = -1
    y[:, 0, 5:10, 6:9] = 1
    y[:, 1, 5:10, 6:9] = 1
    y[:, 2, 5:10, 6:9] = 0.25
    raw = torch.nn.Parameter(torch.zeros_like(y))
    opt = torch.optim.Adam([raw], lr=0.2)
    initial = hard_example_loss(raw, y, torch.tensor(2.0)).item()
    for _ in range(25):
        opt.zero_grad()
        loss = hard_example_loss(raw, y, torch.tensor(2.0))
        loss.backward()
        opt.step()
    assert hard_example_loss(raw, y, torch.tensor(2.0)).item() < initial * 0.5


def test_ensemble_freezes_weights_before_test_and_returns_deployment_parameters(
    dataset, models, monkeypatch, tmp_path
):
    from geospatial_vision import building_ensemble_study as study

    original = study.predict_image
    test_paths = {
        row["paths"]["image"]
        for row in load_dataset(dataset)["samples"]
        if row["split"] == "test"
    }
    receipts = []

    def checked(path, identifier, **kwargs):
        if path in test_paths:
            selection = list(tmp_path.glob(".ensemble-*/selection.json"))
            assert len(selection) == 1
            receipt = json.loads(selection[0].read_text())
            assert receipt["test_used_for_selection"] is False
            receipts.append(receipt["sha256"])
        return original(path, identifier, **kwargs)

    monkeypatch.setattr(study, "predict_image", checked)
    report = study.compare_ensemble(
        dataset, models, tmp_path / "ensemble", evaluate_test=True
    )
    assert len(receipts) == 4 and len(set(receipts)) == 1
    assert report["selection"]["sha256"] == receipts[0]
    assert report["deployment_parameters"]["secondary_weight"] in (
        0.25,
        0.5,
        0.75,
    )
    assert (
        report["holdout"]["qualification"]["status"] == "insufficient_evidence"
    )
    assert report["qualified"] is False


def test_ensemble_probability_contract_rejects_invalid_values_and_support():
    from geospatial_vision.building_ensemble import fuse_probabilities
    from geospatial_vision.building_ensemble_study import ensemble_fields

    a = np.array([[0.1, 0.8, -1]], np.float32)
    b = np.array([[0.7, 0.2, -1]], np.float32)
    valid = a >= 0
    np.testing.assert_allclose(
        fuse_probabilities(a, b, 0.25, valid), [[0.25, 0.65, -1]], atol=1e-7
    )
    with pytest.raises(RasterError):
        fuse_probabilities(a, b, 1.2, valid)
    with pytest.raises(RasterError):
        fuse_probabilities(a, np.full_like(b, np.nan), 0.5, valid)
    with pytest.raises(RasterError, match="inconsistent"):
        ensemble_fields(
            {"probability": a, "valid": valid},
            {"probability": b, "valid": ~valid},
            0.5,
        )


def test_size_stratification_uses_global_matching_and_reference_support():
    from shapely.geometry import box
    from geospatial_vision.building_evaluate import object_metrics

    truth = [box(0, 0, 5, 5), box(20, 0, 28, 8), box(40, 0, 60, 20)]
    predicted = [box(20, 0, 27, 8), box(40, 0, 60, 20), box(80, 0, 84, 4)]
    metrics = object_metrics(predicted, truth, 0.5, pixel_size_breakdown=True)
    sizes = metrics["size_breakdown"]
    assert metrics["true_positive"] == 2
    assert (
        sizes["small"]["reference_count"] == 1 and sizes["small"]["recall"] == 0
    )
    assert (
        sizes["small"]["predicted_count"] == 2
        and sizes["small"]["precision"] == 0.5
    )
    assert (
        sizes["medium"]["recall"] == 1 and sizes["medium"]["precision"] is None
    )
    assert sizes["large"]["recall"] == sizes["large"]["precision"] == 1
    empty = object_metrics([], truth, 0.5, pixel_size_breakdown=True)[
        "size_breakdown"
    ]
    assert empty["small"]["recall"] == 0 and empty["small"]["precision"] is None


def test_confidence_fusion_is_bounded_and_preserves_unanimity_and_nodata():
    from geospatial_vision.building_ensemble import fuse_probabilities, uncertainty_fields

    a = np.array([[0.1, 0.5, 1.0, 0.0, -1]], np.float32)
    b = np.array([[0.9, 0.9, 1.0, 0.0, -1]], np.float32)
    valid = a >= 0
    fixed = fuse_probabilities(a, b, 0.5, valid)
    adaptive = fuse_probabilities(a, b, 0.5, valid, mode="confidence")
    assert adaptive[0, 1] > fixed[0, 1]
    np.testing.assert_allclose(
        adaptive[0, [0, 2, 3, 4]], fixed[0, [0, 2, 3, 4]], atol=1e-7
    )
    assert np.all(adaptive[valid] >= np.minimum(a, b)[valid])
    assert np.all(adaptive[valid] <= np.maximum(a, b)[valid])
    d, e = uncertainty_fields(a, b, adaptive, valid)
    assert d[0, 0] == pytest.approx(0.8)
    assert e[0, 0] == pytest.approx(1.0)
    assert e[0, 2] == e[0, 3] == 0 and d[0, 4] == e[0, 4] == -1
    with pytest.raises(RasterError, match="Unsupported"):
        fuse_probabilities(a, b, 0.5, valid, mode="unknown")


def test_ensemble_candidate_grid_includes_adaptive_and_fixed_controls(
    dataset, models, tmp_path
):
    from geospatial_vision.building_ensemble_study import compare_ensemble

    report = compare_ensemble(dataset, models, tmp_path / "adaptive-grid")
    grid = report["selection"]["candidate_grid"]
    assert len(grid) == 120
    assert {r["instance_mode"] for r in grid} == {
        "connected",
        "watershed",
        "adaptive",
    }
    assert {r["fusion_mode"] for r in grid} == {"fixed", "confidence"}
    assert not report["test_evaluated"] and report["holdout"] is None


def test_building_profile_binds_models_and_parameters(
    dataset, models, tmp_path
):
    from geospatial_vision.building_ensemble_study import compare_ensemble
    from geospatial_vision.building_profile import verify_profile
    from geospatial_vision.semantic import _manifest

    report = compare_ensemble(dataset, models, tmp_path / "profile-study")
    profile = json.loads(
        (tmp_path / "profile-study" / "profile.json").read_text()
    )
    parameters = report["deployment_parameters"]
    manifests = [_manifest(identifier) for identifier in models]
    assert profile["reported_qualification"] == "validation_only"
    receipt = verify_profile(profile, parameters, manifests)
    assert receipt["qualification_verified"] is False
    with pytest.raises(RasterError, match="parameters changed"):
        verify_profile(
            profile, {**parameters, "secondary_weight": 0.95}, manifests
        )
    modified = {**profile, "reported_qualification": "passed_paired_gate"}
    with pytest.raises(RasterError, match="digest mismatch"):
        verify_profile(modified, parameters, manifests)
    path = manifests[0]["model_path"].with_suffix(".json")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(RasterError, match="model bytes"):
        verify_profile(profile, parameters, manifests)


def test_advanced_study_freezes_code_and_selection_before_test(
    dataset, models, monkeypatch, tmp_path
):
    from tooling import building_advanced_study as advanced

    real = advanced.predict_image
    seen = []

    def predict(path, *args, **kwargs):
        seen.append(path.name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(advanced, "predict_image", predict)
    out = tmp_path / "advanced-selection"
    report = advanced.run(dataset, models, out, "cpu")
    assert not report["test_evaluated"] and set(seen) == {
        "image-2.tif",
        "image-3.tif",
    }
    assert len(report["selection"]["grid"]) == 108
    assert len(report["group_crossfit"]["folds"]) == 2
    seen.clear()
    receipt = out / "selection.json"
    bad = json.loads(receipt.read_text())
    bad["candidate"]["secondary_weight"] = 0.95
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="mismatch"):
        advanced.run(
            dataset,
            models,
            tmp_path / "rejected",
            "cpu",
            selection_path=tampered,
        )
    assert not seen
    result = advanced.run(
        dataset,
        models,
        tmp_path / "advanced-holdout",
        "cpu",
        selection_path=receipt,
    )
    assert result["test_evaluated"] and set(seen) == {
        "image-4.tif",
        "image-5.tif",
    }
    assert result["qualification"]["status"] == "insufficient_evidence"


def test_learning_study_grid_retains_fixed_dual_model_baseline():
    from tooling.building_learning_study import grid

    recipes = grid(["old", "secondary"], ["trained"])
    assert len(recipes) == 49
    assert recipes[0] == {
        "models": ["old", "secondary"],
        "augmentation": "flips",
        "fusion_mode": "fixed",
        "secondary_weight": 0.5,
        "probability_threshold": 0.35,
        "instance_mode": "adaptive",
        "seed_distance": 6,
    }
    assert all("trained" in r["models"] for r in recipes[1:])
    assert all(
        r["secondary_weight"] == 0 for r in recipes[1:] if len(r["models"]) == 1
    )


def test_learning_study_rejects_holdout_when_baseline_wins(
    dataset, monkeypatch, tmp_path
):
    from tooling import building_learning_study as learning
    from geospatial_vision.building_study import score_fields

    seen = []
    monkeypatch.setattr(
        learning,
        "_identity",
        lambda m: {
            "id": m,
            "model_sha256": "a" * 64,
            "manifest_sha256": "b" * 64,
        },
    )

    def predict(path, model, **kw):
        seen.append(path.name)
        with rasterio.open(path) as src:
            p = (src.read(1) > 128).astype(np.float32)
        # The candidate cannot recover the mask even with the secondary
        # teacher at maximum allowed weight: its foreground stays below .30.
        p = p * (
            1.0 if model == "old" else 0.4 if model == "secondary" else 0.0
        )
        return {"valid": np.ones(p.shape, bool), "probability": p}

    monkeypatch.setattr(learning, "predict_image", predict)
    out = tmp_path / "learning-selection"
    r = learning.run(dataset, ["old", "secondary"], ["trained"], out, "cpu")
    assert r["selection"]["candidate"] == r["selection"]["baseline"]
    assert set(seen) == {"image-2.tif", "image-3.tif"}
    seen.clear()
    with pytest.raises(ValueError, match="No new candidate"):
        learning.run(
            dataset,
            ["old", "secondary"],
            ["trained"],
            tmp_path / "test",
            "cpu",
            out / "selection.json",
        )
    assert not seen


def test_external_full_validation_import_compare_and_export(
    dataset, tmp_path, monkeypatch
):
    from tooling import building_external_study as study
    from geospatial_vision.building_external import CATALOG, write_prediction

    d = load_dataset(dataset)
    identity = {
        "name": "sampolybuild",
        "revision": CATALOG["sampolybuild"]["revision"],
        "checkpoint_sha256": "a" * 64,
    }
    settings = {"split": "validation", "checkpoint_loading": "weights_only"}
    root = tmp_path / "external"
    root.mkdir()
    receipts = []
    for i, row in enumerate(
        r for r in d["samples"] if r["split"] == "validation"
    ):
        folder = f"sample-{i:06d}"
        pred = write_prediction(
            root / folder,
            row["paths"]["image"],
            "sampolybuild",
            [
                {"rings": [[16, 16, 32, 16, 32, 48, 16, 48]], "score": 0.9},
                {"rings": [[32, 16, 48, 16, 48, 48, 32, 48]], "score": 0.9},
            ],
            identity,
            settings,
        )
        receipts.append(
            {
                "id": row["id"],
                "folder": folder,
                "prediction_sha256": pred["sha256"],
            }
        )
    manifest = {
        "model": identity,
        "settings": settings,
        "dataset_fingerprint": d["fingerprint"],
        "samples": receipts,
        "test_evaluated": False,
    }
    manifest["sha256"] = canonical_sha(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest))
    seen = []

    def predict(path, model, **kw):
        seen.append(path.name)
        return {
            "valid": np.ones((64, 64), bool),
            "probability": np.zeros((64, 64), np.float32),
        }

    monkeypatch.setattr(study, "predict_image", predict)
    monkeypatch.setattr(
        study, "_identity", lambda m: {"id": m, "model_sha256": "a" * 64}
    )
    result = study.run(
        dataset, ["first", "second"], [root], tmp_path / "comparison", "cpu"
    )
    assert set(seen) == {"image-2.tif", "image-3.tif"}
    assert result["selection"]["candidate"]["name"] == "sampolybuild"
    assert result["test_evaluated"] is False
    native = next(
        r
        for r in result["validation"]
        if r["recipe"]["kind"] == "native_instances"
    )
    assert native["aggregate"]["objects_50"]["f1"] == 1.0
    assert native["aggregate"]["brier_score"] is None
    with rasterio.open(
        tmp_path / "comparison" / "selected" / "sample-000000" / "instances.tif"
    ) as ds:
        assert ds.crs.to_epsg() == 32617 and np.unique(ds.read(1)).tolist() == [
            0,
            1,
            2,
        ]
    manifest["samples"] = receipts[:1]
    manifest["sha256"] = canonical_sha(
        {k: v for k, v in manifest.items() if k != "sha256"}
    )
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incomplete"):
        study.read_bundle(root, d)


def test_transfer_study_multiple_same_model_receipts(
    dataset, tmp_path, monkeypatch
):
    from tooling import building_transfer_study as study
    from geospatial_vision.building_external import CATALOG, write_prediction

    d = load_dataset(dataset)
    bundles = []
    for alias, hash_char, polygons in (
        (
            "inria",
            "a",
            [
                {"rings": [[16, 16, 32, 16, 32, 48, 16, 48]], "score": 1.0},
                {"rings": [[32, 16, 48, 16, 48, 48, 32, 48]], "score": 1.0},
            ],
        ),
        ("spacenet", "b", []),
    ):
        root = tmp_path / alias
        root.mkdir()
        identity = {
            "name": "pix2poly",
            "revision": CATALOG["pix2poly"]["revision"],
            "checkpoint_sha256": hash_char * 64,
        }
        settings = {"split": "validation", "checkpoint_loading": "weights_only"}
        receipts = []
        for i, row in enumerate(
            r for r in d["samples"] if r["split"] == "validation"
        ):
            folder = f"sample-{i:06d}"
            m = write_prediction(
                root / folder,
                row["paths"]["image"],
                "pix2poly",
                polygons,
                identity,
                settings,
            )
            receipts.append(
                {
                    "id": row["id"],
                    "folder": folder,
                    "prediction_sha256": m["sha256"],
                }
            )
        manifest = {
            "model": identity,
            "settings": settings,
            "dataset_fingerprint": d["fingerprint"],
            "samples": receipts,
            "test_evaluated": False,
        }
        manifest["sha256"] = canonical_sha(manifest)
        (root / "manifest.json").write_text(json.dumps(manifest))
        bundles.append(f"{alias}={root}")
    seen = []

    def predict(path, model, **kwargs):
        seen.append(path.name)
        with rasterio.open(path) as src:
            p = (src.read(1) > 128).astype(np.float32)
        return {"valid": np.ones(p.shape, bool), "probability": p}

    monkeypatch.setattr(study, "predict_image", predict)
    monkeypatch.setattr(
        study, "_identity", lambda m: {"id": m, "model_sha256": "a" * 64}
    )
    result = study.run(
        dataset, ["first", "second"], bundles, tmp_path / "transfer", "cpu"
    )
    assert set(seen) == {"image-2.tif", "image-3.tif"}
    assert not result["test_evaluated"]
    assert set(result["selection"]["external_receipts"]) == {
        "inria",
        "spacenet",
    }
    native = {
        r["recipe"]["name"]: r
        for r in result["validation"]
        if r["recipe"]["kind"] == "native_instances"
    }
    assert native["inria"]["aggregate"]["objects_50"]["f1"] == 1.0
    assert not native["spacenet"]["eligible"]
    assert "pixel_f1_loss_exceeds_0.01" in native["spacenet"]["reasons"]


def test_prepare_prospective_holdout_keeps_development_bytes(dataset, tmp_path):
    from tooling.prepare_building_holdout import prepare
    from geospatial_vision.building_holdout import source_audit

    original = load_dataset(dataset)
    example = original["samples"][-1]
    inventory = tmp_path / "inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "region": "new-region",
                        "group": "new-source",
                        "image": str(example["paths"]["image"]),
                        "instances": str(example["paths"]["instances"]),
                        "source": "synthetic fixture",
                        "acquisition": "fixture",
                        "label_source": "fixture",
                        "license": "fixture",
                        "training_overlap_review": "not independently reviewed",
                        "status": "unknown",
                    }
                ]
            }
        )
    )
    result = prepare(dataset, inventory, tmp_path / "prospective", 128)
    new = load_dataset(result)
    assert new["counts"] == {"train": 2, "validation": 2, "test": 1}
    assert [r["image_sha256"] for r in new["samples"][:4]] == [
        r["image_sha256"] for r in original["samples"][:4]
    ]
    audit = json.loads((result.parent / "source-audit.json").read_text())
    assert source_audit(new, audit)["status"] == "unverified_training_overlap"


def test_fixed_holdout_receipt_and_mode_evaluation(
    dataset, tmp_path, monkeypatch
):
    from tooling import building_holdout as study
    from geospatial_vision.building_holdout import MODELS
    from geospatial_vision.building_external import CATALOG, write_prediction

    d = load_dataset(dataset)
    monkeypatch.setattr(
        study, "_identity", lambda m: {"id": m, "model_sha256": "a" * 64}
    )
    seen = []

    def predict(path, model, **kwargs):
        seen.append(path.name)
        with rasterio.open(path) as src:
            prob = (src.read(1) > 128).astype(np.float32)
        return {"valid": np.ones(prob.shape, bool), "probability": prob}

    monkeypatch.setattr(study, "predict_image", predict)

    def bundle(name, split, protocol=None):
        root = tmp_path / (name + "-" + split)
        root.mkdir()
        identity = {
            "name": name,
            "revision": CATALOG[name]["revision"],
            "checkpoint_sha256": "a" * 64,
        }
        settings = {"split": split, "checkpoint_loading": "weights_only"}
        if protocol:
            settings["holdout_protocol_sha256"] = protocol
        receipts = []
        for i, row in enumerate(r for r in d["samples"] if r["split"] == split):
            folder = f"sample-{i:06d}"
            if name == "unibuild":
                payload = np.zeros((64, 64), np.float32)
                payload[16:48, 16:48] = 1.0
            else:
                payload = [
                    {"rings": [[16, 16, 32, 16, 32, 48, 16, 48]], "score": 1.0},
                    {"rings": [[32, 16, 48, 16, 48, 48, 32, 48]], "score": 1.0},
                ]
            receipt = write_prediction(
                root / folder,
                row["paths"]["image"],
                name,
                payload,
                identity,
                settings,
            )
            receipts.append(
                {
                    "id": row["id"],
                    "folder": folder,
                    "prediction_sha256": receipt["sha256"],
                }
            )
        manifest = {
            "model": identity,
            "settings": settings,
            "dataset_fingerprint": d["fingerprint"],
            "samples": receipts,
            "test_evaluated": False,
        }
        manifest["sha256"] = canonical_sha(manifest)
        (root / "manifest.json").write_text(json.dumps(manifest))
        return root

    validation = [bundle(n, "validation") for n in MODELS]
    protocol = tmp_path / "protocol.json"
    plan = study.freeze(
        dataset, dataset, ["first", "second"], validation, protocol
    )
    assert seen == []
    test = [bundle(n, "test", plan["sha256"]) for n in MODELS]
    report = study.score(dataset, protocol, test, tmp_path / "report", "cpu")
    assert set(seen) == {"image-4.tif", "image-5.tif"}
    assert not report["test_used_for_selection"] and report["test_evaluated"]
    assert (
        report["results"]["precision"]["aggregate"]["objects_50"]["f1"] == 1.0
    )
    assert (
        report["results"]["precision"]["paired_gate"]["status"]
        == "insufficient_evidence"
    )
    assert report["source_audit"]["status"] == "unverified_training_overlap"
    assert set(report["direct_paired_comparisons"]) == {
        "research_vs_precision",
        "shape_candidate_vs_precision",
        "shape_candidate_vs_research",
        "legacy_consensus_vs_precision",
    }
    assert all(
        v["status"] == "insufficient_evidence"
        for v in report["direct_paired_comparisons"].values()
    )


def test_adaptive_router_uses_only_validation_and_abstains_outside_range():
    from geospatial_vision.building_router import crossfit_router, decide, image_features

    rows = []
    for group in range(6):
        for sample, level in enumerate((0.2, 0.8)):
            rows.append(
                {
                    "sample_id": f"{group}-{sample}",
                    "region": str(group // 2),
                    "group": str(group),
                    "split": "validation",
                    "features": [level, 0.0, 0.0, 0.0, 0.0],
                    "fast_score": 0.9 if level > 0.5 else 0.5,
                    "precision_score": 0.7,
                }
            )
    result = crossfit_router(rows)
    assert (
        result["evaluated"]
        and not result["qualified"]
        and result["fold_type"] == "region"
    )
    assert result["fast_selected"] == 6
    assert (
        result["group_macro_selected_score"]
        > result["group_macro_precision_score"]
    )
    assert (
        decide(result["profile"], [1.0, 0.0, 0.0, 0.0, 0.0])["reason"]
        == "outside_validation_feature_range"
    )
    with pytest.raises(ValueError, match="only validation"):
        crossfit_router([{**rows[0], "split": "test"}, *rows[1:]])
    image = np.full((8, 8, 3), 128, np.uint8)
    features = image_features(image, np.ones((8, 8), bool))
    assert features[0] == pytest.approx(128 / 255)
    assert features[1:] == pytest.approx([0.0, 0.0, 0.0, 0.0])


def test_paired_gate_rejects_mismatched_reference_object_support():
    from geospatial_vision.building_qualification import paired_gate

    def row(fn):
        return {
            "sample_id": "same",
            "region": "a",
            "group": "g",
            "metrics": {
                "confusion_matrix": [[9, 1], [1, 9]],
                "object_reference": "independently_supplied_instance_labels",
                **{
                    key: {
                        "true_positive": 1,
                        "false_positive": 0,
                        "false_negative": fn,
                    }
                    for key in ("objects_50", "objects_75")
                },
            },
        }

    with pytest.raises(ValueError, match="reference object counts"):
        paired_gate([row(1)], [row(2)])


def test_guarded_router_abstains_with_small_development_support():
    from geospatial_vision.building_router import guarded_router, STRUCTURE_FEATURES

    rows = [
        {
            "sample_id": str(i),
            "group": str(i),
            "region": "a",
            "split": "validation",
            "structure_features": [0.5] * len(STRUCTURE_FEATURES),
            "fast_score": 0.9,
            "precision_score": 0.8,
        }
        for i in range(12)
    ]
    result = guarded_router(rows)
    assert not result["evaluated"] and result["fast_selected"] == 0
    assert result["recommended_mode"] == "precision"
    assert (
        result["group_macro_selected_score"]
        == result["group_macro_precision_score"]
    )
