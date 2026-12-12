"""Model session pool concurrency, eviction and tensor-safety tests."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock, Thread
import time

import numpy as np
import pytest

from geospatial_vision.runtime import ModelSessionPool, pool_for, tensor_budget_mb
from geospatial_vision import semantic as sem
from imagery.raster import RasterError


def test_model_cache_reuses_idle_sessions_and_evicts_lru():
    pool = ModelSessionPool(max_cached=2, max_parallel=2)
    calls = []

    def create(name):
        calls.append(name)
        return {"model": name}

    with pool.lease("a", lambda: create("a")) as first:
        with pool.lease("a", lambda: create("unused")) as other:
            assert other is first
            assert pool.snapshot()["leased_sessions"] == 2
    with pool.lease("b", lambda: create("b")):
        pass
    with pool.lease("a", lambda: create("unused")):
        pass
    with pool.lease("c", lambda: create("c")):
        pass
    assert calls == ["a", "b", "c"]
    assert pool.snapshot() == {
        "cached_sessions": 2,
        "leased_sessions": 0,
        "max_cached": 2,
        "max_parallel": 2,
    }


@pytest.mark.parametrize('fail', [False, True])
def test_snapshot_session_scope_releases_only_private_sessions(
    tmp_path, monkeypatch, fail
):
    from geospatial_vision.runtime import snapshot_session_scope

    monkeypatch.setenv('GEOFATHOM_VISION_MAX_CACHED_MODELS', '4')
    monkeypatch.setenv('GEOFATHOM_VISION_PARALLEL_INFERENCE', '2')
    pool = pool_for('cpu')
    catalog = tmp_path / 'catalog'
    private = tmp_path / 'snapshot'
    catalog.mkdir()
    private.mkdir()
    live_key = (str(catalog / 'model.onnx'), 'catalog')
    private_key = (str(private / 'model.onnx'), 'snapshot')
    with pool.lease(live_key, object) as live:
        pass

    def run():
        with snapshot_session_scope(private):
            with pool_for('cpu').lease(private_key, object) as first:
                pass
            with pool_for('cpu').lease(private_key, object) as second:
                assert first is second
            if fail:
                raise RuntimeError('cancelled')

    if fail:
        with pytest.raises(RuntimeError, match='cancelled'):
            run()
    else:
        run()
    with pool.lease(live_key, object) as reused:
        assert reused is live
    created = []

    def reload_private():
        created.append(True)
        return object()

    with pool.lease(private_key, reload_private):
        pass
    assert created == [True]
    pool.discard_directory(private)
    pool.discard_directory(catalog)


def test_pool_never_evicts_an_active_session():
    pool = ModelSessionPool(max_cached=1, max_parallel=2)
    entered = Event()
    released = Event()
    finished = Event()
    names = []

    def first():
        with pool.lease("a", lambda: object(), timeout=5):
            entered.set()
            assert released.wait(4)

    def second():
        with pool.lease("b", lambda: object(), timeout=5):
            names.append("b")
        finished.set()

    t1 = Thread(target=first)
    t2 = Thread(target=second)
    t1.start()
    assert entered.wait(4)
    t2.start()
    try:
        assert not finished.wait(0.03)
        assert pool.snapshot()["leased_sessions"] == 1
    finally:
        released.set()
        t1.join(5)
        t2.join(5)
    assert finished.is_set()
    assert names == ["b"]
    assert pool.snapshot()["cached_sessions"] == 1


def test_concurrency_gate_and_failed_factory_release_permits():
    pool = ModelSessionPool(max_cached=1, max_parallel=1)
    active = 0
    maximum = 0
    gate = Lock()

    def runner(_):
        nonlocal active, maximum
        with pool.lease("one", lambda: object(), timeout=5):
            with gate:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.015)
            with gate:
                active -= 1

    with ThreadPoolExecutor(max_workers=4) as threads:
        list(threads.map(runner, range(8)))
    assert maximum == 1

    def failing():
        raise RuntimeError("Model initialization failed")

    with pytest.raises(RuntimeError, match="initialization"):
        with pool.lease("new", failing):
            pass
    with pool.lease("new", lambda: object()) as session:
        assert session is not None


def test_runtime_config_validations(monkeypatch):
    monkeypatch.setenv("GEOFATHOM_VISION_PARALLEL_INFERENCE", "0")
    with pytest.raises(ValueError, match="resource range"):
        pool_for("cpu")
    monkeypatch.setenv("GEOFATHOM_VISION_PARALLEL_INFERENCE", "2")
    monkeypatch.setenv("GEOFATHOM_VISION_TENSOR_MEMORY_MB", "nan")
    with pytest.raises(ValueError, match="decimal integer"):
        tensor_budget_mb()
    with pytest.raises(ValueError):
        pool_for("unknown")


def test_model_rejects_nonfinite_logits_and_invalid_hard_class_ids(
    monkeypatch, tmp_path
):
    model = tmp_path / "predictions.onnx"
    model.write_bytes(b"mock")
    config = {
        "model_path": model,
        "tile_size": 128,
        "classes": ["background", "building"],
    }
    tensor = np.zeros((1, 3, 128, 128), dtype=np.float32)

    class Fake:

        def __init__(self, raw):
            self.raw = raw

        def get_inputs(self):
            return [type("Input", (), {"name": "raster"})()]

        def run(self, _, values):
            return [self.raw]

    raw = np.zeros((1, 2, 128, 128), dtype=np.float32)
    raw[0, 0, 10, 10] = np.nan
    monkeypatch.setattr(sem, "_session", lambda *args: Fake(raw))
    with pytest.raises(RasterError, match="nonfinite"):
        sem._predict_tile(tensor, config, "cpu")
    # Avoid using the cached first fake: a new model file version gets a new
    # session identity and tests that hot reloading cannot reuse old weights.
    model.write_bytes(b"updated weights placeholder")
    invalid = np.full((1, 128, 128), -1, dtype=np.int64)
    monkeypatch.setattr(sem, "_session", lambda *args: Fake(invalid))
    with pytest.raises(RasterError, match="class IDs"):
        sem._predict_tile(tensor, config, "cpu")
    monkeypatch.setenv("GEOFATHOM_VISION_TENSOR_MEMORY_MB", "8")
    with pytest.raises(RasterError, match="tensor memory"):
        sem._predict_tile(
            np.zeros((1, 3, 512, 512), dtype=np.float32),
            {**config, "tile_size": 512, "classes": list(range(32))},
            "cpu",
        )


def test_cuda_io_binding_dispatch_with_mocked_onnx_session(
    monkeypatch, tmp_path
):
    from geospatial_vision import semantic

    model = tmp_path / "io.onnx"
    model.write_bytes(b"only a mocked provider, no model weights")
    monkeypatch.setenv("GEOFATHOM_VISION_IO_BINDING", "1")
    # Exercise CPU-copy binding regardless of the operator CUDA environment.
    monkeypatch.setenv("GEOFATHOM_VISION_DEVICE_POSTPROCESS", "0")
    monkeypatch.setenv("GEOFATHOM_CUDA_DEVICE_ID", "0")
    steps = []
    output = np.zeros((1, 2, 128, 128), dtype=np.float32)
    output[:, 1] = 3

    class Bound:

        def bind_cpu_input(self, name, tensor):
            steps.append(("input", name, tensor.shape))

        def bind_output(self, name, device):
            steps.append(("output", name, device))

        def copy_outputs_to_cpu(self):
            steps.append(("transfer", "cpu"))
            return [output]

    class Fake:

        def get_inputs(self):
            return [type("Input", (), {"name": "source"})()]

        def get_outputs(self):
            return [type("Output", (), {"name": "classes"})()]

        def io_binding(self):
            return Bound()

        def run_with_iobinding(self, binding):
            steps.append(("run", "cuda"))

        def run(self, *args):
            raise AssertionError("CUDA I/O binding path must not call run()")

    monkeypatch.setattr(semantic, "_session", lambda *args: Fake())
    config = {
        "model_path": model,
        "tile_size": 128,
        "classes": ["background", "building"],
    }
    labels, confidence = semantic._predict_tile(
        np.zeros((1, 3, 128, 128), dtype=np.float32), config, "cuda"
    )
    assert np.all(labels == 1)
    assert np.all(confidence > 0.9)
    assert steps == [
        ("input", "source", (1, 3, 128, 128)),
        ("output", "classes", "cuda"),
        ("run", "cuda"),
        ("transfer", "cpu"),
    ]


def test_real_gpu_acceptance_requires_operator_installed_model(monkeypatch):
    import os
    from pathlib import Path
    from geospatial_vision import semantic

    identifier = os.getenv("GEOFATHOM_GPU_ACCEPTANCE_MODEL")
    if not identifier:
        pytest.skip(
            "Configure a real ONNX model and CUDA hardware to run GPU acceptance."
        )
    monkeypatch.setenv("GEOFATHOM_VISION_DEVICE", "cuda")
    monkeypatch.setenv("GEOFATHOM_VISION_IO_BINDING", "1")
    config = semantic._manifest(identifier)
    size = config["tile_size"]
    # The installed model may use multispectral rather than RGB input.
    tensor = np.zeros((1, len(config["bands"]), size, size), dtype=np.float32)
    start = time.perf_counter()
    for _ in range(10):
        labels, confidence = semantic._predict_tile(tensor, config, "cuda")
        assert labels.shape == (size, size)
        assert np.isfinite(confidence).all()
    elapsed = time.perf_counter() - start
    print(f"10 real ONNX CUDA inference passes: {elapsed:.3f}s")
    assert elapsed > 0


@pytest.mark.parametrize("strict", ["0", "1"])
def test_onnx_provider_policy_disables_retry_and_can_reject_cpu_nodes(
    monkeypatch, strict
):
    from types import SimpleNamespace
    import sys
    from core import cuda_environment

    monkeypatch.setenv("GEOFATHOM_VISION_STRICT_CUDA", strict)
    monkeypatch.setenv("GEOFATHOM_CUDA_DEVICE_ID", "0")
    monkeypatch.setattr(cuda_environment, "prepare_onnx_cuda", lambda ort: None)
    calls = {}

    class Options:

        def add_session_config_entry(self, name, value):
            calls[name] = value

    class Session:

        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def disable_fallback(self):
            calls["disabled_retry"] = True

    def create(path, sess_options, providers):
        calls["providers"] = providers
        return Session()

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions=Options,
            InferenceSession=create,
            get_available_providers=lambda: [
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
        ),
    )
    sem._session("model.onnx", 0, "cuda")
    assert calls["disabled_retry"]
    assert ("CPUExecutionProvider" in calls["providers"]) == (strict == "0")
    assert ("session.disable_cpu_ep_fallback" in calls) == (strict == "1")
