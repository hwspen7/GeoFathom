"""Watchdog contract tests with synthetic telemetry, not real GPU certification."""

from types import SimpleNamespace
import pytest
from orchestration.gpu_watchdog import config, GPUWatchdog


class NVML:

    def __init__(self, devices):
        self.devices = devices
        self.initialized = 0
        self.closed = 0

    def nvmlInit(self):
        self.initialized += 1

    def nvmlShutdown(self):
        self.closed += 1

    def nvmlDeviceGetCount(self):
        return len(self.devices)

    def nvmlDeviceGetHandleByIndex(self, i):
        return i

    def nvmlDeviceGetMemoryInfo(self, i):
        value = self.devices[i]
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(used=value, total=4096)


def test_watchdog_tracks_all_devices_and_checks_final_result():
    backend = NVML([100, 200])
    now = [0.0]
    guard = GPUWatchdog((1000, 10), clock=lambda: now[0], backend=backend)
    try:
        backend.devices[:] = [900, 500]
        guard.check()
        backend.devices[:] = [500, 700]
        now[0] = 3
        out = guard.attach({"value": 1})
        assert out["value"] == 1
        assert out["gpu_watchdog"]["sampled_peak_bytes_by_device_index"] == [
            900,
            700,
        ]
        assert out["gpu_watchdog"]["samples"] == 3
        assert out["gpu_watchdog"]["worker_wall_seconds"] == 3
        backend.devices[1] = 1001
        with pytest.raises(RuntimeError, match="VRAM exceeded"):
            guard.attach({"value": 2})
    finally:
        guard.close()
    assert backend.closed == backend.initialized == 1


@pytest.mark.parametrize(
    "devices", [[], [1001], [-1], [4097], [True], [RuntimeError("device lost")]]
)
def test_watchdog_fails_closed_and_releases_nvml_on_invalid_baseline(devices):
    backend = NVML(devices)
    with pytest.raises(RuntimeError):
        GPUWatchdog((1000, 10), backend=backend)
    assert backend.closed == backend.initialized == 1


def test_watchdog_time_budget_does_not_claim_kernel_time():
    now = [0.0]
    guard = GPUWatchdog((0, 2), clock=lambda: now[0])
    now[0] = 1.99
    assert guard.attach({})["gpu_watchdog"]["worker_wall_seconds"] == 1.99
    now[0] = 2.0
    with pytest.raises(RuntimeError, match="wall-time budget"):
        guard.attach({})
    guard.close()


def test_gpu_policy_applies_only_to_local_accelerator_jobs(monkeypatch):
    monkeypatch.setenv("GEOFATHOM_VISION_DEVICE", "cuda")
    monkeypatch.setenv("GEOFATHOM_GPU_WATCHDOG_MB", "12288")
    monkeypatch.setenv("GEOFATHOM_GPU_WORKER_SECONDS", "600")
    assert config("building_extraction", {}) == (12288 * 1024**2, 600)
    assert config("research_measure", {}) is None
    monkeypatch.setenv("GEOFATHOM_VISION_DEVICE", "cpu")
    assert config("building_extraction", {}) is None
    monkeypatch.setenv("GEOFATHOM_VISION_DEVICE", "cuda")
    monkeypatch.setenv("GEOFATHOM_GPU_WATCHDOG_MB", "-1")
    with pytest.raises(ValueError):
        config("building_extraction", {})


def test_watchdog_rejects_ambiguous_result_and_midrun_telemetry_loss():
    backend = NVML([100])
    guard = GPUWatchdog((1000, 0), backend=backend)
    try:
        for result in (None, {"gpu_watchdog": "spoof"}):
            with pytest.raises(RuntimeError, match="unambiguous"):
                guard.attach(result)
        backend.devices[0] = RuntimeError("device lost")
        with pytest.raises(RuntimeError, match="device lost"):
            guard.check()
    finally:
        guard.close()
    assert backend.closed == 1
