"""Opt-in sampled device-wide NVIDIA memory watchdog for local accelerator jobs.

This is a conservative observation/termination policy, not a hard VRAM
allocation quota. It includes other applications and may miss transient peaks.
The elapsed limit measures isolated worker wall time, not GPU kernel time.
"""

import os
from time import monotonic


def config(kind, payload):
    from .leases import _resources

    if "accelerator" not in _resources(kind, payload):
        return None
    raw = os.getenv("GEOFATHOM_GPU_WATCHDOG_MB", "0")
    seconds = os.getenv("GEOFATHOM_GPU_WORKER_SECONDS", "0")
    try:
        mb = int(raw)
        duration = int(seconds)
    except ValueError as error:
        raise ValueError("GPU watchdog limits must be integers.") from error
    if mb != 0 and not 256 <= mb <= 65536:
        raise ValueError("GPU watchdog memory must be 256–65536 MiB.")
    if duration != 0 and not 1 <= duration <= 7200:
        raise ValueError("GPU worker duration must be 1–7200 seconds.")
    return (mb * 1024**2, duration) if mb or duration else None


class GPUWatchdog:

    def __init__(self, limits, *, clock=monotonic, backend=None):
        self.limit, self.duration = limits
        self.clock = clock
        self.started = clock()
        self.backend = backend
        self.handles = []
        self.peak = []
        self.samples = 0
        self.initialized = False
        try:
            if self.limit:
                if self.backend is None:
                    try:
                        import pynvml as nvml
                    except ImportError as error:
                        raise RuntimeError(
                            "Install nvidia-ml-py for the configured GPU watchdog."
                        ) from error
                    self.backend = nvml
                self.backend.nvmlInit()
                self.initialized = True
                count = self.backend.nvmlDeviceGetCount()
                if type(count) is not int or not 1 <= count <= 64:
                    raise RuntimeError(
                        "GPU watchdog found no usable NVIDIA device inventory."
                    )
                self.handles = [
                    self.backend.nvmlDeviceGetHandleByIndex(i)
                    for i in range(count)
                ]
                self.peak = [0] * count
            self.check()
        except Exception:
            self.close()
            raise

    def check(self):
        if self.duration and self.clock() - self.started >= self.duration:
            raise RuntimeError(
                "GPU-enabled worker exceeded its wall-time budget."
            )
        for i, handle in enumerate(self.handles):
            info = self.backend.nvmlDeviceGetMemoryInfo(handle)
            if (
                type(info.used) is not int
                or type(info.total) is not int
                or not 0 <= info.used <= info.total
                or info.total <= 0
            ):
                raise RuntimeError(
                    "GPU watchdog returned invalid memory telemetry."
                )
            self.peak[i] = max(self.peak[i], info.used)
            if info.used > self.limit:
                raise RuntimeError(
                    "GPU device-wide sampled VRAM exceeded its watchdog budget."
                )
        self.samples += 1
        if self.duration and self.clock() - self.started >= self.duration:
            raise RuntimeError(
                "GPU-enabled worker exceeded its wall-time budget."
            )

    def attach(self, result):
        self.check()
        if not isinstance(result, dict) or "gpu_watchdog" in result:
            raise RuntimeError(
                "GPU watchdog requires an unambiguous structured result."
            )
        return {
            **result,
            "gpu_watchdog": {
                "scope": "all physical NVIDIA devices; device-wide sampled usage; not per-process or a hard limit",
                "memory_limit_bytes_per_device": self.limit or None,
                "sampled_peak_bytes_by_device_index": self.peak,
                "samples": self.samples,
                "worker_wall_seconds": self.clock() - self.started,
                "worker_wall_limit_seconds": self.duration or None,
            },
        }

    def close(self):
        if self.initialized:
            self.initialized = False
            self.backend.nvmlShutdown()
