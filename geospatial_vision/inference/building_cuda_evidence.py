"""Measured CUDA kernel evidence, never infer GPU execution from provider names."""

import time


def measure_cuda(operation):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Real CUDA execution is unavailable; no GPU evidence can be produced."
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        result = operation()
        torch.cuda.synchronize()
    events = [
        event
        for event in profile.events()
        if str(event.device_type).upper().endswith("CUDA")
    ]
    return result, {
        "device_type": "cuda",
        "device_name": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cuda_events": len(events),
        "seconds": time.perf_counter() - started,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "checkpoint_loading": "weights_only",
        "hardware_verified": bool(events),
        "scope": "Measured real model operation; includes warmup/model-load work if performed in operation.",
    }
