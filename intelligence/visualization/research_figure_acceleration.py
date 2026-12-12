"""Optional CUDA FP64 acceleration for directional semivariance.

Matplotlib remains a CPU renderer. No approximate downsampling or float32
conversion is performed. Explicit CUDA requests fail closed if unavailable.
"""

import os
import math
import numpy as np


def cuda_identity():
    try:
        from numba import cuda

        if not cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        device = (
            cuda.get_current_device()
            if hasattr(cuda, "get_current_device")
            else cuda.current_context().device
        )
        name = device.name
        return {
            "device": name.decode() if isinstance(name, bytes) else str(name),
            "compute_capability": list(device.compute_capability),
            "runtime": list(cuda.runtime.get_version()),
        }
    except Exception as e:
        raise RuntimeError(
            "CUDA scientific figure backend unavailable: " + str(e)
        ) from e


def directional_semivariance(a, offsets, backend=None):
    """Return (pair count, semivariance) for each physical grid offset."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or np.isinf(a).any():
        raise ValueError("Invalid directional field")
    backend = backend or os.environ.get(
        "GEOFATHOM_ATLAS_NUMERIC_BACKEND", "cpu"
    )
    if backend in ("cpp", "cpp-cuda"):
        from geometry.figure_native import pairs

        return pairs(a, offsets, backend)
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown figure numerical backend")
    if backend == "cuda":
        return _cuda(a, offsets)
    h, w = a.shape
    rows = []
    for dr, dc in offsets:
        r0, r1 = max(0, -dr), min(h, h - dr)
        c0, c1 = max(0, -dc), min(w, w - dc)
        if r0 >= r1 or c0 >= c1:
            rows.append((0, None))
            continue
        x = a[r0:r1, c0:c1]
        y = a[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        g = np.isfinite(x) & np.isfinite(y)
        n = int(g.sum())
        value = float(0.5 * np.mean((x[g] - y[g]) ** 2)) if n else None
        if n and not math.isfinite(value):
            raise ValueError("Nonfinite semivariance")
        rows.append((n, value))
    return rows, "cpu"


_CUDA_KERNEL = None


def _cuda(a, offsets):
    global _CUDA_KERNEL
    from numba import cuda, float64, int64

    cuda_identity()
    if a.size > 4_000_000 or len(offsets) > 128:
        raise ValueError("CUDA directional work budget exceeded")
    # One deterministic block reduction per offset and cell block.
    # Partial sums are accumulated in float64 on the host in fixed order.
    if _CUDA_KERNEL is None:

        @cuda.jit
        def kernel(values, shifts, sums, counts):
            off = cuda.blockIdx.y
            block = cuda.blockIdx.x
            lane = cuda.threadIdx.x
            ss = cuda.shared.array(256, float64)
            nn = cuda.shared.array(256, int64)
            i = block * 256 + lane
            h, w = values.shape
            v = 0.0
            n = 0
            if i < h * w:
                r = i // w
                c = i % w
                rr = r + shifts[off, 0]
                cc = c + shifts[off, 1]
                if 0 <= rr < h and 0 <= cc < w:
                    x = values[r, c]
                    y = values[rr, cc]
                    if math.isfinite(x) and math.isfinite(y):
                        d = x - y
                        v = d * d
                        n = 1
            ss[lane] = v
            nn[lane] = n
            cuda.syncthreads()
            stride = 128
            while stride:
                if lane < stride:
                    ss[lane] += ss[lane + stride]
                    nn[lane] += nn[lane + stride]
                cuda.syncthreads()
                stride //= 2
            if lane == 0:
                sums[off, block] = ss[0]
                counts[off, block] = nn[0]

        _CUDA_KERNEL = kernel
    blocks = (a.size + 255) // 256
    shifts = np.asarray(offsets, dtype=np.int32)
    bytes_needed = a.nbytes + shifts.nbytes + 16 * len(offsets) * blocks
    free, _ = cuda.current_context().get_memory_info()
    if bytes_needed > min(512 * 1024**2, free * 0.25):
        raise RuntimeError("Insufficient CUDA figure memory budget")
    data = cuda.to_device(np.ascontiguousarray(a))
    d_shifts = cuda.to_device(shifts)
    sums = cuda.device_array((len(offsets), blocks), dtype=np.float64)
    counts = cuda.device_array((len(offsets), blocks), dtype=np.int64)
    _CUDA_KERNEL[(blocks, len(offsets)), 256](data, d_shifts, sums, counts)
    sums = sums.copy_to_host()
    counts = counts.copy_to_host()
    rows = []
    for ss, nn in zip(sums, counts):
        n = int(nn.sum())
        value = 0.5 * math.fsum(ss.tolist()) / n if n else None
        if n and not math.isfinite(value):
            raise ValueError("Nonfinite CUDA semivariance")
        rows.append((n, value))
    return rows, "cuda_fp64"
