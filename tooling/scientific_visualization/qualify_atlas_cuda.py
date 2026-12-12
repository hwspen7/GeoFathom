"""Real-device numerical parity and measured CUDA timings; no simulated PASS."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
from pathlib import Path
import time
import numpy as np
from intelligence.research_figure_acceleration import cuda_identity, directional_semivariance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--side", type=int, default=1024)
    p.add_argument("--backend", choices=("cuda", "cpp-cuda"), default="cuda")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if not 32 <= args.side <= 2000 or not 1 <= args.repeats <= 10:
        p.error("Invalid benchmark bounds")
    if args.backend == "cpp-cuda":
        from geometry.figure_native import identity

        device = identity(args.backend)
    else:
        from numba import config

        if config.ENABLE_CUDASIM:
            raise RuntimeError("CUDA simulation is not hardware qualification")
        device = cuda_identity()
    rng = np.random.default_rng(912)
    a = rng.normal(size=(args.side, args.side))
    a[::17, ::11] = np.nan
    offsets = [
        (dr * k, dc * k)
        for dr, dc in ((0, 1), (-1, 0), (-1, 1), (-1, -1))
        for k in range(1, 9)
    ]

    def measured(backend):
        started = time.perf_counter()
        r, actual = directional_semivariance(a, offsets, backend)
        return r, actual, time.perf_counter() - started

    cpu, _, cpu_cold = measured("cpu")
    gpu, actual, gpu_cold = measured(args.backend)
    if actual != (
        "cpp_cuda_fp64" if args.backend == "cpp-cuda" else "cuda_fp64"
    ):
        raise RuntimeError("Unexpected numerical backend")
    max_error = 0.0

    def compare(first, second):
        nonlocal max_error
        for (n, v), (m, w) in zip(first, second):
            if (
                n != m
                or (n and not np.isclose(v, w, rtol=1e-12, atol=1e-12))
                or (not n and w is not None)
            ):
                raise RuntimeError("CUDA numerical parity failed")
            if n:
                max_error = max(max_error, abs(v - w))

    compare(cpu, gpu)
    cpu_times = []
    gpu_times = []
    for _ in range(args.repeats):
        c, _, t = measured("cpu")
        cpu_times.append(t)
        g, _, t = measured(args.backend)
        gpu_times.append(t)
        compare(c, g)
    summary = {
        "passed": True,
        "device": device,
        "shape": list(a.shape),
        "offsets": len(offsets),
        "max_absolute_error": max_error,
        "cpu_cold_seconds": cpu_cold,
        "cuda_cold_seconds": gpu_cold,
        "cpu_warm_seconds": cpu_times,
        "cuda_warm_seconds": gpu_times,
        "warm_speedup": float(np.median(cpu_times) / np.median(gpu_times)),
        "scope": "FP64 directional semivariance including transfers; not PNG/SVG rendering or end-to-end atlas speedup.",
    }
    if args.backend == "cpp-cuda":
        from geometry.figure_native import rgba
        from matplotlib import colormaps
        from matplotlib.colors import Normalize

        cm = colormaps["viridis"].with_extremes(
            bad="#e3e7ea", under="#102030", over="#f0e0d0"
        )
        norm = Normalize(-2.0, 2.0)
        lut = np.concatenate(
            (
                cm(np.arange(cm.N)),
                cm(np.ma.array([-1.0, 2.0, 0.0], mask=[False, False, True])),
            )
        )

        # Benchmark the actual FP64 color stage separately from layout and
        # compression. Include data transfers and verify every pixel.
        def color(backend):
            started = time.perf_counter()
            out = (
                cm(norm(np.ma.masked_invalid(a)))
                if backend == "reference"
                else rgba(a, -2.0, 2.0, False, lut, backend)
            )
            return out, time.perf_counter() - started

        reference, _ = color("reference")
        timings = {k: [] for k in ("reference", "cpp", "cpp-cuda")}
        for _ in range(args.repeats):
            for k in timings:
                out, t = color(k)
                timings[k].append(t)
                if not np.array_equal(reference, out):
                    raise RuntimeError("Native RGBA pixel parity failed")
        summary["rgba"] = {
            "exact_pixel_parity": True,
            "pixels": a.size,
            "timings_seconds": timings,
            "cpp_speedup": float(
                np.median(timings["reference"]) / np.median(timings["cpp"])
            ),
            "cuda_speedup": float(
                np.median(timings["reference"]) / np.median(timings["cpp-cuda"])
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
