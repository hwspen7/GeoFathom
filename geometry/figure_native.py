"""Explicit C++/CUDA figure ABI with bounded buffers and FP64 calculations."""

import ctypes as ct
import os
import numpy as np
from .topology import _native

DP = ct.POINTER(ct.c_double)
IP = ct.POINTER(ct.c_int)
UP = ct.POINTER(ct.c_uint64)
BACKENDS = ("cpu", "cuda", "cpp", "cpp-cuda")


def library(backend):
    lib = _native()
    if lib is None or not hasattr(lib, "gf_figure_abi"):
        raise RuntimeError("Rebuild GeoFathom native figure kernels")
    lib.gf_figure_abi.argtypes = []
    lib.gf_figure_abi.restype = ct.c_int
    if lib.gf_figure_abi() != 1:
        raise RuntimeError("Native figure ABI mismatch")
    if backend == "cpp-cuda" and not hasattr(lib, "gf_figure_cuda_info"):
        raise RuntimeError(
            "Native library was built without CUDA figure kernels"
        )
    return lib


def _device():
    d = int(os.getenv("GEOFATHOM_CUDA_DEVICE_ID", "0"))
    if not 0 <= d <= 127:
        raise ValueError("Invalid CUDA device ordinal")
    return d


def identity(backend):
    from pathlib import Path
    from hashlib import sha256

    lib = library(backend)
    p = Path(lib._name)
    h = sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    result = {"abi": 1, "library_sha256": h.hexdigest()}
    if backend == "cpp-cuda":
        f = lib.gf_figure_cuda_info
        f.argtypes = [ct.c_int, IP]
        f.restype = ct.c_int
        data = (ct.c_int * 4)()
        if f(_device(), data) != 0:
            raise RuntimeError("Physical native CUDA device unavailable")
        result.update(
            device=_device(),
            compute_capability=list(data)[:2],
            runtime=data[2],
            driver=data[3],
        )
    return result


def _array(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.ndim != 2 or not 0 < a.size <= 4_000_000 or np.isinf(a).any():
        raise ValueError("Invalid bounded native figure field")
    return a


def pairs(a, offsets, backend):
    a = _array(a)
    shift = np.asarray(offsets, dtype=np.int64)
    if (
        shift.ndim != 2
        or shift.shape[1] != 2
        or not 1 <= len(shift) <= 128
        or np.any(np.abs(shift) > 4_000_000)
    ):
        raise ValueError("Invalid native directional offsets")
    shift = np.ascontiguousarray(shift, dtype=np.int32)
    sums = np.empty(len(shift))
    counts = np.empty(len(shift), np.uint64)
    lib = library(backend)
    gpu = backend == "cpp-cuda"
    f = getattr(lib, "gf_figure_cuda_pairs" if gpu else "gf_figure_pairs")
    f.argtypes = ([ct.c_int] if gpu else []) + [
        DP,
        ct.c_int,
        ct.c_int,
        IP,
        ct.c_int,
        DP,
        UP,
    ]
    f.restype = ct.c_int
    args = (
        a.ctypes.data_as(DP),
        a.shape[1],
        a.shape[0],
        shift.ctypes.data_as(IP),
        len(shift),
        sums.ctypes.data_as(DP),
        counts.ctypes.data_as(UP),
    )
    if f(*((_device(),) + args if gpu else args)) != 0:
        raise RuntimeError("Native directional reduction failed")
    return [
        (int(n), float(s * 0.5 / n) if n else None)
        for n, s in zip(counts, sums)
    ], "cpp_cuda_fp64" if gpu else "cpp_fp64"


def district_stats(a, side):
    a = _array(a)
    if type(side) is not int or not 1 <= side <= 4096:
        raise ValueError("Invalid native district side")
    h, w = a.shape
    out = np.empty(((h + side - 1) // side, (w + side - 1) // side, 5))
    f = library("cpp").gf_figure_districts
    f.argtypes = [DP, ct.c_int, ct.c_int, ct.c_int, DP]
    f.restype = ct.c_int
    if f(a.ctypes.data_as(DP), w, h, side, out.ctypes.data_as(DP)) != 0:
        raise RuntimeError("Native district statistics failed")
    return out


def rgba(a, lo, hi, clip, lut, backend):
    a = _array(a)
    lut = np.ascontiguousarray(lut, dtype=np.float64)
    if (
        lut.ndim != 2
        or lut.shape[1] != 4
        or not 4 <= len(lut) <= 65539
        or not np.isfinite(lut).all()
    ):
        raise ValueError("Invalid native RGBA lookup table")
    out = np.empty((*a.shape, 4))
    gpu = backend == "cpp-cuda"
    lib = library(backend)
    f = getattr(lib, "gf_figure_cuda_rgba" if gpu else "gf_figure_rgba")
    f.argtypes = ([ct.c_int] if gpu else []) + [
        DP,
        ct.c_size_t,
        ct.c_double,
        ct.c_double,
        ct.c_int,
        DP,
        ct.c_int,
        DP,
    ]
    f.restype = ct.c_int
    args = (
        a.ctypes.data_as(DP),
        a.size,
        lo,
        hi,
        int(clip),
        lut.ctypes.data_as(DP),
        len(lut) - 3,
        out.ctypes.data_as(DP),
    )
    if f(*((_device(),) + args if gpu else args)) != 0:
        raise RuntimeError("Native RGBA mapping failed")
    return out
