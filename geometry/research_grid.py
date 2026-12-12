"""Shared bounded native-grid tile plan and exact common-support reductions."""

import ctypes as ct
from dataclasses import dataclass
import math
import os
import numpy as np
from .topology import _native

MAX_RESEARCH_CELLS = 8_000_000


def _symbol(name):
    lib = _native()
    fn = getattr(lib, name, None) if lib is not None else None
    if fn is None and os.getenv("GEOFATHOM_REQUIRE_NATIVE") == "1":
        raise RuntimeError("Rebuild the native library: missing " + name)
    return fn


@dataclass(frozen=True)
class TilePlan:
    width: int
    height: int
    halo: int
    side: int
    read_cells: int
    backend: str

    @property
    def count(self):
        return ((self.width + self.side - 1) // self.side) * (
            (self.height + self.side - 1) // self.side
        )

    def windows(self):
        fn = _symbol("gf_research_tile_at")
        if fn is not None:
            fn.argtypes = [ct.c_int] * 4 + [ct.c_size_t, ct.POINTER(ct.c_int)]
            fn.restype = ct.c_int
        nx = (self.width + self.side - 1) // self.side
        for ordinal in range(self.count):
            if fn is not None:
                out = (ct.c_int * 8)()
                if (
                    fn(
                        self.width,
                        self.height,
                        self.side,
                        self.halo,
                        ordinal,
                        out,
                    )
                    != 1
                ):
                    raise RuntimeError("Native tile layout failed")
                values = tuple(out)
            else:
                x = (ordinal % nx) * self.side
                y = (ordinal // nx) * self.side
                w = min(self.side, self.width - x)
                h = min(self.side, self.height - y)
                a = max(0, x - self.halo)
                b = max(0, y - self.halo)
                values = (
                    x,
                    y,
                    w,
                    h,
                    a,
                    b,
                    min(self.width, x + w + self.halo) - a,
                    min(self.height, y + h + self.halo) - b,
                )
            x, y, w, h, a, b, rw, rh = values
            if rw * rh > self.read_cells or not (
                0 <= a <= x < x + w <= a + rw <= self.width
                and 0 <= b <= y < y + h <= b + rh <= self.height
            ):
                raise RuntimeError("Invalid bounded tile layout")
            yield values


def plan_tiles(
    width, height, halo, memory_mb, *, preferred=512, bytes_per_cell=2048
):
    if not all(
        type(n) is int
        for n in (width, height, halo, memory_mb, preferred, bytes_per_cell)
    ):
        raise ValueError("Integer tile resource parameters required")
    if not (
        1 <= width <= 20000
        and 1 <= height <= 20000
        and 0 <= halo <= 64
        and 16 <= memory_mb <= 512
        and 1 <= preferred <= 4096
        and bytes_per_cell >= 1
    ):
        raise ValueError("Invalid tile resource parameters")
    # Half of the declared budget is reserved for Python/GDAL, mask packing,
    # reductions and small buffers. This is admission, not a hard RSS limit.
    import psutil
    from terrain.compute_resources import _cgroup_memory, active_limits

    host = psutil.virtual_memory()
    _, available = _cgroup_memory(int(host.total), int(host.available))
    limits = active_limits()
    budget = min(
        memory_mb * 1024**2,
        available // 4,
        limits.memory_bytes if limits else memory_mb * 1024**2,
    )
    read_cells = min(100_000_000, (budget // 2) // bytes_per_cell)
    side = math.isqrt(read_cells) - 2 * halo
    fn = _symbol("gf_research_tile_side")
    if fn is not None:
        fn.argtypes = [ct.c_int, ct.c_size_t, ct.c_int]
        fn.restype = ct.c_int
        side = fn(halo, read_cells, preferred)
    else:
        side = min(side, preferred)
    if side < 1:
        raise ValueError("Insufficient memory for the requested neighborhood")
    return TilePlan(
        width,
        height,
        halo,
        side,
        read_cells,
        "cpp" if fn is not None else "python",
    )


def reduce_multiscale(z, valid, core, radii):
    z = np.ascontiguousarray(z, dtype=np.float64)
    valid = np.ascontiguousarray(valid, dtype=np.uint8)
    if (
        z.ndim != 2
        or z.shape != valid.shape
        or not (2 <= len(radii) <= 4)
        or (
            any(type(r) is not int or not 1 <= r <= 4 for r in radii)
            or list(radii) != sorted(set(radii))
        )
    ):
        raise ValueError("Invalid multiscale tile")
    x, y, w, h = core
    H, W = z.shape
    if not (0 <= x < x + w <= W and 0 <= y < y + h <= H):
        raise ValueError("Invalid tile core")
    fn = _symbol("gf_research_multiscale_reduce")
    if fn is not None:
        D = ct.POINTER(ct.c_double)
        B = ct.POINTER(ct.c_uint8)
        fn.argtypes = (
            [D, B]
            + [ct.c_int] * 6
            + [ct.POINTER(ct.c_int), ct.c_int, ct.POINTER(ct.c_size_t), D]
        )
        fn.restype = ct.c_int
        rr = (ct.c_int * len(radii))(*radii)
        n = ct.c_size_t()
        out = np.empty((len(radii), 3), dtype=np.float64)
        if (
            fn(
                z.ctypes.data_as(D),
                valid.ctypes.data_as(B),
                W,
                H,
                x,
                y,
                w,
                h,
                rr,
                len(radii),
                ct.byref(n),
                out.ctypes.data_as(D),
            )
            != 1
        ):
            raise ValueError("Native multiscale reduction failed")
        return n.value, out, "cpp"
    radius = radii[-1]
    a, b = max(y, radius), min(y + h, H - radius)
    c, d = max(x, radius), min(x + w, W - radius)
    out = np.zeros((len(radii), 3))
    if a >= b or c >= d:
        return 0, out, "numpy"
    view = np.lib.stride_tricks.sliding_window_view
    mask = valid.astype(bool) & np.isfinite(z)
    common = view(mask, (2 * radius + 1, 2 * radius + 1))[
        a - radius : b - radius, c - radius : d - radius
    ].all(axis=(-1, -2))
    n = int(common.sum())
    if n:
        center = z[a:b, c:d][common]
        for i, r in enumerate(radii):
            cells = view(z, (2 * r + 1, 2 * r + 1))[
                a - r : b - r, c - r : d - r
            ][common]
            delta = cells - center[:, None, None]
            tri = np.sqrt(np.square(delta).sum(axis=(-1, -2)))
            tpi = -delta.sum(axis=(-1, -2)) / ((2 * r + 1) ** 2 - 1)
            out[i] = (tri.mean(), tpi.mean(), tpi.var() * n)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite tile statistics")
    return n, out, "numpy"


# The archive still has independent byte limits. Larger grids are admitted
# by memory and algorithm semantics, not by reducing the source resolution.
MAX_NATIVE_EVIDENCE_CELLS = 1_000_000
MAX_OPTICAL_EVIDENCE_CELLS = 4_000_000
GLOBAL_TERRAIN_TOOLS = frozenset(
    {
        "hydrology_conditioning",
        "hydrology_flow",
        "hydrology_network",
        "hydrology_sensitivity",
        "hydrology_runoff_scenario",
        "hydrology_hand",
        "hydrology_diffusive_wave",
        "terrain_uncertainty",
    }
)


def grid_cap(tool, max_pixels, memory_mb):
    if tool == "terrain_multiscale":
        return min(MAX_RESEARCH_CELLS, max_pixels)
    if tool == "terrain_morphology":
        # Full-resolution evidence buffers plus bounded tile work.
        return min(
            MAX_NATIVE_EVIDENCE_CELLS, max_pixels, memory_mb * 1024**2 // 96
        )
    if tool in ("optical_profile", "optical_change"):
        # Disk-backed index fields; exact quantiles need a global numeric vector.
        return min(
            MAX_OPTICAL_EVIDENCE_CELLS, max_pixels, memory_mb * 1024**2 // 64
        )
    if tool in ("terrain_surface_geometry", "terrain_horizon"):
        return min(250_000, max_pixels, memory_mb * 1024**2 // 512)
    if tool in GLOBAL_TERRAIN_TOOLS:
        # Global graph/field algorithms must retain the full AOI topology.
        # Conservative admission estimate, not a hard operating-system limit.
        return min(
            MAX_NATIVE_EVIDENCE_CELLS, max_pixels, memory_mb * 1024**2 // 512
        )
    raise ValueError("Unknown research grid execution policy")


def accumulate_d8(receivers, valid):
    """Return None only when optional native acceleration is unavailable."""
    fn = _symbol("gf_research_d8_accumulate")
    if fn is None:
        return None
    receivers = np.ascontiguousarray(receivers, dtype=np.int64)
    valid = np.ascontiguousarray(valid, dtype=np.uint8)
    if receivers.shape != valid.shape or not receivers.size:
        raise ValueError("Unaligned D8 graph inputs")
    out = np.empty(receivers.shape, np.int64)
    indegree = np.empty(receivers.shape, np.uint8)
    queue = np.empty(receivers.size, np.uint32)
    I = ct.POINTER(ct.c_int64)
    B = ct.POINTER(ct.c_uint8)
    U = ct.POINTER(ct.c_uint32)
    fn.argtypes = [I, B, ct.c_size_t, I, B, U]
    fn.restype = ct.c_int
    status = fn(
        receivers.ctypes.data_as(I),
        valid.ctypes.data_as(B),
        receivers.size,
        out.ctypes.data_as(I),
        indegree.ctypes.data_as(B),
        queue.ctypes.data_as(U),
    )
    if status != 1:
        raise ValueError("Invalid or nonconservative D8 receiver graph")
    return out


def morphology_tile(z, valid, core, dx, dy, method):
    z = np.ascontiguousarray(z, dtype=np.float64)
    valid = np.ascontiguousarray(valid, dtype=np.uint8)
    if (
        z.ndim != 2
        or z.shape != valid.shape
        or method not in ("horn", "zevenbergen_thorne")
    ):
        raise ValueError("Invalid native morphology tile")
    x, y, w, h = core
    H, W = z.shape
    if not (0 <= x < x + w <= W and 0 <= y < y + h <= H):
        raise ValueError("Invalid morphology core")
    names = ("slope_map", "aspect_map", "tri", "tpi", "curvature")
    fn = _symbol("gf_research_morphology_tile")
    if fn is None:
        if (
            min(z.shape) < 3
            or not np.lib.stride_tricks.sliding_window_view(
                valid.astype(bool), (3, 3)
            )
            .all(axis=(-1, -2))
            .any()
        ):
            return {name: np.full((h, w), np.nan) for name in names}, "numpy"
        from terrain.professional import derivatives

        result = derivatives(z, valid.astype(bool), dx, dy, method)
        return {
            name: result[name][y : y + h, x : x + w] for name in names
        }, "numpy"
    D = ct.POINTER(ct.c_double)
    B = ct.POINTER(ct.c_uint8)
    fn.argtypes = (
        [D, B] + [ct.c_int] * 6 + [ct.c_double, ct.c_double, ct.c_int, D]
    )
    fn.restype = ct.c_int
    out = np.empty((5, h, w), np.float64)
    count = fn(
        z.ctypes.data_as(D),
        valid.ctypes.data_as(B),
        W,
        H,
        x,
        y,
        w,
        h,
        dx,
        dy,
        0 if method == "horn" else 1,
        out.ctypes.data_as(D),
    )
    if count < 0 or count != int(np.isfinite(out[0]).sum()):
        raise ValueError(
            "Native morphology failed or returned inconsistent support"
        )
    return dict(zip(names, out)), "cpp"
