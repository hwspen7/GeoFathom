"""Disk-backed native instance stitching with global connected identities."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np
from skimage.measure import label
from imagery.raster import RasterError
from .building_external import windows
from .building_mosaic import InstanceTile, core_windows, overlap_matches
from .building_stream import stream_plan

MAX_LOCAL_OBJECTS = 500_000
MAX_LINKS = 2_000_000
MAX_COMPONENTS = 500_000
MAX_SCRATCH_BYTES = 4 * 1024**3


def stream_instances(
    shape,
    predict,
    read,
    write,
    scratch,
    *,
    size=224,
    stride=168,
    maximum_windows=4096,
    scratch_budget_bytes=MAX_SCRATCH_BYTES,
    split_local_components=True,
):
    """Spool tiles, link mutual-best overlaps, then relabel row bands in two passes.

    Model predictions are evaluated once per observed tile. Disk-backed
    provisional bands permit disconnected fragments to receive distinct
    global IDs without retaining a full-scene label raster in memory.
    """
    plan = stream_plan(shape, size, stride, maximum_windows=maximum_windows)
    h, w = map(int, shape)
    tiles = windows(shape, size, stride)
    cores = core_windows(tiles, shape)
    scratch = Path(scratch)
    required = (
        4 * sum(th * tw for _, _, th, tw in tiles) + 8 * h * w + 16 * 1024**2
    )
    if not MAX_SCRATCH_BYTES <= scratch_budget_bytes <= 8 * 1024**3:
        raise RasterError("Invalid explicit scratch allowance.")
    if (
        required > scratch_budget_bytes
        or shutil.disk_usage(scratch).free < required
    ):
        raise RasterError("Insufficient bounded instance-stream scratch space.")
    with TemporaryDirectory(prefix="instance-spool-", dir=scratch) as temp:
        root = Path(temp)
        parents = {}
        members = {}

        def tile_path(i):
            return root / f"tile-{i:06d}.npy"

        def find(k):
            while parents[k] != k:
                parents[k] = parents[parents[k]]
                k = parents[k]
            return k

        for i, (y, x, th, tw) in enumerate(tiles):
            rgb, valid = read(y, x, th, tw)
            if valid.shape != (th, tw) or valid.dtype != np.bool_:
                raise RasterError("Invalid streaming instance validity grid.")
            ids = (
                np.asarray(predict(rgb))
                if valid.any()
                else np.zeros((th, tw), np.int32)
            )
            if (
                ids.shape != (th, tw)
                or ids.dtype != np.int32
                or np.any(ids < 0)
                or int(ids.max()) > 20000
            ):
                raise RasterError("Invalid streaming tile instance grid.")
            values = np.where(valid, ids, 0)
            if split_local_components:
                ids = label(values, background=0, connectivity=1).astype(
                    np.int32
                )
            else:
                # Already-global IDs can have two arms inside one window and
                # connect outside it. Do not discard that observed identity.
                from .building_identity_metrics import compact

                ids = compact(values)
            if int(ids.max()) > 20000:
                raise RasterError("Tile component budget exceeded.")
            for value in np.unique(ids):
                if value:
                    k = (i, int(value))
                    parents[k] = k
                    members[k] = {i}
            if len(parents) > MAX_LOCAL_OBJECTS:
                raise RasterError(
                    "Streaming instance graph exceeds object budget."
                )
            np.save(
                tile_path(i),
                np.where(valid, ids, -1).astype(np.int32),
                allow_pickle=False,
            )

        def load(i):
            y, x, _, _ = tiles[i]
            return InstanceTile(
                y, x, np.maximum(np.load(tile_path(i), allow_pickle=False), 0)
            )

        edges = []
        ambiguous = 0
        for i, (y, x, th, tw) in enumerate(tiles):
            a = load(i)
            for j in range(i + 1, len(tiles)):
                yy, xx, hh, ww = tiles[j]
                if yy >= y + th:
                    break
                if xx >= x + tw or xx + ww <= x:
                    continue
                matches, rejected = overlap_matches(a, load(j))
                ambiguous += rejected
                edges.extend(
                    (v[0], v[1], (i, v[2]), (j, v[3])) for v in matches
                )
                if len(edges) > MAX_LINKS:
                    raise RasterError(
                        "Streaming instance graph exceeds edge budget."
                    )
        joined = conflicts = 0
        for _, _, a, b in sorted(
            edges, key=lambda v: (-v[0], -v[1], v[2], v[3])
        ):
            a, b = find(a), find(b)
            if a == b:
                continue
            if members[a] & members[b]:
                conflicts += 1
                continue
            if b < a:
                a, b = b, a
            parents[b] = a
            members[a].update(members.pop(b))
            joined += 1
        roots = {}
        component_parent = [0]
        bands = []
        prev_value = prev_component = None

        def component_root(i):
            while component_parent[i] != i:
                component_parent[i] = component_parent[component_parent[i]]
                i = component_parent[i]
            return i

        i = 0
        foreground = 0
        valid_pixels = 0
        while i < len(tiles):
            y, _, bh, _ = cores[i]
            band = np.zeros((bh, w), np.int32)
            while i < len(tiles) and cores[i][0] == y:
                cy, cx, ch, cw = cores[i]
                ty, tx, _, _ = tiles[i]
                raw = np.load(tile_path(i), allow_pickle=False)
                values = raw[cy - ty : cy - ty + ch, cx - tx : cx - tx + cw]
                remap = np.zeros(max(0, int(raw.max())) + 1, np.int32)
                for value in np.unique(values):
                    if value > 0:
                        k = find((i, int(value)))
                        remap[value] = roots.setdefault(k, len(roots) + 1)
                band[:, cx : cx + cw] = np.where(
                    values < 0, -1, remap[np.maximum(values, 0)]
                )
                tile_path(i).unlink()
                i += 1
            valid = band >= 0
            values = np.maximum(band, 0)
            local = label(values, background=0, connectivity=1).astype(np.int32)
            n = int(local.max())
            offset = len(component_parent) - 1
            if offset + n > MAX_COMPONENTS:
                raise RasterError("Streaming component budget exceeded.")
            component_parent.extend(range(offset + 1, offset + n + 1))
            local[local > 0] += offset
            if prev_value is not None:
                common = (prev_value == values[0]) & (values[0] > 0)
                for a, b in np.unique(
                    np.column_stack((prev_component[common], local[0, common])),
                    axis=0,
                ):
                    a, b = component_root(int(a)), component_root(int(b))
                    if a != b:
                        component_parent[max(a, b)] = min(a, b)
            prev_value = values[-1].copy()
            prev_component = local[-1].copy()
            foreground += int((local > 0).sum())
            valid_pixels += int(valid.sum())
            path = root / f"band-{y:06d}.npy"
            np.save(
                path,
                np.where(valid, local, -1).astype(np.int32),
                allow_pickle=False,
            )
            bands.append((y, path))
        mapping = np.zeros(len(component_parent), np.int32)
        global_ids = {}
        for i in range(1, len(mapping)):
            r = component_root(i)
            mapping[i] = global_ids.setdefault(r, len(global_ids) + 1)
        emitted = 0
        for y, path in bands:
            local = np.load(path, allow_pickle=False)
            valid = local >= 0
            ids = mapping[np.maximum(local, 0)]
            write(y, ids, valid)
            emitted += len(local)
        if emitted != h:
            raise RasterError("Incomplete instance streaming coverage.")
        return {
            **plan,
            "scratch_budget_bytes": required,
            "local_instances": len(parents),
            "accepted_links": joined,
            "ambiguous_links": ambiguous,
            "conflicting_links": conflicts,
            "instances": len(global_ids),
            "foreground_pixels": foreground,
            "valid_pixels": valid_pixels,
            "unknown_pixels": h * w - valid_pixels,
            "emitted_rows": emitted,
            "ownership": "disjoint_midpoint_cores_global_connected_ids",
            "limitation": "Unmatched seam fragments remain separate; bounded in-memory graph.",
        }
