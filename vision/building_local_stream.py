"""Opt-in local object reconstruction on bounded disk-backed halos.

Separate from neural stream code so existing stitched prediction cache keys
are preserved. Uses the same native-grid writer and global instance stitch.
"""
from contextlib import ExitStack
import numpy as np
import rasterio
from rasterio.windows import Window
from .building_upgrade_stream import raster_profile, object_index
from .building_stream_instances import stream_instances
from .building_upgrade_geometry import reconstruct, add_supported, selective_geometry
from .building_identity_metrics import compact

def fuse_local_disk(source, probability, pix, sam, context, destination, scratch, gsd, *,
              risk=None, policy=None, router=None, size=1024, stride=768, halo=128,
              object_reconstruction=True):
    """Complete reconstruction on bounded whole-object halos, then global IDs.

    Every neural stage is already on the native grid. Complete source object
    boxes expand a tile up to 4M pixels. Objects exceeding that local refinement
    budget keep their source support and are explicitly counted as deferred.
    """
    paths = [pix, sam, context]+([risk] if risk is not None else [])
    indices = [object_index(p) for p in paths]
    statistics = {"windows": 0, "expanded_windows": 0, "oversized_object_references": 0,
                  "courtyards_recovered": 0, "shadow_rejected": 0,
                  "maximum_window_pixels": 0, "full_scene_array_allocated": False,
                  "object_reconstruction_enabled":bool(object_reconstruction), "object_transactions":0,
                  "local_courtyards_recovered":0}
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64*1024**2))
        image = stack.enter_context(rasterio.open(source))
        pro = stack.enter_context(rasterio.open(probability))
        models = [stack.enter_context(rasterio.open(p)) for p in paths]
        grid = (image.shape, image.crs, image.transform)
        if (not image.crs or any((s.shape, s.crs, s.transform) != grid for s in [pro, *models])
                or pro.dtypes[0] != "float32" or pro.nodata != -1
                or any(s.dtypes[0] != "int32" or s.nodata != -1 for s in models)):
            raise ValueError("Large reconstruction requires aligned native prediction grids.")
        out = stack.enter_context(rasterio.open(destination, "w", **raster_profile(image), dtype="int32", nodata=-1))
        def read(y, x, h, w):
            y0, x0 = max(0, y-halo), max(0, x-halo)
            y1, x1 = min(image.height, y+h+halo), min(image.width, x+w+halo)
            deferred = False
            # Expand only IDs touching the requested tile. Recursively adding
            # every object visible in a halo could chase neighboring roofs
            # across an entire dense city and exhaust an otherwise safe budget.
            bounds = [y0, x0, y1, x1]
            for src, index in zip(models, indices):
                ids = np.unique(src.read(1, window=Window(x, y, w, h)))
                ids = ids[ids > 0]
                if len(ids):
                    bounds[0] = min(bounds[0], int(index["top"][ids].min()))
                    bounds[1] = min(bounds[1], int(index["left"][ids].min()))
                    bounds[2] = max(bounds[2], int(index["bottom"][ids].max())+1)
                    bounds[3] = max(bounds[3], int(index["right"][ids].max())+1)
            if (bounds[2]-bounds[0])*(bounds[3]-bounds[1]) > 4_194_304:
                deferred = True
                statistics["oversized_object_references"] += 1
            else:
                y0, x0, y1, x1 = bounds
            window = Window(x0, y0, x1-x0, y1-y0)
            data = image.read([1, 2, 3], window=window, masked=True)
            valid = ~np.ma.getmaskarray(data).any(0)
            p = pro.read(1, window=window)
            arrays = [src.read(1, window=window) for src in models]
            if not np.array_equal(p >= 0, valid) or any(not np.array_equal(a >= 0, valid) for a in arrays):
                raise ValueError("Large reconstruction observed masks disagree.")
            arrays = [compact(np.maximum(a, 0)) for a in arrays]
            payload = (np.moveaxis(data.filled(0), 0, -1), valid, p, arrays,
                       (y-y0, x-x0, h, w), deferred)
            statistics["windows"] += 1
            statistics["expanded_windows"] += int(window.height != h or window.width != w)
            statistics["maximum_window_pixels"] = max(statistics["maximum_window_pixels"], int(window.width*window.height))
            return payload, valid[y-y0:y-y0+h, x-x0:x-x0+w]

        def predict(payload):
            rgb, valid, p, arrays, crop, deferred = payload
            # Full source IDs are preserved through the final global stitch;
            # uncertain partial context must not merge neighboring buildings.
            if deferred or (not any(a.any() for a in arrays) and not np.any(valid & (p >= .5))):
                ids = arrays[0]
            else:
                fields = {"probability": p, "valid": valid}
                ids, diagnostic = reconstruct(*arrays[:3], fields, rgb, gsd, policy=policy, router=router)
                statistics["courtyards_recovered"] += diagnostic["courtyards"]["recovered"]
                statistics["shadow_rejected"] += diagnostic["courtyards"]["shadow_rejected"]
                if len(arrays) == 4:
                    from .building_instances import separate_components
                    fast = separate_components(valid & (p >= .5), np.maximum(p, 0), seed_distance=6, graph=True).astype(np.int32)
                    ids = selective_geometry(ids, arrays[3], fast, fields, gsd, mode="split")[0]
                    ids = add_supported(ids, arrays[3], p, valid, gsd)[0]
            if object_reconstruction and not deferred and ids.any():
                from .building_local_reconstruction import local_reconstruct, optimize_local_geometry
                from .building_instances import separate_components
                fields={"probability":p,"valid":valid}
                fast=separate_components(valid&(p>=.5),np.maximum(p,0),seed_distance=6,graph=True).astype(np.int32)
                views={"pix":("pix",arrays[0]),"sam":("sam",arrays[1]),
                       "context":("pix",arrays[2]),"semantic":("semantic",fast)}
                if len(arrays)==4:
                    views["risk"]=("sam",arrays[3])
                ids,diag=local_reconstruct(ids,views,fields,rgb,gsd,max_transactions=256)
                _,ids,geo=optimize_local_geometry(ids,views,fields,rgb,gsd)
                statistics["object_transactions"]+=sum(diag["accepted"].values())
                statistics["local_courtyards_recovered"]+=geo["courtyards"].get("recovered",0)
            y, x, h, w = crop
            return compact(ids[y:y+h, x:x+w])

        def write(y, ids, valid):
            out.write(np.where(valid, ids, -1).astype(np.int32), 1, window=Window(0, y, image.width, len(ids)))
        diagnostic = stream_instances(image.shape, predict, read, write, scratch,
            size=size, stride=stride, maximum_windows=16384, scratch_budget_bytes=8*1024**3,
            split_local_components=False)
    return {**statistics, "mosaic": diagnostic, "local_refinement_pixel_budget": 4_194_304,
            "gdal_cache_bytes": 64*1024**2,
            "native_scene_pixels": image.width*image.height,
            "counts_scope": "Processing events in overlapping windows; not unique final-object counts.",
            "qualification": "operator_local_unqualified_large_reconstruction"}
