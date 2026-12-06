"""Full-AOI finite-neighborhood research on the original projected source grid."""
from pathlib import Path
import math
import shutil
import tempfile
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window,from_bounds
from rasterio.warp import transform_geom
from shapely.geometry import shape,box
from geometry.measure import measure_geometry
from geometry.research_grid import MAX_RESEARCH_CELLS,plan_tiles,reduce_multiscale
from jobs.reproducibility import canonical_hash
from terrain.engine import _check_dem
from imagery.raster import RasterError


def multiscale(path,payload,check):
    geometry=payload["geometry"]
    measure_geometry(geometry)
    if geometry["type"] not in ("Polygon","MultiPolygon"):
        raise RasterError("Select a polygon research area.")
    radii=payload["options"]["radii"]; halo=max(radii)
    memory=payload.get("memory_mb",64)
    check()
    with rasterio.open(path) as src:
        _check_dem(src)
        projected=transform_geom("EPSG:4326",src.crs,geometry)
        boundary=shape(projected)
        raw=from_bounds(*boundary.bounds,transform=src.transform)
        x,y=math.floor(raw.col_off),math.floor(raw.row_off)
        x1,y1=math.ceil(raw.col_off+raw.width),math.ceil(raw.row_off+raw.height)
        window=Window(x,y,x1-x,y1-y).intersection(Window(0,0,src.width,src.height))
        width,height=int(window.width),int(window.height)
        ngrid=width*height
        cap=min(MAX_RESEARCH_CELLS,payload["max_pixels"])
        if ngrid>cap or min(width,height)<2*halo+1:
            raise RasterError("Multiscale research exceeds the approved native grid budget or lacks neighborhood support.")
        affine=src.window_transform(window)
        dx,dy=abs(affine.a),abs(affine.e)
        tiles=plan_tiles(width,height,halo,memory)
        from imagery.store import imagery_dir
        scratch=imagery_dir()/".research-scratch";scratch.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(scratch).free<ngrid+16*1024**2:
            raise RasterError("Insufficient research scratch space.")
        covered_count=valid_count=common_count=0
        stats=np.zeros((len(radii),3))
        backends=set()
        with tempfile.TemporaryDirectory(prefix="multiscale-",dir=scratch) as directory:
            mask=np.memmap(Path(directory)/"support.bin",mode="w+",dtype=np.uint8,shape=(height,width))
            try:
                for cx,cy,cw,ch,rx,ry,rw,rh in tiles.windows():
                    check()
                    read=Window(window.col_off+rx,window.row_off+ry,rw,rh)
                    samples=src.read(1,window=read,masked=True).astype(np.float64)
                    z=samples.filled(np.nan)
                    covered=geometry_mask([projected],out_shape=z.shape,transform=src.window_transform(read),invert=True)
                    valid=covered&np.isfinite(z)&~np.ma.getmaskarray(samples)
                    ox,oy=cx-rx,cy-ry
                    core=(slice(oy,oy+ch),slice(ox,ox+cw))
                    covered_count+=int(covered[core].sum())
                    local=valid[core]
                    valid_count+=int(local.sum())
                    mask[cy:cy+ch,cx:cx+cw]=local
                    n,m,backend=reduce_multiscale(z,valid,(ox,oy,cw,ch),radii)
                    backends.add(backend)
                    if n:
                        total=common_count+n
                        delta=m[:,1]-stats[:,1]
                        stats[:,2]+=m[:,2]+delta**2*(common_count*n/total)
                        stats[:,:2]+=(m[:,:2]-stats[:,:2])*(n/total)
                        common_count=total
                check()
                if not (0<common_count<=valid_count<=covered_count<=ngrid):
                    raise RasterError("No complete common-support terrain neighborhoods.")
                # Exact existing support identity: global row-major packed mask.
                packed=np.packbits(mask).tobytes().hex()
                support=canonical_hash({"shape":[height,width],"affine":list(affine),
                                        "crs":str(src.crs),"mask":packed})
            finally:
                mask._mmap.close()
        if not np.isfinite(stats).all():
            raise RasterError("Nonfinite multiscale reduction.")
        rows=[{"radius":r,"radius_east_m":r*dx,"radius_north_m":r*dy,
               "tri_mean_m":float(stats[i,0]),"tpi_mean_m":float(stats[i,1]),
               "tpi_sd_m":math.sqrt(max(0.,float(stats[i,2])/common_count))}
              for i,r in enumerate(radii)]
        overlap=min(100.,100*boundary.intersection(box(*src.bounds)).area/boundary.area)
        return {"valid_pixels":valid_count,"covered_pixels":covered_count,
                "window_pixels":ngrid,"cell_area_m2":dx*dy,"source_overlap_pct":overlap,
                "valid_fraction":valid_count/covered_count,"support_sha256":support,
                "common_pixels":common_count,"scales":rows,
                "tri_scale_difference_m":rows[-1]["tri_mean_m"]-rows[0]["tri_mean_m"],
                "streaming":{"protocol":"geofathom-halo-reduction-1","core_side":tiles.side,
                             "halo_cells":halo,"tiles":tiles.count,"max_read_cells":tiles.read_cells,
                             "tile_backend":tiles.backend,"reduction_backends":sorted(backends),
                             "source_resolution_m":[dx,dy],"resampling":"none",
                             "processed_core_cells":ngrid},
                "warning":"TRI uses the root sum of squared neighbor differences; all scales use identical valid centers. Full native-grid halo reduction; no tile-local resampling. Sensitivity is not accuracy."}
