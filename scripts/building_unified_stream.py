"""Disk-backed unified inference. Each observed window runs the same AOI chain.

All window results are byte-checked before global stitching. Interrupted work
reuses completed windows; no historical model/training cache is modified.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import rasterio
from rasterio.windows import Window
from imagery.store import file_sha256
from vision.building_study_cache import sealed,read_sealed,open_workspace
from vision.building_stream_instances import stream_instances
from vision.building_stream_vectors import export_stream_vectors
from vision.building_upgrade_stream import raster_profile
from scripts.building_urban_upgrade import atomic_json,hashes


def run_stream(a,*,runner=None,size=1024,stride=768):
    if a.output.exists():raise ValueError("Choose a fresh unified output")
    if runner is None:
        from scripts.building_unified_aoi import run as runner
    source_sha=file_sha256(a.source)
    def digest(p):
        return file_sha256(p) if p and Path(p).is_file() else None
    height_path=getattr(a,"height_raster",None)
    if a.geometry=="relief-ground" and not height_path:raise ValueError("Measured height raster required")
    height_sha=digest(height_path)
    identity={"schema":"unified-stream-work","source":source_sha,"models":a.models,
        "geometry":a.geometry,"size":size,"stride":stride,"allow_partial":a.allow_partial,
        "runtime":digest(a.runtime),"height_sha256":height_sha,"view_azimuth":getattr(a,"view_azimuth",None),"view_zenith":getattr(a,"view_zenith",None),"proposal":digest(a.proposal_checkpoint/"report.json") if a.proposal_checkpoint else None,
        "native":digest(a.native_checkpoint/"report.json") if a.native_checkpoint else None,
        "implementation":hashes(("scripts/building_unified_aoi.py","scripts/building_unified_stream.py",
          "vision/building_unified_recovery.py","vision/building_dense_recovery.py","vision/building_native_recovery.py"))}
    root,_=open_workspace(a.work/"stream",identity,True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    completed=[]
    with rasterio.Env(GDAL_CACHEMAX=64*1024**2,GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(a.source) as src, TemporaryDirectory(prefix=".unified-stream-",dir=a.output.parent) as tmp:
        if not src.crs or src.transform.is_identity or src.count<3 or any(d!="uint8" for d in src.dtypes[:3]):
            raise ValueError("Require aligned georeferenced uint8 RGB")
        if height_path:
            with rasterio.open(height_path) as hs:
                if hs.count!=1 or (hs.shape,hs.crs,hs.transform)!=(src.shape,src.crs,src.transform):raise ValueError("Height grid differs")
        stage=Path(tmp)/"result";stage.mkdir()
        def read(y,x,h,w):
            win=Window(x,y,w,h)
            raw=src.read([1,2,3],window=win,masked=True)
            valid=~np.ma.getmaskarray(raw).any(0)
            if not valid.any():return np.zeros((h,w),np.int32),valid
            tile=root/f"{y:06d}-{x:06d}";tile.mkdir(exist_ok=True)
            image=tile/"source.tif"
            if not image.exists():
                with TemporaryDirectory(dir=tile) as td:
                    p=Path(td)/"source.tif"
                    with rasterio.open(p,"w",driver="GTiff",height=h,width=w,count=3,dtype="uint8",
                            crs=src.crs,transform=src.window_transform(win)) as ds:
                        ds.write(np.where(valid[None],raw.data,0));ds.write_mask(valid.astype(np.uint8)*255)
                    p.replace(image)
            with rasterio.open(image) as saved:
                if saved.shape!=(h,w) or saved.crs!=src.crs or saved.transform!=src.window_transform(win) or not np.array_equal(saved.read(),np.where(valid[None],raw.data,0)) or not np.array_equal((saved.read_masks()>0).all(0),valid):
                    raise ValueError("Cached stream source differs")
            out=tile/"result";height_tile=None
            if height_path:
                height_tile=tile/"height.tif"
                with rasterio.open(height_path) as hs:
                    values=hs.read(1,window=win,masked=True)
                    known=~np.ma.getmaskarray(values)
                    if not height_tile.exists():
                        with TemporaryDirectory(dir=tile) as td:
                            p=Path(td)/"height.tif"
                            with rasterio.open(p,"w",driver="GTiff",height=h,width=w,count=1,dtype="float32",
                                crs=src.crs,transform=src.window_transform(win)) as ds:
                                ds.write(np.where(known,values.data,0).astype(np.float32),1);ds.write_mask(known.astype(np.uint8)*255)
                            p.replace(height_tile)
                    with rasterio.open(height_tile) as saved:
                        if saved.shape!=(h,w) or saved.crs!=src.crs or saved.transform!=src.window_transform(win) or not np.array_equal(saved.read(1),np.where(known,values.data,0).astype(np.float32)) or not np.array_equal(saved.read_masks(1)>0,known):
                            raise ValueError("Cached height tile differs")
            if not out.exists():runner(SimpleNamespace(**{**vars(a),"source":image,"work":tile/"cache","output":out,"height_raster":height_tile}))
            m=read_sealed(out/"manifest.json")
            if m["source_sha256"]!=file_sha256(image) or m["requested"]!=a.models or m["shape"]!=[h,w] or m["schema"]!="building-unified-aoi":
                raise ValueError("Stream window receipt differs")
            actual=set(m["completed"]);requested=set(a.models)
            if actual-set(requested) or set(m["blocked"])!=requested-actual:raise ValueError("Inconsistent stream model coverage")
            if m["blocked"] and not a.allow_partial:raise ValueError("Partial stream window")
            if file_sha256(out/"instances.tif")!=m["artifacts"]["instances.tif"]:raise ValueError("Stream instance bytes differ")
            with rasterio.open(out/"instances.tif") as ds:
                ids=ds.read(1)
                if ds.shape!=(h,w) or ds.crs!=src.crs or ds.transform!=src.window_transform(win) or ds.nodata!=-1 or ds.dtypes[0]!="int32" or not np.array_equal(ids>=0,valid):
                    raise ValueError("Stream result grid differs")
            completed.append({"window":[y,x,h,w],"receipt":m["sha256"],"completed":m["completed"],"blocked":m["blocked"],"geometry":m["geometry_definition"]})
            return np.maximum(ids,0),valid
        profile=raster_profile(src)
        with rasterio.open(stage/"instances.tif","w",**profile,dtype="int32",nodata=-1) as dst, rasterio.open(stage/"mask.tif","w",**profile,dtype="uint8",nodata=255) as msk:
            def write(y,ids,valid):
                w=Window(0,y,src.width,len(ids))
                dst.write(np.where(valid,ids,-1).astype(np.int32),1,window=w)
                msk.write(np.where(valid,ids>0,255).astype(np.uint8),1,window=w)
            diag=stream_instances(src.shape,lambda x:x,read,write,tmp,size=size,stride=stride,maximum_windows=16384,scratch_budget_bytes=8*1024**3)
        geo=export_stream_vectors(stage/"instances.tif",stage,diag["instances"])
        if digest(a.runtime)!=identity["runtime"]:raise ValueError("Runtime changed during stream")
        if a.proposal_checkpoint and digest(a.proposal_checkpoint/"report.json")!=identity["proposal"]:raise ValueError("Proposal checkpoint report changed during stream")
        if a.native_checkpoint and digest(a.native_checkpoint/"report.json")!=identity["native"]:raise ValueError("Native checkpoint report changed during stream")
        if height_path and file_sha256(height_path)!=height_sha:raise ValueError("Height raster changed during stream")
        if file_sha256(a.source)!=source_sha:raise ValueError("Source changed during stream")
        common=sorted(set(a.models).intersection(*(set(t["completed"]) for t in completed))) if completed else []
        blocked={k:sum(k in t["blocked"] for t in completed) for k in a.models if any(k in t["blocked"] for t in completed)}
        manifest=sealed({"schema":"building-unified-stream","mode":"unified","model":{"name":" + ".join(common)},
            "source_sha256":source_sha,"shape":list(src.shape),"requested":a.models,"completed":common,"blocked_windows":blocked,
            "valid_pixels":diag["valid_pixels"],"unknown_pixels":diag["unknown_pixels"],"geometry":geo,
            "stream":diag,"windows":completed,"geometry_definition":a.geometry,
            "qualification":"operator_local_candidate_not_independent_accuracy","qualified":False,
            "artifacts":{p.name:file_sha256(p) for p in stage.iterdir()}})
        atomic_json(stage/"manifest.json",manifest);stage.replace(a.output)
    return manifest
