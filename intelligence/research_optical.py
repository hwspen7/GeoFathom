"""Calibrated optical ecology on exact native grids and explicit QA support.

No model selects band roles, radiometric scales, or cloud semantics. Operator
attestation is required, and metadata is applied before production index kernels.
"""
import math
import numpy as np
from jobs.reproducibility import canonical_hash

ROLES={
    "ndvi":("nir","red"),"evi":("nir","red","blue"),"evi2":("nir","red"),
    "savi":("nir","red"),"msavi2":("nir","red"),"osavi":("nir","red"),
    "gndvi":("nir","green"),"ndwi":("green","nir"),"mndwi":("green","swir1"),
    "ndmi":("nir","swir1"),"nbr":("nir","swir2"),"nbr2":("swir1","swir2"),
    "bsi":("swir1","red","nir","blue"),"ndsi":("green","swir1"),"ndre":("nir","rededge")}
TOOLS={"optical_profile","optical_change"}


def reflectance(path,geometry,roles,config,cap,check):
    import rasterio
    from rasterio.features import geometry_window,geometry_mask
    from rasterio.warp import transform_geom
    from imagery.remote_kernels import quality_mask
    from terrain.projection import grid_scale_error_percent
    with rasterio.open(path) as src:
        if not src.crs or not src.crs.is_projected or src.crs.linear_units.lower() not in ("metre","meter","metres","meters"):
            raise ValueError("Optical research requires a projected metric native grid.")
        if abs(src.transform.b)>1e-9 or abs(src.transform.d)>1e-9 or src.transform.a<=0 or src.transform.e>=0:
            raise ValueError("Optical research requires north-up native imagery.")
        grid_scale_error_percent(src)
        geom=transform_geom("EPSG:4326",src.crs,geometry)
        window=geometry_window(src,[geom])
        if window.width*window.height>cap:raise ValueError("Optical native AOI exceeds pixel or memory budget.")
        affine=src.window_transform(window)
        covered=geometry_mask([geom],out_shape=(int(window.height),int(window.width)),transform=affine,invert=True)
        if not covered.any():raise ValueError("No native pixel centers in the AOI.")
        mask=covered.copy()
        qa=config.get("qa_band")
        if qa is not None:
            if src.scales[qa-1]!=1 or src.offsets[qa-1]!=0:raise ValueError("Quality codes must be unscaled.")
            raw=src.read(qa,window=window,masked=True).astype(np.float64).filled(np.nan)
            raw[~covered]=np.nan
            mask &= quality_mask(raw,config["qa_scheme"])==1
        qa_pixels=int(mask.sum())
        bands={}
        for role in roles:
            check()
            index=config["bands"][role]
            scale=float(src.scales[index-1]);offset=float(src.offsets[index-1])
            if not math.isfinite(scale) or not math.isfinite(offset) or scale<=0:
                raise ValueError("Invalid reflectance band calibration metadata.")
            raw=src.read(index,window=window,masked=True).astype(np.float64).filled(np.nan)
            data=raw*scale+offset
            # A physically bounded reflectance protocol; do not clip or
            # silently convert raw DN to reflectance. Invalid values excluded.
            mask &= np.isfinite(data)&(data>=0)&(data<=1)
            bands[role]=data
        grid={"shape":list(covered.shape),"affine":list(affine),"crs":str(src.crs)}
        return {k:np.where(mask,x,np.nan) for k,x in bands.items()},mask,covered,grid,qa_pixels,abs(affine.a*affine.e)


def _read(path,geometry,options,config,cap,check):
    from imagery.remote_kernels import optical
    bands,mask,covered,grid,qa,cell=reflectance(path,geometry,ROLES[options["index"]],config,cap,check)
    values=optical(options["index"],bands,options)
    mask &= np.isfinite(values)
    if not mask.any():raise ValueError("No usable calibrated, QA-valid optical pixels.")
    return np.where(mask,values,np.nan),mask,covered,grid,qa,cell


def execute(path,after,payload,check):
    config=payload["optical_config"];options=payload["options"]
    cap=min(250000,payload["max_pixels"],payload["memory_mb"]*1024**2//256)
    before,valid,covered,grid,qa,cell=_read(path,payload["geometry"],options,config,cap,check)
    result={"index":options["index"],"covered_pixels":int(covered.sum()),"window_pixels":int(covered.size),
            "cell_area_m2":cell,"qa_valid_pixels":qa,"before_valid_pixels":int(valid.sum())}
    from .research_preview import make_preview
    if after is not None:
        second,other,other_covered,other_grid,other_qa,other_cell=_read(after,payload["geometry"],options,config,cap,check)
        if grid!=other_grid or cell!=other_cell or not np.array_equal(covered,other_covered):
            raise ValueError("Optical change requires exactly aligned native AOI grids; no implicit resampling.")
        result.update(after_valid_pixels=int(other.sum()),after_qa_valid_pixels=other_qa)
        valid &= other
        if not valid.any():raise ValueError("No common valid optical support across dates.")
        delta=second[valid]-before[valid];threshold=options["change_threshold"]
        result["preview"]=make_preview(np.where(valid,second-before,np.nan),grid,options["index"]+" change","index")
        gain=int((delta>=threshold).sum());loss=int((delta<=-threshold).sum())
        result.update(before_mean=float(before[valid].mean()),after_mean=float(second[valid].mean()),
                      mean_change=float(delta.mean()),mean_absolute_change=float(np.abs(delta).mean()),
                      gain_pixels=gain,loss_pixels=loss,stable_pixels=int(delta.size)-gain-loss)
    else:
        data=before[valid];q=np.quantile(data,[.05,.5,.95])
        result["preview"]=make_preview(before,grid,options["index"],"index")
        selected=int((data>=options["threshold"]).sum())
        lo=float(data.min());hi=float(data.max())
        # A floating-point reduction may exceed an identical min/max by one ULP.
        # Bound the mean by the mathematical range; center before variance.
        mean=min(hi,max(lo,lo+float(np.mean(data-lo))))
        result.update(index_min=lo,index_max=hi,index_mean=mean,
                      index_sd=float(np.sqrt(np.mean((data-mean)**2))),index_p05=float(q[0]),index_median=float(q[1]),index_p95=float(q[2]),
                      selected_pixels=selected,selected_area_m2=selected*cell,selected_fraction=selected/int(valid.sum()))
    count=int(valid.sum())
    result.update(valid_pixels=count,valid_fraction=count/result["covered_pixels"],
                  support_sha256=canonical_hash({**grid,"mask":np.packbits(valid).tobytes().hex()}))
    result["warning"]="Native center-cell AOI statistics on operator-confirmed calibrated reflectance; metadata scale/offset applied. QA semantics are operator-approved; cloud-free status without QA is attested, not independently verified. Index thresholds and changes are spectral proxies, not independently validated land cover, biomass, burn severity or flood extent."
    check()
    return result
