"""Explicit height-assisted relief displacement in a projected ground grid.

Only for imagery registered to the ground surface with known local viewing
geometry. Roof height samples must be co-registered in apparent image space.
This is a local parallel-ray approximation, not RPC bundle adjustment or a
surveyed footprint. No reference polygon is consulted.
"""
import numpy as np
from scipy import ndimage as ndi
from .building_candidate_pool import candidate,mask,window,validate_pool
from .building_unified_recovery import seam_alternatives,append_bounded,fixed_select


def relief_ground(pool,rgb,valid,height,height_valid,transform,unit_m,azimuth,zenith):
    """Recover the horizontal ground projection from observed roofs.

    azimuth: grid north clockwise toward the sensor, not sun azimuth.
    height: actual vertical metres above ground at apparent roof pixels.
    Require observed height support, reject variable-height or clipped roofs.
    """
    validate_pool(pool,valid.shape)
    if height.shape!=valid.shape or height_valid.shape!=valid.shape or height_valid.dtype!=np.bool_:
        raise ValueError("Relief height grid differs")
    if (not np.isfinite([unit_m,azimuth,zenith]).all() or unit_m<=0
            or not 0<=azimuth<360 or not 0<=zenith<65):
        raise ValueError("Invalid measured local view geometry")
    if not np.isfinite(height[height_valid]).all() or np.any(height[height_valid]<0):
        raise ValueError("Invalid observed height above ground")
    roof=[c for c in pool if c["family"]=="loft" and c["source"].split("@")[0]=="roof"]
    if not roof:raise ValueError("Explicit roof observations required for relief correction")
    support=np.zeros(valid.shape,np.float32)
    for c in roof:support[window(c)][mask(c)]=1
    # Reuse observed tile overlap, ignoring LOFT offsets in this branch:
    # physical heights, not LOFT predictions, determine displacement.
    p=[{**c,"metadata":{**c["metadata"],"roof_offset_xy":[0.,0.]}} for c in roof]
    joined=seam_alternatives(p,valid,support,loft_roof=True)
    M=np.asarray([[transform.a,transform.b],[transform.d,transform.e]],float)*unit_m
    if abs(np.linalg.det(M))<1e-12:raise ValueError("Degenerate ground grid")
    az=np.deg2rad(azimuth);angle=np.deg2rad(zenith)
    direction=np.array([np.sin(az),np.cos(az)])
    out=[];rejected={"truncated":0,"height_missing":0,"height_variable":0,"outside":0}
    for c in roof+joined:
        if c["metadata"].get("tile_edge",False):
            rejected["truncated"]+=1;continue
        sl=window(c);m=mask(c)
        ok=m&height_valid[sl]
        if ok.sum()<.90*m.sum():
            rejected["height_missing"]+=1;continue
        h=height[sl][ok];median=float(np.median(h))
        spread=float(np.quantile(h,.9)-np.quantile(h,.1))
        # A single horizontal footprint shift is not appropriate to a
        # stepped/variable-height roof with a large predicted displacement spread.
        if spread*np.tan(angle)>max(1.,float(np.linalg.norm(M,axis=0).min())*2):
            rejected["height_variable"]+=1;continue
        dx,dy=np.linalg.solve(M,median*np.tan(angle)*direction)
        y,x,hh,ww=c["box"];yy=y+int(np.rint(dy));xx=x+int(np.rint(dx))
        if min(yy,xx)<0 or yy+hh>valid.shape[0] or xx+ww>valid.shape[1] or (m&~valid[yy:yy+hh,xx:xx+ww]).any():
            rejected["outside"]+=1;continue
        d=candidate(m,offset=(yy,xx),family="loft",source="footprint@height-relief",
            representation="derived_mask",score=c["native_score"],metadata={"native_recovery":True,
             "height_m":median,"height_spread_m":spread,"relief_offset_xy":[float(dx),float(dy)]})
        if d:out.append(d)
    if not out:raise ValueError("No roof has sufficient measured relief support: "+str(rejected))
    out,drops=append_bounded([],out)
    ids,trace=fixed_select(out,rgb,np.zeros(valid.shape,np.float32),valid,ground=True)
    return ids,{"ground":out},{"selection":trace,"rejected":rejected,"budget_drops":drops,
        "geometry":"Height-assisted local parallel-ray ground projection; vertical-wall assumption; positional accuracy not established"}
