"""Loss-aware, bounded native raster previews (all finite cells represented)."""
import math
import numpy as np


def make_preview(values,grid,quantity,unit):
    h,w=values.shape;rows=min(h,32);cols=min(w,32)
    ys=np.linspace(0,h,rows+1,dtype=int);xs=np.linspace(0,w,cols+1,dtype=int)
    finite=values[np.isfinite(values)]
    if not len(finite):raise ValueError("No finite raster preview.")
    lo=float(finite.min());hi=float(finite.max());counts=[];means=[]
    for y0,y1 in zip(ys,ys[1:]):
        for x0,x1 in zip(xs,xs[1:]):
            z=values[y0:y1,x0:x1];z=z[np.isfinite(z)]
            counts.append(int(len(z)))
            means.append(min(float(z.max()),max(float(z.min()),float(z.mean()))) if len(z) else None)
    return {"protocol":"native_block_mean_v1","quantity":quantity,"unit":unit,"grid":grid,"rows":rows,"cols":cols,
            "row_edges":ys.tolist(),"column_edges":xs.tolist(),"counts":counts,"means":means,
            "minimum":lo,"maximum":hi,"valid_pixels":int(len(finite)),
            "qualification":"Each displayed tile is the mean of every finite native cell in its block; not a resampled scientific result. Empty tiles are NoData."}


def validate_preview(p,maximum_count):
    rows=p["rows"];cols=p["cols"];grid=p["grid"];h,w=grid["shape"]
    if p["protocol"]!="native_block_mean_v1" or type(rows) is not int or type(cols) is not int or not 1<=rows<=min(32,h) or not 1<=cols<=min(32,w):
        raise ValueError("Invalid scientific preview dimensions.")
    yy=p["row_edges"];xx=p["column_edges"];values=p["means"];counts=p["counts"]
    if yy!=np.linspace(0,h,rows+1,dtype=int).tolist() or xx!=np.linspace(0,w,cols+1,dtype=int).tolist() or len(values)!=rows*cols or len(counts)!=rows*cols:
        raise ValueError("Invalid preview block partition.")
    if not isinstance(grid["crs"],str) or len(grid["affine"])!=9 or not all(math.isfinite(x) for x in grid["affine"]):
        raise ValueError("Invalid preview grid.")
    low=p["minimum"];high=p["maximum"]
    if not math.isfinite(low) or not math.isfinite(high) or high<low:raise ValueError("Invalid preview range.")
    for j,(n,z) in enumerate(zip(counts,values)):
        y,x=divmod(j,cols);capacity=(yy[y+1]-yy[y])*(xx[x+1]-xx[x])
        if type(n) is not int or not 0<=n<=capacity or (not n and z is not None) or (n and (isinstance(z,bool) or not isinstance(z,(int,float)) or not math.isfinite(z) or not low<=z<=high)):
            raise ValueError("Invalid preview block mean or count.")
    if not 0<sum(counts)==p["valid_pixels"]<=maximum_count:raise ValueError("Preview support count mismatch.")
