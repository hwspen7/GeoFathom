"""Georeferenced footprint artifacts with guarded geometry and topology audit."""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
from shapely.geometry import shape,mapping
from shapely.strtree import STRtree
from imagery.raster import RasterError
from .building_outline import fitted_outline


def export_footprints(destination,ids,valid,source,*,probability=None):
    if (ids.shape!=valid.shape or ids.dtype!=np.int32 or valid.dtype!=np.bool_
            or np.any(ids<0) or np.any((ids>0)&~valid)):
        raise RasterError("Invalid geographic instance support.")
    root=Path(destination)
    with rasterio.open(source) as src:
        if not src.crs or src.transform.is_identity or src.shape!=ids.shape:
            raise RasterError("AOI output requires a real aligned source CRS and transform.")
        crs,transform=src.crs,src.transform
    profile={"driver":"GTiff","width":ids.shape[1],"height":ids.shape[0],"count":1,
             "crs":crs,"transform":transform,"compress":"deflate","tiled":True,
             "blockxsize":256,"blockysize":256}
    with rasterio.open(root/"instances.tif","w",**profile,dtype="int32",nodata=-1) as dst:
        dst.write(np.where(valid,ids,-1).astype(np.int32),1)
    with rasterio.open(root/"mask.tif","w",**profile,dtype="uint8",nodata=255) as dst:
        dst.write(np.where(valid,ids>0,255).astype(np.uint8),1)
    if probability is not None:
        if (probability.shape!=ids.shape or not np.isfinite(probability).all()
                or np.any((probability[valid]<0)|(probability[valid]>1))):
            raise RasterError("Invalid georeferenced probability field.")
        with rasterio.open(root/"probability.tif","w",**profile,dtype="float32",nodata=-1) as dst:
            dst.write(np.where(valid,probability,-1).astype(np.float32),1)
    native=[];geo=[];geoms=[];statuses={};seen=set()
    for geom,value in shapes(ids,mask=ids>0,transform=transform,connectivity=4):
        identifier=int(value);polygon=shape(geom)
        if identifier in seen or not polygon.is_valid or polygon.is_empty:
            raise RasterError("Output requires unique connected valid instance geometry.")
        seen.add(identifier)
        refined,diag=fitted_outline(polygon,transform)
        if not refined.is_valid or refined.is_empty:
            raise RasterError("Guarded geometry failed validity.")
        status=diag["outline_status"];statuses[status]=statuses.get(status,0)+1
        pixel_area=float(polygon.area/abs(transform.a*transform.e-transform.b*transform.d))
        props={"instance_id":identifier,"pixel_area":int(round(pixel_area)),
               "outline_status":status}
        if crs.is_projected:
            factor=crs.linear_units_factor[1]
            props.update(area_m2=float(refined.area*factor**2),perimeter_m=float(refined.length*factor))
        native.append({"type":"Feature","properties":props,"geometry":mapping(refined)})
        wgs=transform_geom(crs,"EPSG:4326",mapping(refined),antimeridian_cutting=True,precision=-1)
        g=shape(wgs)
        if g.is_empty or not g.is_valid or not all(np.isfinite(g.bounds)) or not (
            -180.000001<=g.bounds[0]<=g.bounds[2]<=180.000001 and -90.000001<=g.bounds[1]<=g.bounds[3]<=90.000001):
            raise RasterError("WGS84 footprint transform is not valid.")
        geo.append({"type":"Feature","properties":props,"geometry":wgs});geoms.append(refined)
    if geoms:
        tree=STRtree(geoms)
        comparisons=0
        for i,g in enumerate(geoms):
            for j in tree.query(g):
                if j<=i: continue
                comparisons+=1
                if comparisons>2_000_000:
                    raise RasterError("Topology audit exceeds its comparison allowance.")
                if g.intersection(geoms[j]).area>max(1e-8,min(g.area,geoms[j].area)*1e-9):
                    raise RasterError("Positive-area overlap in final building topology.")
    else:
        comparisons=0
    (root/"footprints-native.json").write_text(json.dumps({"type":"FeatureCollection","coordinate_space":"native_crs",
        "crs_wkt":crs.to_wkt(),"features":native},allow_nan=False),encoding="utf-8")
    (root/"footprints.geojson").write_text(json.dumps({"type":"FeatureCollection","features":geo},allow_nan=False),encoding="utf-8")
    return {"features":len(geo),"valid_geometry":True,"positive_area_overlap":0,
            "topology_pairs_checked":comparisons,"outline_statuses":statuses,
            "area_units":"projected_square_metres" if crs.is_projected else "pixel_area_only",
            "crs":str(crs),"transform":list(transform),"positional_accuracy":"not_established"}
