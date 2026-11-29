"""Matched native reconstruction diagnostics and reproducible vector artifacts."""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import Polygon,box,mapping
from shapely.affinity import affine_transform
from rasterio.warp import transform_geom
from scripts import building_urban_upgrade as u
from vision.building_candidate_pool import mask,window,clip_candidate,oracle
from vision.building_accuracy import reference_trace,grid_contract,registration_audit
from vision.building_vector_reconstruction import polygon_of
from vision.building_dataset import canonical_sha
from vision.building_study_cache import sealed


def suite_rows(a,ds,p,old):
    """Frozen pilot sites and image-only ROI selection. Old raw ROI kept separate.

    Parent plan's model identities and full original prediction bundle are
    reused. No reference-driven choice of sites, windows or parameters.
    """
    _,receipt,reader=u.read_bundle(a.results/"unibuild",ds,lazy=True)
    if receipt["sha256"]!=p["semantic_bundle_sha256"]:raise ValueError("Semantic bundle differs.")
    by_id={r["id"]:r for r in ds["samples"] if r["split"]=="validation"}
    out=list(old);used={r["id"] for r in old}
    for site in u.PILOT:
        key="massgis2025-"+site
        if key in used:continue
        row=by_id[key]
        fields=reader[key][0]
        with rasterio.open(row["paths"]["image"]) as src:
            gsd=u.ground_sampling(src)
            roi=u.roi_window(src.shape,gsd,fields["probability"],fields["valid"],background=site.startswith("background-"))
        out.append({**row,"roi":roi,"resolved_only":True})
    return out


def diagnose(base,reconstructed,joint,pool,predictions,truth,eligible,valid,core,gsd,area):
    clipped=[];index_map={}
    for i,c in enumerate(pool):
        alt=clip_candidate(c,core,valid)
        if alt is not None:index_map[i]=len(clipped);clipped.append(alt)
    variants={}
    for name,limit in (("old",len(base)),("vector",len(base)+len(reconstructed)),("joint",len(pool))):
        sub=[clipped[j] for i,j in index_map.items() if i<limit]
        variants[name],_=oracle(sub,truth,eligible,gsd,core_area_m2=area)
    for threshold,old in variants["old"]["thresholds"].items():
        if variants["joint"]["thresholds"][threshold]["matched"]<old["matched"]:
            raise ValueError("Additive oracle regression.")
    traces={}
    for name in ("identity_selector_only","native_vector_reconstruction","joint_identity_reconstruction"):
        _,info=predictions[name]
        selected=[{"candidate_index":index_map[i]} for i in info["selected_indices"] if i in index_map]
        dispositions=[{**d,"candidate_index":index_map[d["candidate_index"]],
                       "blocking_candidates":[index_map[j] for j in d["blocking_candidates"] if j in index_map]}
                      for d in info["dispositions"] if d["candidate_index"] in index_map]
        limit={"identity_selector_only":len(base),"native_vector_reconstruction":len(base)+len(reconstructed),
               "joint_identity_reconstruction":len(pool)}[name]
        sub=[clipped[j] for i,j in index_map.items() if i<limit]
        traces[name]=reference_trace(sub,truth,eligible,gsd,{"selected":selected,"dispositions":dispositions},minimum_area=area)
    return {"oracles":variants,"per_reference":traces,"reference_used_only_after_prediction":True}


def export_vectors(output,row,extent,core,pool,prediction,valid):
    """Keep continuous fitted rings when they reproduce the chosen native mask.

    Export WGS84 geometry for interoperability and retain the native pixel
    geometry separately. Never claim fractional coordinates are survey accuracy.
    """
    pred,info=prediction;cy,cx,h,w=core;ey,ex=extent[:2]
    cut=pred[cy:cy+h,cx:cx+w]
    features=[];counts={"continuous":0,"native_polygon":0,"skipped_empty":0}
    with rasterio.open(row["paths"]["image"]) as src:
        transform=src.transform*Affine.translation(ex+cx,ey+cy);crs=src.crs
    for j,i in enumerate(info["selected_indices"],1):
        m=(cut==j)&valid
        if not m.any():counts["skipped_empty"]+=1;continue
        c=pool[i];rings=c.get("metadata",{}).get("rings_xy")
        poly=None
        if rings:
            p=Polygon(rings[0],rings[1:])
            p=affine_transform(p.intersection(box(cx,cy,cx+w,cy+h)),[1,0,0,1,-cx,-cy])
            if p.is_valid and not p.is_empty and np.array_equal(rasterize([(mapping(p),1)],out_shape=m.shape,dtype="uint8").astype(bool),m):
                poly=p;counts["continuous"]+=1
        if poly is None:
            from rasterio.features import shapes
            from shapely.geometry import shape,MultiPolygon
            parts=[shape(g) for g,n in shapes(m.astype(np.uint8),mask=m,connectivity=4) if n==1]
            poly=parts[0] if len(parts)==1 else MultiPolygon(parts)
            if not poly.is_valid:raise ValueError("Invalid raster-derived vector; refuse invalid export.")
            counts["native_polygon"]+=1
        world=affine_transform(poly,[transform.a,transform.b,transform.d,transform.e,transform.c,transform.f])
        geo=transform_geom(crs,"EPSG:4326",mapping(world))
        features.append({"type":"Feature","geometry":geo,"properties":{"instance":j,"source":c["source"],
                         "candidate_index":i,"native_pixel_geometry":mapping(poly)}})
    identity={"sample":row["id"],"source":row["image_sha256"],"extent":extent,"core":core,
              "features":features,"counts":counts}
    # JSON receipt, with GeoJSON FeatureCollection inside, makes native
    # geometry and original source identity auditable together.
    report=sealed({"schema":"native-vector-reconstruction-1",**identity,
                   "geojson":{"type":"FeatureCollection","features":features},
                   "native_grid_transform":list(transform)[:6],"native_crs":str(crs),"qualified":False})
    path=Path(output)/"native-vectors"/report["sha256"]/"vectors.json"
    u.atomic_json(path,report)
    return {"path":str(path),"sha256":report["sha256"],"counts":counts}


def alignment_template(row,extent,core):
    return {"schema":"native-reference-control-template-1","sample":row["id"],
        "image_sha256":row["image_sha256"],"labels_sha256":row["labels_sha256"],
        "instances_sha256":row.get("instances_sha256"),"extent":extent,"core":core,
        "reviewer":"","imagery_acquisition":"","reference_acquisition":"","evidence":"",
        "ties":[],"independent_alignment_verified":False}
