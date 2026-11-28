"""Compare pretrained external predictions on the original validation chips.

No test selection or external model execution occurs here. A real model receipt
is required for every validation image; partial smoke runs cannot be ranked.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.features import shapes

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from imagery.store import file_sha256
from vision.building_dataset import load_dataset,canonical_sha
from vision.building_external import (CATALOG,read_prediction,polygon_fields,
    supported_instances,vector_consensus,corroborated_additions)
from vision.building_prediction import predict_image
from vision.building_ensemble_study import ensemble_fields
from vision.building_study import aggregate,balanced_validation_score,score_fields,_identity
from vision.building_router import image_features,crossfit_router,structure_features,guarded_router
from vision.building_shape_consensus import refined_corroboration
from vision.building_object_risk import object_examples,calibrate,structural_examples,structural_calibration
from scripts.building_advanced_study import BASELINE,code_identity,select


def read_bundle(path,dataset,*,split="validation",protocol_sha256=None):
    if split not in ("validation","test") or (split=="test")!=(protocol_sha256 is not None):
        raise ValueError("Test bundles require the frozen protocol hash.")
    root=Path(path).resolve()
    m=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    name=m.get("model",{}).get("name")
    if (name not in CATALOG or m.get("sha256")!=canonical_sha({k:v for k,v in m.items() if k!="sha256"})
            or m.get("dataset_fingerprint")!=dataset["fingerprint"] or m.get("test_evaluated") is not False
            or m["model"].get("revision")!=CATALOG[name]["revision"]
            or m.get("settings",{}).get("split")!=split
            or m["settings"].get("holdout_protocol_sha256")!=protocol_sha256
            or m["settings"].get("checkpoint_loading")!="weights_only"):
        raise ValueError("Invalid external validation receipt.")
    rows=[r for r in dataset["samples"] if r["split"]==split]
    entries=m.get("samples",[])
    if len(entries)!=len(rows) or len({r["id"] for r in entries})!=len(rows):
        raise ValueError("Incomplete external validation coverage; smoke runs are not rankable.")
    by_id={e["id"]:e for e in entries}
    result={}
    for i,r in enumerate(rows):
        e=by_id[r["id"]]
        expected=f"sample-{i:06d}"
        if e["folder"]!=expected:
            raise ValueError("Unexpected prediction folder.")
        field,ids,receipt=read_prediction(root/expected,r["paths"]["image"],name)
        if (receipt["sha256"]!=e["prediction_sha256"] or receipt["model"]!=m["model"]
                or receipt["settings"]!=m["settings"]):
            raise ValueError("External prediction receipt differs from its bundle.")
        result[r["id"]]=(field,ids,receipt)
    return name,m,result


def recipes(names):
    result=[{"name":"baseline","kind":"semantic",**BASELINE}]
    if "unibuild" in names:
        for weight in (0.,.25,.5,.75):
            for threshold in (.30,.35,.50,.65):
                for mode in ("adaptive","graph"):
                    result.append({"name":"unibuild","kind":"semantic","baseline_weight":weight,
                                   "probability_threshold":threshold,"instance_mode":mode,"seed_distance":6})
    vectors=[n for n in ("sampolybuild","pix2poly") if n in names]
    for name in vectors:
        result.append({"name":name,"kind":"native_instances","support":None})
        for semantic in ("baseline","unibuild") if "unibuild" in names else ("baseline",):
            for support in (.35,.50,.65):
                result.append({"name":name,"kind":"supported_instances","semantic":semantic,"support":support})
    if len(vectors)==2:
        for primary,secondary in (vectors,vectors[::-1]):
            for semantic in ("baseline","unibuild") if "unibuild" in names else ("baseline",):
                result.append({"name":"consensus","kind":"consensus","primary":primary,"secondary":secondary,
                               "semantic":semantic,"agreement":.5,"support":.5})
    if set(("unibuild","pix2poly","sampolybuild"))<=set(names):
        result.append({"name":"corroborated","kind":"corroborated_additive",
                       "primary":"pix2poly","secondary":"sampolybuild","semantic":"unibuild",
                       "agreement":.6,"support":.7})
        result.append({"name":"refined_corroboration","kind":"refined_corroboration",
                       "primary":"pix2poly","secondary":"sampolybuild","semantic":"unibuild",
                       "agreement":.6,"support":.7})
    return result


def evaluate(recipe,base,external,row):
    kind=recipe["kind"];diag=None
    if kind=="semantic":
        if recipe["name"]=="baseline":
            fields=base
        else:
            uni=external["unibuild"][0]
            fields=ensemble_fields(uni,base,recipe["baseline_weight"])
        metrics,ids=score_fields(fields,row,recipe["probability_threshold"],recipe["instance_mode"],recipe["seed_distance"])
    else:
        name=recipe["name"]
        if kind=="native_instances":
            ids=external[name][1]
            diag=external[name][2]["diagnostics"]
        else:
            semantic=base if recipe["semantic"]=="baseline" else external["unibuild"][0]
            if kind=="supported_instances":
                ids=supported_instances(external[name][1],semantic,threshold=recipe["support"])
            elif kind in ("corroborated_additive","refined_corroboration"):
                from vision.building_instances import separate_components
                valid=semantic["valid"];p=semantic["probability"]
                fast=separate_components(valid&(p>=.5),np.maximum(p,0),seed_distance=6,graph=True).astype(np.int32)
                combine=refined_corroboration if kind=="refined_corroboration" else corroborated_additions
                ids,diag=combine(external[recipe["primary"]][1],fast,
                    external[recipe["secondary"]][1],semantic,agreement=recipe["agreement"],support=recipe["support"])
            else:
                ids,diag=vector_consensus(external[recipe["primary"]][1],external[recipe["secondary"]][1],
                    semantic,agreement=recipe["agreement"],support=recipe["support"])
        fields=polygon_fields(ids,base["valid"])
        metrics,ids=score_fields(fields,row,.5,instance_override=ids)
    if kind!="semantic":
        metrics["probability_calibration"]="not_applicable_binary_instance_support"
    return metrics,ids,fields,diag


def export_native(path,row,ids,fields,recipe):
    """Native raster IDs and vector features; pixel-only CRS remains unspecified."""
    path.mkdir(parents=True,exist_ok=False)
    with rasterio.open(row["paths"]["image"]) as src:
        profile=src.profile.copy();transform=src.transform;crs=src.crs
    profile.update(driver="GTiff",count=1,dtype="int32",nodata=None,compress="deflate")
    with rasterio.open(path/"instances.tif","w",**profile) as dst:
        dst.write(ids.astype(np.int32),1)
    profile.update(dtype="uint8",nodata=255)
    with rasterio.open(path/"mask.tif","w",**profile) as dst:
        dst.write(np.where(fields["valid"],ids>0,255).astype(np.uint8),1)
    if recipe["kind"]=="semantic":
        profile.update(dtype="float32",nodata=-1)
        with rasterio.open(path/"probability.tif","w",**profile) as dst:
            dst.write(np.where(fields["valid"],fields["probability"],-1).astype(np.float32),1)
    features=[{"type":"Feature","properties":{"instance_id":int(v)},"geometry":g}
              for g,v in shapes(ids.astype(np.int32),mask=ids>0,transform=transform)]
    # GeoJSON RFC7946 expects longitude/latitude. Keep native coordinates in a
    # clearly marked custom feature bundle rather than claiming WGS84.
    (path/"footprints.json").write_text(json.dumps({"type":"FeatureCollection","features":features,
        "coordinate_space":"native_crs" if crs else "pixel_grid",
        "crs_wkt":crs.to_wkt() if crs else None},allow_nan=False),encoding="utf-8")


def public_aggregate(records,recipe):
    result=aggregate(records)
    if recipe["kind"]!="semantic":
        result.update({"brier_score":None,"ece":None,"ece_aggregation":None,
                       "probability_calibration":"not_applicable_binary_instance_support"})
    return result


def run(dataset_path,baseline,bundles,output,device):
    output=Path(output)
    if output.exists():
        raise ValueError("Choose a fresh comparison output.")
    if len(baseline)!=2 or baseline[0]==baseline[1] or not 1<=len(bundles)<=3:
        raise ValueError("Choose two baseline models and one to three external bundles.")
    dataset=load_dataset(dataset_path)
    rows=[r for r in dataset["samples"] if r["split"]=="validation"]
    # Explicit memory admission before importing all candidate arrays. This
    # estimate bounds retained grids, not all temporary geometry allocations.
    pixels=0
    for row in rows:
        with rasterio.open(row["paths"]["image"]) as src:
            pixels+=src.width*src.height
    if pixels*(24+12*len(bundles))>768*1024**2:
        raise ValueError("External comparison retained grids exceed the 768 MiB allowance.")
    ids=[_identity(m) for m in baseline]
    upstream={};fields={}
    for bundle in bundles:
        name,manifest,results=read_bundle(bundle,dataset)
        if name in upstream:
            raise ValueError("Duplicate external candidate.")
        upstream[name]=manifest;fields[name]=results
    grid=recipes(upstream)
    records=[[] for _ in grid];cached=[];risk_rows=[];structural_rows=[]
    code=canonical_sha({"core":code_identity(),"study":file_sha256(Path(__file__)),
                        "router":file_sha256(Path(__file__).resolve().parents[1]/"vision/building_router.py"),
                        "object_risk":file_sha256(Path(__file__).resolve().parents[1]/"vision/building_object_risk.py"),
                        "shape_consensus":file_sha256(Path(__file__).resolve().parents[1]/"vision/building_shape_consensus.py")})
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".external-study-",dir=output.parent) as temp:
        stage=Path(temp)/"result";stage.mkdir()
        for i,row in enumerate(rows):
            print(f"validation {i+1}/{len(rows)} {row['id']}",flush=True)
            base=ensemble_fields(*[predict_image(row["paths"]["image"],m,device=device,augmentation="flips") for m in baseline],.5)
            external={name:results[row["id"]] for name,results in fields.items()}
            if any(not np.array_equal(base["valid"],x[0]["valid"]) for x in external.values()):
                raise ValueError("Candidate and baseline source validity differ.")
            cached.append((row,base,external))
            for j,r in enumerate(grid):
                metrics,instance,field,diag=evaluate(r,base,external,row)
                if (r.get("name")=="unibuild" and r.get("baseline_weight")==0.
                        and r.get("probability_threshold")==.5 and r.get("instance_mode")=="graph"
                        and "instances" in row["paths"]):
                    with rasterio.open(row["paths"]["instances"]) as ref, rasterio.open(row["paths"]["labels"]) as labels:
                        truth=ref.read(1);valid=field["valid"]&(labels.read_masks(1)>0)
                    risk_rows.extend({**e,"group":row["group"],"split":row["split"]}
                                     for e in object_examples(instance,truth,field["probability"],valid))
                    if "pix2poly" in external and "sampolybuild" in external:
                        structural_rows.extend({**e,"group":row["group"],"split":row["split"]}
                            for e in structural_examples(instance,truth,field["probability"],valid,
                                                         external["pix2poly"][1],external["sampolybuild"][1]))
                records[j].append({"sample_id":row["id"],"region":row["region"],"group":row["group"],
                    "metrics":metrics,"external_diagnostics":diag})
        router={"evaluated":False,"reason":"Both fixed Fast and Precision candidates are required.","qualified":False}
        guarded={"evaluated":False,"qualified":False,"reason":"Missing fixed candidates."}
        fast_recipe={"name":"unibuild","kind":"semantic","baseline_weight":0.,
                     "probability_threshold":.5,"instance_mode":"graph","seed_distance":6}
        precision_recipe={"name":"pix2poly","kind":"native_instances","support":None}
        if fast_recipe in grid and precision_recipe in grid:
            fast_records=records[grid.index(fast_recipe)]
            precision_records=records[grid.index(precision_recipe)]
            evidence=[]
            for row,a,b in zip(rows,fast_records,precision_records):
                with rasterio.open(row["paths"]["image"]) as ds:
                    rgb=ds.read([1,2,3],masked=True)
                valid=~np.ma.getmaskarray(rgb).any(0)
                evidence.append({"sample_id":row["id"],"group":row["group"],"region":row["region"],
                    "split":row["split"],"features":image_features(np.moveaxis(rgb.data,0,-1),valid),
                    "structure_features":structure_features(np.moveaxis(rgb.data,0,-1),valid),
                    "fast_score":balanced_validation_score([a])["balanced_f1"],
                    "precision_score":balanced_validation_score([b])["balanced_f1"]})
            router=crossfit_router(evidence)
            guarded=guarded_router(evidence)
        winner=select(records,grid,0)
        folds=[];crossfit=[]
        for group in sorted({r["group"] for r in rows}):
            if len({r["group"] for r in rows})<2:
                break
            j=select(records,grid,0,excluded_group=group)
            folds.append({"group":group,"recipe":grid[j]})
            crossfit.extend(r for r in records[j] if r["group"]==group)
        for i,(row,base,external) in enumerate(cached):
            _,instance,field,_=evaluate(grid[winner],base,external,row)
            export_native(stage/"selected"/f"sample-{i:06d}",row,instance,field,grid[winner])
        if ([_identity(m) for m in baseline]!=ids or load_dataset(dataset_path,verify_pixels=False)["fingerprint"]!=dataset["fingerprint"]
                or canonical_sha({"core":code_identity(),"study":file_sha256(Path(__file__)),
                    "router":file_sha256(Path(__file__).resolve().parents[1]/"vision/building_router.py"),
                    "object_risk":file_sha256(Path(__file__).resolve().parents[1]/"vision/building_object_risk.py"),
                    "shape_consensus":file_sha256(Path(__file__).resolve().parents[1]/"vision/building_shape_consensus.py")})!=code):
            raise ValueError("Baseline, code or dataset changed during comparison.")
        # Receipt hashes bind the exact imported model settings/weights and predictions.
        for bundle in bundles:
            name,manifest,_=read_bundle(bundle,dataset)
            if manifest!=upstream[name]:
                raise ValueError("External prediction bundle changed during comparison.")
        plan={"dataset_fingerprint":dataset["fingerprint"],"baseline_models":ids,
              "external_receipts":{n:m["sha256"] for n,m in upstream.items()},"device":device,
              "code_sha256":code,"grid":grid,"candidate":grid[winner],"test_used_for_selection":False}
        plan["sha256"]=canonical_sha(plan)
        report={"selection":plan,"qualification":"validation_only","test_evaluated":False,
                "validation":[{"recipe":r,"aggregate":public_aggregate(v,r),"balanced":balanced_validation_score(v)}
                              for r,v in zip(grid,records)],
                "baseline_records":records[0],"candidate_records":records[winner],"adaptive_router":router,"object_risk_calibration":calibrate(risk_rows),
                "guarded_router":guarded,"structural_object_risk":{
                    "iou50":structural_calibration(structural_rows),
                    "iou75":structural_calibration(structural_rows,"correct75")},
                "crossfit":{"folds":folds,"aggregate":public_aggregate(crossfit,{"kind":"mixed"}) if crossfit else None},
                "note":"INRIA may overlap upstream training. Validation ranking is not independent generalization. Binary vector support is not probability calibration. No automatic promotion or holdout run."}
        for name,obj in (("selection.json",plan),("report.json",report)):
            (stage/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        stage.replace(output)
    print(json.dumps({"candidate":plan["candidate"],"qualification":report["qualification"]},indent=2))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--baseline",nargs=2,required=True)
    p.add_argument("--bundles",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=p.parse_args();run(a.dataset,a.baseline,a.bundles,a.output,a.device)
