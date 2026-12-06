"""Execute reviewed real-data protocols across independently scoped geographic sites."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import httpx
from shapely.geometry import shape
from intelligence.research_plan import TOOLS,ResearchContext,research_software
from intelligence.research_real_protocols import PROFILES,catalog,plan_for,positive_metrics
from intelligence.research_collection import verified_collection
from scripts.atlas_render_runtime import atomic,digest_file
from scripts.qualify_real_tool_coverage import audit
from scripts.research_area_publication import Study

ROLES={
    "area":(), "dem":("dem",), "optical":("image",), "optical_pair":("image","after_image"),
    "spectral":("image",), "spectral_pair":("image","after_image"), "terrain_optical":("image","dem"),
    "building":("image",), "building_dem":("image","dem"), "building_reference":("image","reference_layer"),
    "vector":("vector",), "network":("network_layer",), "cloud":("cloud",),
    "cloud_stream":("cloud",), "cloud_ground":("cloud","reference_cloud"), "cloud_pair":("cloud","reference_cloud"),
    "categorical":("image",), "categorical_pair":("image","after_image"), "categorical_reference":("image","after_image"),
    "landcover_training":("image","after_image"), "continuous":("image",), "continuous_pair":("image",),
    "temporal":("image",), "seasonal":("image",), "rainfall_cn":("image",), "sar_complex":("image",),
    "hyperspectral":("image",), "fusion_uncertainty":("image",), "kriging_observations":("image",),
    "spatial_regression":("image",),
}
RASTER={"image","dem","after_image"}
CLOUD={"cloud","reference_cloud"}
VECTOR={"vector","reference_layer","network_layer"}
ROLE_FIELDS={k:k+"_id" for k in RASTER|CLOUD|{"reference_layer","network_layer"}}
ASSET_LIMIT={"raster":64_000_000,"cloud":128*1024**2,"vector":16_000_000}
NAME=re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
HEX=re.compile(r"^[a-f0-9]{64}$")


def save(path,obj):
    atomic(path,json.dumps(obj,indent=2,allow_nan=False).encode())


def load_manifest(path):
    path=Path(path)
    if path.stat().st_size>2_000_000:raise ValueError("Campaign manifest exceeds byte budget")
    doc=json.loads(path.read_bytes())
    if not isinstance(doc,dict) or set(doc)!={"schema","cases"} or doc["schema"]!="geofathom-real-campaign-1":
        raise ValueError("Invalid real campaign schema")
    cases=doc["cases"]
    if not isinstance(cases,list) or not 1<=len(cases)<=128:raise ValueError("Expected 1-128 geographic cases")
    seen=set()
    for case in cases:
        if not isinstance(case,dict) or not {"name","profile","area","sources","context"}<=set(case) or set(case)-{"name","profile","area","sources","context","parameters","tools"}:
            raise ValueError("Invalid campaign case")
        name=case["name"];profile=case["profile"]
        if not isinstance(name,str) or not NAME.fullmatch(name) or name in seen:raise ValueError("Invalid or duplicate case name")
        seen.add(name)
        if profile not in PROFILES:raise ValueError("Unknown real input profile")
        area=case["area"];geom=shape(area)
        if geom.geom_type not in ("Polygon","MultiPolygon") or not geom.is_valid or geom.is_empty:
            raise ValueError("A real polygon AOI is required")
        if set(case["sources"])!=set(ROLES[profile]):raise ValueError("Source roles differ from profile: "+profile)
        for role,source in case["sources"].items():validate_source(role,source)
        context=case["context"]
        if not isinstance(context,dict) or set(context)&({"area","feature_id"}|set(ROLE_FIELDS.values())):
            raise ValueError("Context cannot replace approved AOI or source bindings")
        tools=case.get("tools",list(PROFILES[profile]))
        if not isinstance(tools,list) or not tools or len(tools)!=len(set(tools)) or not set(tools)<=set(PROFILES[profile]):
            raise ValueError("Tool selection differs from reviewed profile")
        params=case.get("parameters",{})
        if not isinstance(params,dict) or not set(params)<=set(tools):raise ValueError("Unexpected scientific parameters")
        # Validate scientific configuration and DAGs before touching any service.
        ctx={**context,"area":area,**{field:("00000000-0000-4000-8000-"+str(i+1).zfill(12))
                     for i,field in enumerate(ROLE_FIELDS.values()) if field[:-3] in case["sources"]}}
        ResearchContext.model_validate(ctx)
        for tool in tools:plan_for(tool,ctx,params.get(tool))
    return cases


def validate_source(role,s):
    kind="raster" if role in RASTER else "cloud" if role in CLOUD else "vector"
    if not isinstance(s,dict) or s.get("kind")!=kind:raise ValueError("Wrong asset kind: "+role)
    allowed={"kind","path","url","sha256","provenance","filename"}
    if kind=="cloud":allowed|={"epsg","vertical_datum"}
    if kind=="raster":allowed|={"asset_id"}
    if set(s)-allowed or sum(k in s for k in ("path","url","asset_id"))!=1:
        raise ValueError("Choose exactly one local file, pinned HTTPS URL or registered raster")
    if not isinstance(s.get("sha256"),str) or not HEX.fullmatch(s["sha256"]):
        raise ValueError("Reviewed SHA-256 is required")
    if not isinstance(s.get("provenance"),str) or not 8<=len(s["provenance"])<=2000:
        raise ValueError("Document real dataset origin and acquisition semantics")
    if "url" in s:
        u=urlsplit(s["url"])
        if u.scheme!="https" or not u.hostname or u.username or u.password or u.fragment:
            raise ValueError("Use an explicit HTTPS data URL")
        if not isinstance(s.get("filename"),str) or Path(s["filename"]).name!=s["filename"]:
            raise ValueError("Supply a safe original data filename")
    if kind=="cloud" and (type(s.get("epsg")) is not int or not 1<=s["epsg"]<=999999 or not s.get("vertical_datum")):
        raise ValueError("Cloud CRS and vertical datum are required")


def capture_source(s,base,work):
    limit=ASSET_LIMIT[s["kind"]]
    if "path" in s:
        path=(base/s["path"]).resolve()
        if not path.is_file() or not 0<path.stat().st_size<=limit:raise ValueError("Local source file missing or oversized")
        name=path.name
        with path.open("rb") as f:
            return copy_stream(iter(lambda:f.read(1024*1024),b""),work/name,s["sha256"],limit)
    name=s["filename"]
    if not name or Path(name).name!=name:raise ValueError("Unsafe data filename")
    # No redirects, implicit credential forwarding or unbounded acquisition.
    with httpx.Client(timeout=httpx.Timeout(120,connect=20),follow_redirects=False) as client:
        with client.stream("GET",s["url"]) as response:
            response.raise_for_status()
            return copy_stream(response.iter_bytes(),work/name,s["sha256"],limit)


def copy_stream(chunks,path,expected,limit):
    h=sha256();n=0
    with path.open("xb") as target:
        for chunk in chunks:
            n+=len(chunk)
            if n>limit:raise ValueError("Real source acquisition exceeds byte budget")
            target.write(chunk);h.update(chunk)
    if not n or h.hexdigest()!=expected:raise ValueError("Real source SHA-256 mismatch")
    return path


def register(study,project,role,source,base,work):
    if "asset_id" in source:
        result=study.call("GET","/imagery/"+source["asset_id"]).json()
        if result.get("sha256")!=source["sha256"]:raise ValueError("Registered raster identity differs")
        return result["id"],source["sha256"]
    path=capture_source(source,base,work)
    kind=source["kind"]
    if kind in ("raster","cloud"):
        with path.open("rb") as f:
            if kind=="raster":
                response=study.call("POST","/imagery/upload",files={"file":(path.name,f,"application/octet-stream")})
            else:
                response=study.call("POST",study.root+"/clouds",params={"epsg":source["epsg"],"vertical_datum":source["vertical_datum"]},
                                    files={"cloud":(path.name,f,"application/octet-stream")})
            value=response.json()
        if value.get("sha256")!=source["sha256"]:raise ValueError("Registered source differs from approved bytes")
        return value["id"],source["sha256"]
    doc=json.loads(path.read_bytes())
    if doc.get("type")!="FeatureCollection" or not isinstance(doc.get("features"),list) or not 1<=len(doc["features"])<=10000:
        raise ValueError("Require nonempty WGS84 GeoJSON FeatureCollection, at most 10000 features")
    rows=[]
    for f in doc["features"]:
        if f.get("type")!="Feature":raise ValueError("Expected GeoJSON feature")
        g=shape(f["geometry"])
        if g.is_empty or not g.is_valid or not (-180<=g.bounds[0]<=g.bounds[2]<=180 and -90<=g.bounds[1]<=g.bounds[3]<=90):
            raise ValueError("Invalid WGS84 source geometry")
        if role=="network_layer" and g.geom_type!="LineString":raise ValueError("Network must contain pre-noded line edges")
        if role=="reference_layer" and g.geom_type not in ("Polygon","MultiPolygon"):raise ValueError("Reference must contain footprints")
        props=f.get("properties") or {}
        if not isinstance(props,dict):raise ValueError("Invalid source properties")
        rows.append({"name":str(props.get("name") or role)[:200],"geometry":f["geometry"],
                     "properties":props,"source":("SHA256:"+source["sha256"])[:200]})
    if not any(shape(r["geometry"]).intersects(shape(study.area)) for r in rows):raise ValueError("No real vector support in AOI")
    layer=study.post("/projects/"+project+"/layers",{"name":role})["id"]
    for i in range(0,len(rows),512):
        result=study.post("/projects/"+project+"/features/batch",{"features":rows[i:i+512],"layer_id":layer})
        if len(result["results"])!=len(rows[i:i+512]):raise ValueError("Incomplete vector asset registration")
    return layer,source["sha256"]


def execute_case(client,case,base,out,identity):
    out.mkdir();tools=case.get("tools",list(PROFILES[case["profile"]]))
    project=client.post("/projects",json={"name":"Real qualification: "+case["name"]})
    project.raise_for_status();project=project.json()["id"]
    ctx={**case["context"],"area":case["area"]}
    ctx.setdefault("memory_mb",256);ctx.setdefault("max_pixels",2_000_000)
    study=Study(client,project,case["area"],out,ctx["memory_mb"],identity)
    bound={};receipt={}
    try:
        actual=study.call("GET",study.root+"/copilot/qualification-identity").json()["software"]
        if actual!=identity:raise ValueError("API and candidate software identities differ")
        for role,source in case["sources"].items():
            with TemporaryDirectory(prefix="real-source-") as folder:
                identifier,digest=register(study,project,role,source,base,Path(folder))
            receipt[role]={"id":identifier,"sha256":digest,"provenance":source["provenance"]}
            save(out/"source-receipts.json",receipt)
            if role in ROLE_FIELDS:ctx[ROLE_FIELDS[role]]=identifier
            if role in RASTER|CLOUD:bound[role]=digest
        study.contexts.append(ctx)
        for tool in tools:
            plan=plan_for(tool,ctx,case.get("parameters",{}).get(tool))
            study.run_plan("protocol-"+tool.replace("_","-"),plan.title,ctx,
                           [s.model_dump(mode="json") for s in plan.steps],
                           expected_sources=bound,positive_metrics=positive_metrics(plan))
    except Exception as e:
        attempted={r["tool"] for r in study.events}
        for tool in tools:
            if tool not in attempted:study.record({"tool":tool,"status":"FAILED_OR_BLOCKED","detail":str(e)})
    # The verified collection is independent for each AOI and project.
    archive=out/"research.zip"
    verified_collection(archive,case["name"],case["area"],study.rows,study.coverage(),identity=identity)
    result=audit(archive)
    save(out/"real-tool-coverage.json",result)
    return result


def aggregate(cases):
    rows=[]
    for tool in sorted(TOOLS):
        attempts=[{"case":name,**next(r for r in report["coverage"] if r["tool"]==tool)}
                  for name,report in cases]
        attempted=[r for r in attempts if r["status"]!="NOT_EXECUTED"]
        passed=[r for r in attempted if r["status"]=="PASS"]
        status="NOT_EXECUTED" if not attempted else "PASS" if len(passed)==len(attempted) else "PARTIAL" if passed else "FAILED_OR_BLOCKED"
        rows.append({"tool":tool,"status":status,"attempts":attempted})
    passed=sum(r["status"]=="PASS" for r in rows)
    return {"schema":"geofathom-real-campaign-result-1","complete":passed==len(TOOLS),
            "registered_tools":len(TOOLS),"verified_tools":passed,
            "status_counts":dict(Counter(r["status"] for r in rows)),
            "coverage":rows,"remaining":[r for r in rows if r["status"]!="PASS"],
            "scope":"Verified current-candidate execution on operator-reviewed real inputs; no independent field accuracy claim."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",action="store_true")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if a.catalog:
        print(json.dumps([{**r,"roles":list(ROLES[r["profile"]])} for r in catalog()],indent=2))
        return 0
    if not a.manifest or not a.output or not a.execute:p.error("Supply --manifest, --output and explicit --execute")
    cases=load_manifest(a.manifest)
    token=os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    if not token:p.error("Missing model administrator token")
    a.output.mkdir(parents=True,exist_ok=False)
    identity=research_software()
    save(a.output/"campaign-manifest.json",{"software":identity,"manifest_sha256":digest_file(a.manifest),"cases":cases})
    done=[]
    with httpx.Client(base_url="http://127.0.0.1:8000",headers={"X-GeoFathom-Admin-Token":token},
                      timeout=httpx.Timeout(1800,connect=30)) as client:
        for case in cases:
            try:result=execute_case(client,case,a.manifest.resolve().parent,a.output/case["name"],identity)
            except Exception as e:
                targets=set(case.get("tools",PROFILES[case["profile"]]))
                result={"coverage":[{"tool":t,"status":"FAILED_OR_BLOCKED" if t in targets else "NOT_EXECUTED",
                                      "detail":str(e) if t in targets else ""} for t in TOOLS]}
            done.append((case["name"],result))
            save(a.output/"coverage.json",aggregate(done))
    report=aggregate(done)
    print("REAL SCIENTIFIC CAMPAIGN:",report["verified_tools"],"/",report["registered_tools"],
          "PASS" if report["complete"] else "INCOMPLETE",flush=True)
    return 0 if report["complete"] else 2


if __name__=="__main__":sys.exit(main())
