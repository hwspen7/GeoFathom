"""Export supplemental atlas figures from a completed immutable collection.

This does not reapprove, modify or rerun an original scientific study.
Each supplemental plot retains its original source report and output digest.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile
import time

from jobs.reproducibility import canonical_hash
from intelligence.research_collection import safe_member,MAX_COLLECTION_BYTES
from intelligence.research_atlas_catalog import ATLAS,CURATED
from intelligence.research_native_catalog import NATIVE,BY_TOOL
SUPPLEMENTAL={**ATLAS,**NATIVE}
from intelligence.research_figures import render
from intelligence.research_atlas import SpatialSupportError


def load_collection(path):
    with zipfile.ZipFile(path) as z:
        infos=z.infolist();names=[x.filename for x in infos]
        if len(names)!=len(set(names)) or sum(x.file_size for x in infos)>MAX_COLLECTION_BYTES+1_000_000:
            raise ValueError("Invalid or oversized source collection")
        for name in names:safe_member(name)
        manifest=json.loads(z.read("manifest.json"))
        if set(names)!=set(manifest)|{"manifest.json"}:raise ValueError("Collection manifest mismatch")
        for name,digest in manifest.items():
            with z.open(name) as f:
                h=sha256()
                for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
            if h.hexdigest()!=digest:raise ValueError("Collection checksum mismatch: "+name)
        reports=[name for name in names if name.startswith("results/") and name.count("/")==2 and name.endswith("/report.json")]
        for name in sorted(reports):
            prefix=name.rsplit("/",1)[0]+"/"
            report=json.loads(z.read(name))
            if canonical_hash({k:v for k,v in report.items() if k!="report_sha256"})!=report["report_sha256"]:
                raise ValueError("Source report checksum mismatch")
            if not report["complete"] or report["status"]!="completed":raise ValueError("Source run incomplete")
            child=json.loads(z.read(prefix+"manifest.json"))
            expected={n[len(prefix):] for n in names if n.startswith(prefix)}-{"manifest.json"}
            if set(child)!=expected or any(manifest[prefix+n]!=d for n,d in child.items()):
                raise ValueError("Child publication manifest mismatch")
            evidence={}
            for section in report["sections"]:
                if section["status"]!="completed" or section["verification"]!="contract_and_input_identity_checked" or not section.get("evidence",{}).get("execution_receipt"):
                    raise ValueError("Unverified source section")
                step=section["step"];result=json.loads(z.read(prefix+"evidence/"+step+".json"))
                if canonical_hash(result)!=section["output_sha256"]:raise ValueError("Original result evidence hash differs")
                evidence[step]=result
            yield prefix.split("/")[1],report,evidence


def export(source,output,profile="curated",kinds=None,*,composition=True,vertices_wgs84=None,unique_recipes=False,max_output_bytes=MAX_COLLECTION_BYTES):
    if type(max_output_bytes) is not int or not 0<max_output_bytes<=8*MAX_COLLECTION_BYTES:raise ValueError("Invalid atlas output budget")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    rows=[];errors=[];omitted=[];manifest={};seen=set();total=0;attempted=set();source_tools=set()
    completed_kinds=set();budget_exhausted=False;skipped_repeats=0;render_attempts=0;started=time.monotonic()
    selected=set(kinds or ())
    if not selected<=set(SUPPLEMENTAL):raise ValueError("Unknown atlas recipe")
    for label,report,evidence in load_collection(source):
        for section in report["sections"]:
            tool=section["tool"];step=section["step"];source_tools.add(tool)
            choices=[k for k,v in SUPPLEMENTAL.items() if v[0]==tool] if profile=="all" or selected else list(CURATED.get(tool,()))+list(BY_TOOL.get(tool,())[:1])
            if selected:choices=[k for k in choices if k in selected]
            for kind in choices:
                if unique_recipes and kind in completed_kinds:
                    skipped_repeats+=1;continue
                if budget_exhausted:continue
                attempted.add(kind);render_attempts+=1
                view={**report,"plan":{**report["plan"],"figure_policy":"selected","figures":[{"kind":kind,"source_step":step}]}}
                try:
                    files,receipts=render(view,evidence);r=receipts[0]
                    data=r["data"]
                    # Do not collapse distinct methods merely because their
                    # source DEM is the same. Only field-level products with
                    # identical output/grid hashes can be deduplicated.
                    key=None
                    if "derived_digest" in data and "grid" in data:
                        key=canonical_hash({"kind":kind,"grid":data["grid"],"digest":data["derived_digest"],"unit":data.get("unit"),
                                            "panels":data.get("panel_digests")})
                    if key and key in seen:
                        omitted.append({"label":label,"tool":tool,"step":step,"kind":kind,"category":"duplicate_verified_spatial_product","reason":"identical spatial product"});continue
                    blobs={ext:files[r[ext]] for ext in ("png","svg")}
                    required=sum(map(len,blobs.values()))
                    if total+required>max_output_bytes:
                        budget_exhausted=True
                        errors.append({"label":label,"tool":tool,"step":step,"kind":kind,"error":"Atlas output byte budget reached; remaining rendering stopped","required_bytes":required,"remaining_bytes":max_output_bytes-total})
                        print("ATLAS OUTPUT BUDGET REACHED:",total,"/",max_output_bytes,flush=True)
                        continue
                    stem="figures/"+label+"/"+step+"/"+kind
                    for ext,blob in blobs.items():
                        name=stem+"."+ext;safe_member(name)
                        path=output/name;path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_bytes(blob);manifest[name]=sha256(blob).hexdigest()
                    total+=required
                    if key:seen.add(key)
                    completed_kinds.add(kind)
                    rows.append({**r,"png":stem+".png","svg":stem+".svg","source_report_sha256":report["report_sha256"],
                                 "source_plan_sha256":report["plan_sha256"],"source_run_id":report["run_id"],"source_label":label})
                except SpatialSupportError as error:
                    omitted.append({"label":label,"tool":tool,"step":step,"kind":kind,"category":"unsupported_spatial_evidence","reason":str(error)})
                except Exception as error:
                    errors.append({"label":label,"tool":tool,"step":step,"kind":kind,"error":str(error)})
        print(label,"atlas figures:",len(rows),flush=True)
    seen_kinds={r["kind"] for r in rows}
    summary={"profile":profile,"unique_recipes":unique_recipes,"render_attempts":render_attempts,"skipped_repeated_recipes":skipped_repeats,
             "output_byte_budget":max_output_bytes,"figure_output_bytes":total,"budget_exhausted":budget_exhausted,
             "registered_atlas_recipes":len(ATLAS),"registered_native_recipes":len(NATIVE),"rendered":len(rows),
             "unique_rendered":len(seen_kinds),"native_rendered":len(seen_kinds&set(NATIVE)),
             "unique_missing":sorted((selected or set(SUPPLEMENTAL))-seen_kinds),
             "complete_registry_coverage":(selected or set(SUPPLEMENTAL))<=seen_kinds,
             "missing_without_source_tool":[k for k,v in SUPPLEMENTAL.items() if k not in seen_kinds and v[0] not in source_tools and (not selected or k in selected)],
             "missing_with_source_tool":[k for k,v in SUPPLEMENTAL.items() if k not in seen_kinds and v[0] in source_tools and (not selected or k in selected)],
             "unattempted_with_source_tool":[k for k,v in SUPPLEMENTAL.items() if k not in attempted and k not in seen_kinds and v[0] in source_tools and (not selected or k in selected)],
             "omission_counts":{k:sum(r["category"]==k for r in omitted) for k in ("duplicate_verified_spatial_product","unsupported_spatial_evidence")},
             "native_coverage_by_tool":{t:{"rendered":[k for k in ks if k in seen_kinds],"not_rendered":[k for k in ks if k not in seen_kinds]} for t,ks in BY_TOOL.items()},"unsupported_or_duplicate":omitted,"failed":errors,
             "qualification":"Supplemental maps derived from original verified result evidence; no new source acquisition or independent field accuracy."}
    if composition and not selected:
        if budget_exhausted:
            summary["composition"]={"rendered":0,"blocked":True,"reason":"Supplemental output budget exhausted"}
        else:
            from scripts.research_collection_atlas import export as compose
            from tempfile import TemporaryDirectory
            import shutil
            try:
                # Keep composition isolated until the complete package fits.
                with TemporaryDirectory(prefix=".composition-",dir=output) as scratch:
                    temp=Path(scratch)/"products"
                    comp=compose(load_collection(source),temp,vertices_wgs84=vertices_wgs84)
                    paths=[p for p in temp.rglob("*") if p.is_file()]
                    size=sum(p.stat().st_size for p in paths)
                    if total+size>max_output_bytes:raise RuntimeError("Composition exceeds remaining atlas byte budget")
                    digests={"composition/"+p.relative_to(temp).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}
                    shutil.move(str(temp),str(output/"composition"))
                    manifest.update(digests);total+=size
                    summary["composition"]=comp
            except Exception as error:
                summary["composition"]={"rendered":0,"failed":[{"error":str(error)}]}
    summary["output_bytes_before_metadata"]=total
    summary["elapsed_seconds"]=round(time.monotonic()-started,3)
    lines=["# Supplemental scientific atlas","",summary["qualification"],""]
    if (output/"composition"/"report.md").is_file():
        lines.extend(["[Cross-task scientific composition](composition/report.md)",""])
    for r in rows:
        lines.extend(["## "+r["title"],"",r["caption"],"","![]("+r["png"]+")","",
                      "[SVG]("+r["svg"]+")",""])
    for name,data in (("report.md","\n".join(lines).encode()),("receipts.json",json.dumps(rows,indent=2,allow_nan=False).encode()),
                      ("summary.json",json.dumps(summary,indent=2,allow_nan=False).encode())):
        (output/name).write_bytes(data);manifest[name]=sha256(data).hexdigest()
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True),encoding="utf-8")
    print("Atlas figures:",len(rows),"failed:",len(errors),"omitted:",len(omitted),flush=True)
    return 0 if (rows or summary.get("composition",{}).get("rendered")) and not errors and not summary.get("composition",{}).get("failed") else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--profile",choices=("curated","all"),default="curated")
    p.add_argument("--kind",action="append")
    p.add_argument("--no-composition",action="store_true")
    p.add_argument("--unique-recipes",action="store_true",help="Render each recipe once on the first verified supporting run; retry on later runs when unsupported")
    p.add_argument("--max-output-gib",type=float,default=1.,help="Bound supplemental output to 0.25–8 GiB")
    p.add_argument("--transect",type=Path,help="WGS84 GeoJSON LineString, optional")
    a=p.parse_args();vertices=None
    if a.transect:
        if a.transect.stat().st_size>64_000:p.error("Transect file exceeds byte budget")
        geom=json.loads(a.transect.read_text(encoding="utf-8"))
        if geom.get("type")!="LineString":p.error("Transect must be a WGS84 GeoJSON LineString")
        vertices=geom["coordinates"]
    if not .25<=a.max_output_gib<=8:p.error("Atlas output budget must be 0.25–8 GiB")
    return export(a.input,a.output,a.profile,a.kind,composition=not a.no_composition,vertices_wgs84=vertices,
                  unique_recipes=a.unique_recipes,max_output_bytes=int(a.max_output_gib*MAX_COLLECTION_BYTES))

if __name__=="__main__":sys.exit(main())
