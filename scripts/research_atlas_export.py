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


def export(source,output,profile="curated",kinds=None,*,composition=True,vertices_wgs84=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    rows=[];errors=[];omitted=[];manifest={};seen=set();total=0;attempted=set();source_tools=set()
    selected=set(kinds or ())
    if not selected<=set(SUPPLEMENTAL):raise ValueError("Unknown atlas recipe")
    for label,report,evidence in load_collection(source):
        for section in report["sections"]:
            tool=section["tool"];step=section["step"];source_tools.add(tool)
            choices=[k for k,v in SUPPLEMENTAL.items() if v[0]==tool] if profile=="all" or selected else list(CURATED.get(tool,()))+list(BY_TOOL.get(tool,())[:1])
            if selected:choices=[k for k in choices if k in selected]
            for kind in choices:
                attempted.add(kind)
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
                    if key:seen.add(key)
                    stem="figures/"+label+"/"+step+"/"+kind
                    for ext in ("png","svg"):
                        name=stem+"."+ext;safe_member(name);blob=files[r[ext]]
                        total+=len(blob)
                        if total>MAX_COLLECTION_BYTES:raise RuntimeError("Supplemental atlas exceeds 1 GiB budget")
                        path=output/name;path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_bytes(blob);manifest[name]=sha256(blob).hexdigest()
                    rows.append({**r,"png":stem+".png","svg":stem+".svg","source_report_sha256":report["report_sha256"],
                                 "source_plan_sha256":report["plan_sha256"],"source_run_id":report["run_id"],"source_label":label})
                except SpatialSupportError as error:
                    omitted.append({"label":label,"tool":tool,"step":step,"kind":kind,"category":"unsupported_spatial_evidence","reason":str(error)})
                except Exception as error:
                    errors.append({"label":label,"tool":tool,"step":step,"kind":kind,"error":str(error)})
        print(label,"atlas figures:",len(rows),flush=True)
    seen_kinds={r["kind"] for r in rows}
    summary={"profile":profile,"registered_atlas_recipes":len(ATLAS),"registered_native_recipes":len(NATIVE),"rendered":len(rows),
             "unique_rendered":len(seen_kinds),"native_rendered":len(seen_kinds&set(NATIVE)),
             "unique_missing":sorted((selected or set(SUPPLEMENTAL))-seen_kinds),
             "complete_registry_coverage":(selected or set(SUPPLEMENTAL))<=seen_kinds,
             "missing_without_source_tool":[k for k,v in SUPPLEMENTAL.items() if k not in seen_kinds and v[0] not in source_tools and (not selected or k in selected)],
             "missing_with_source_tool":[k for k in sorted(attempted-seen_kinds)],
             "omission_counts":{k:sum(r["category"]==k for r in omitted) for k in ("duplicate_verified_spatial_product","unsupported_spatial_evidence")},
             "native_coverage_by_tool":{t:{"rendered":[k for k in ks if k in seen_kinds],"not_rendered":[k for k in ks if k not in seen_kinds]} for t,ks in BY_TOOL.items()},"unsupported_or_duplicate":omitted,"failed":errors,
             "qualification":"Supplemental maps derived from original verified result evidence; no new source acquisition or independent field accuracy."}
    if composition and not selected:
        from scripts.research_collection_atlas import export as compose
        summary["composition"]=compose(load_collection(source),output/"composition",vertices_wgs84=vertices_wgs84)
        for path in (output/"composition").rglob("*"):
            if path.is_file():
                blob=path.read_bytes();total+=len(blob)
                if total>MAX_COLLECTION_BYTES:raise RuntimeError("Supplemental atlas exceeds 1 GiB budget")
                manifest[path.relative_to(output).as_posix()]=sha256(blob).hexdigest()
    lines=["# Supplemental scientific atlas","",summary["qualification"],""]
    if "composition" in summary:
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
    p.add_argument("--transect",type=Path,help="WGS84 GeoJSON LineString, optional")
    a=p.parse_args();vertices=None
    if a.transect:
        if a.transect.stat().st_size>64_000:p.error("Transect file exceeds byte budget")
        geom=json.loads(a.transect.read_text(encoding="utf-8"))
        if geom.get("type")!="LineString":p.error("Transect must be a WGS84 GeoJSON LineString")
        vertices=geom["coordinates"]
    return export(a.input,a.output,a.profile,a.kind,composition=not a.no_composition,vertices_wgs84=vertices)

if __name__=="__main__":sys.exit(main())
