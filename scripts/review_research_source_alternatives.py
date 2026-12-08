"""Review missing historical-source alternatives without rewriting the original campaign.

The proposal ledger is metadata only. An explicit proposal ID is required
to create a separate revised manifest; the revised study still needs fresh
catalog discovery, source validation, model design and full qualification.
"""
import argparse
import copy
import json
import re
from datetime import date
from pathlib import Path
from jobs.reproducibility import canonical_hash


def proposals(manifest,evidence):
    cases=manifest["cases"];rows=[]
    for index,case in enumerate(cases,1):
        if case.get("family") not in ("urban","lidar"):continue
        path=Path(evidence)/("case-"+str(index).zfill(3))/"source-preview.json"
        if not path.is_file():continue
        doc=json.loads(path.read_text(encoding="utf-8-sig"))
        core={k:v for k,v in doc.items() if k!="preview_sha256"}
        if canonical_hash(core)!=doc.get("preview_sha256"):raise ValueError("Source preview digest mismatch: "+str(path))
        identity=doc["identity"];opts=case["source_options"]
        prefix="aerial" if case["family"]=="urban" else "lidar"
        lo,hi=opts[prefix+"_start"],opts[prefix+"_end"]
        if identity["question"]!=case["question"] or identity.get(prefix+"_start")!=lo or identity.get(prefix+"_end")!=hi:
            raise ValueError("Source evidence does not match original case: "+str(index))
        if not re.fullmatch(r"\d{4}-01-01",lo) or hi!=lo[:4]+"-12-31":continue
        marker="acquired in "+lo[:4]
        if case["question"].count(marker)!=1:continue
        for action in doc["actions"]:
            expected_mode="naip_rgb" if prefix=="aerial" else "native_lidar"
            if action["mode"]!=expected_mode or action.get("status")!="no_verified_candidate":continue
            for alt in action.get("alternative_dates",[]):
                if alt.get("requires_new_date_approval") is not True:continue
                if prefix=="aerial":
                    if alt.get("catalog_covers_aoi") is not True:continue
                    first=alt.get("acquisition_start_day_utc") or alt.get("acquisition_day_utc")
                    last=alt.get("acquisition_day_utc")
                else:
                    first,last=alt.get("start"),alt.get("end")
                    from shapely.geometry import box
                    try:
                        if not box(*alt["bbox"]).covers(box(*doc["bbox"])):continue
                    except (ValueError,KeyError,TypeError):continue
                try:a,b=date.fromisoformat(first),date.fromisoformat(last)
                except (ValueError,TypeError):continue
                if a>b or (b-a).days>366 or (date.fromisoformat(lo)<=a<=b<=date.fromisoformat(hi)):continue
                row={"case_index":index,"place":case["place"],"source_role":prefix,"original_start":lo,"original_end":hi,
                     "proposed_start":str(a),"proposed_end":str(b),"catalog_candidate":alt["id"],
                     "source_preview_sha256":doc["preview_sha256"],"area_sha256":identity["area_sha256"],
                     "original_case_sha256":canonical_hash(case),
                     "qualification":"Catalog alternative only; original mission remains failed; new explicit date approval and physical validation required."}
                rows.append({**row,"proposal_id":canonical_hash(row)})
    return {"schema":"geofathom-date-alternative-review-1","original_manifest_sha256":canonical_hash(manifest),
            "proposals":rows,"execution_authorized":False}


def revised(manifest,ledger,approved):
    if ledger["original_manifest_sha256"]!=canonical_hash(manifest):
        raise ValueError("Original campaign manifest changed.")
    if not approved or len(set(approved))!=len(approved):raise ValueError("Choose explicit distinct proposal IDs.")
    by_id={r["proposal_id"]:r for r in ledger["proposals"]}
    if not set(approved)<=set(by_id):raise ValueError("Unknown or unreviewed proposal ID.")
    result=copy.deepcopy(manifest);changes=[];used=set()
    for pid in approved:
        row=by_id[pid]
        if canonical_hash({k:v for k,v in row.items() if k!="proposal_id"})!=pid:
            raise ValueError("Alternative proposal identity changed.")
        index=row["case_index"];prefix=row["source_role"];case=result["cases"][index-1]
        if index in used or canonical_hash(case)!=row["original_case_sha256"]:
            raise ValueError("Conflicting or changed original case.")
        used.add(index)
        old="acquired in "+row["original_start"][:4]
        start,end=row["proposed_start"],row["proposed_end"]
        new="acquired on "+start if start==end else "acquired between "+start+" and "+end
        if case["question"].count(old)!=1:raise ValueError("Original date wording is ambiguous.")
        case["question"]=case["question"].replace(old,new)
        case["source_options"].update({prefix+"_start":start,prefix+"_end":end})
        case["source_date_revision"]={"proposal_id":pid,"original_case_sha256":row["original_case_sha256"],
              "original_start":row["original_start"],"original_end":row["original_end"],
              "source_preview_sha256":row["source_preview_sha256"],"original_results_unchanged":True}
        changes.append(row)
    result["scope"]="Separate operator-approved date-revised campaign; not a pass of the original campaign."
    result["date_revision"]={"original_manifest_sha256":canonical_hash(manifest),"approved_proposals":changes,
                             "original_results_unchanged":True,"execution_authorized":False}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--approve",action="append",default=[])
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"));ledger=proposals(manifest,args.evidence)
    result=revised(manifest,ledger,args.approve) if args.approve else ledger
    if args.output.resolve()==args.manifest.resolve():raise ValueError("Original manifest must remain unchanged.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print("Approved revised manifest" if args.approve else "Review-only proposals",args.output)
    print("Original campaign unchanged; no execution or scientific success authorized.")


if __name__=="__main__":main()
