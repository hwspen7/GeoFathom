"""Qualify every figure against verified real-science campaign publications.

No new scientific values are generated or substituted. Each product must
render from a completed source tool's hash-verified original evidence.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from hashlib import sha256

from intelligence.research_figure_catalog import REGISTRY
from intelligence.research_figure_library import render_supplement
from scripts.research_atlas_export import load_collection
from scripts.atlas_render_runtime import atomic,digest_file
from jobs.reproducibility import canonical_hash


def qualify(campaign,output,max_bytes):
    if output.exists():raise ValueError("Qualification output must be a new directory")
    output.mkdir(parents=True)
    coverage={k:{"kind":k,"tool":tool,"status":"NOT_EXECUTED","attempts":[]}
              for k,(tool,_) in REGISTRY.items()}
    by_tool=defaultdict(list)
    for kind,(tool,_) in REGISTRY.items():by_tool[tool].append(kind)
    archives=sorted(campaign.glob("*/research.zip"))
    if not archives:raise ValueError("No verified geographic campaign collections found")
    archive_errors=[];written=0
    def checkpoint():
        passed=sum(row["status"]=="PASS" for row in coverage.values())
        result={"schema":"geofathom-real-figure-qualification-1","registered":len(coverage),
                "verified":passed,"complete":passed==len(coverage) and not archive_errors,
                "archive_errors":archive_errors,"output_bytes":written,
                "scope":"Every figure independently rendered from verified real scientific results; no independent field accuracy claim.",
                "coverage":list(coverage.values())}
        atomic(output/"coverage.json",json.dumps(result,indent=2,allow_nan=False).encode())
        return result
    for archive in archives:
        try:
            archive_digest=digest_file(archive)
            for label,report,evidence in load_collection(archive):
                for section in report["sections"]:
                    step,tool=section["step"],section["tool"]
                    if section["status"]!="completed":continue
                    verified={"step":step,"tool":tool,"result":evidence[step],"output_sha256":section["output_sha256"]}
                    for kind in by_tool[tool]:
                        row=coverage[kind]
                        if row["status"]=="PASS":continue
                        identity={"source_archive_sha256":archive_digest,"source_run_id":report["run_id"],
                                  "source_step":step,"source_output_sha256":section["output_sha256"],
                                  "source_report_sha256":report["report_sha256"]}
                        try:
                            data,receipt=render_supplement(report,verified,kind,"zip")
                            if receipt["source_output_sha256"]!=section["output_sha256"]:
                                raise ValueError("Rendered source identity changed")
                            if written+len(data)>max_bytes:
                                raise RuntimeError("Figure output byte budget exceeded")
                            name=kind+".zip";atomic(output/name,data);written+=len(data)
                            row.update(status="PASS",archive=name,archive_sha256=sha256(data).hexdigest(),
                                       **identity)
                            row["attempts"].append({**identity,"status":"PASS"})
                        except Exception as error:
                            row["status"]="FAILED_OR_BLOCKED"
                            row["attempts"].append({**identity,"status":"FAILED_OR_BLOCKED","detail":str(error)[:1000]})
                    result=checkpoint()
                    print(tool,":",result["verified"],"/",result["registered"],flush=True)
            if digest_file(archive)!=archive_digest:raise ValueError("Source collection changed during rendering")
        except Exception as error:
            archive_errors.append({"archive":str(archive),"detail":str(error)[:1000]})
            checkpoint()
    result=checkpoint()
    print("REAL FIGURE QUALIFICATION:",result["verified"],"/",result["registered"],
          "PASS" if result["complete"] else "INCOMPLETE",flush=True)
    return 0 if result["complete"] else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-output-gib",type=float,default=8.)
    a=p.parse_args()
    if not .25<=a.max_output_gib<=32:p.error("Output budget must be 0.25 to 32 GiB")
    return qualify(a.campaign,a.output,int(a.max_output_gib*1024**3))


if __name__=="__main__":raise SystemExit(main())
