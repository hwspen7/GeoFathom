"""Fresh 48-scene urban development workflow, primary area >=15 m2.

No old urban96 data, tile cache, or predictions are imported. Existing pinned
model weights and legacy unscored train/test splits remain unchanged.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from imagery.store import file_sha256
from scripts.building_urban48_sources import SITES,LARGE_SCENES
from scripts.building_urban20_data import prepare,source_metadata,window_for,nonoverlap
from scripts.building_urban96 import run_large,large_window,workload
from scripts.building_urban20_study import verify_data
from scripts.building_external_study import read_bundle
from scripts.building_multiregion import MODELS
from vision.building_study_cache import read_sealed
from vision.building_urban_metrics import URBAN15_BINS

CORE=15
COUNTS={"residential":5,"dense":5,"commercial":5,"industrial":6,"campus":4,
        "hospital":4,"traditional":4,"transport":4,"sports":4,"shadow":4,"background":3}
TARGETS={15:6000,30:5000,100:2500,500:600,2000:200,10000:40}


def screen(receipts):
    bins={name:sum(r["stats"]["area_bins"][name]["complete"] for r in receipts)
          for name,_,_ in URBAN15_BINS}
    by_region=Counter()
    kinds=Counter()
    for r in receipts:
        by_region[r["window"]["region"]]+=r["stats"]["core_complete"]
        kinds[r["window"]["intended_scene"]]+=1
    cumulative={str(k):sum(bins[name] for name,lo,_ in URBAN15_BINS if lo>=k) for k in TARGETS}
    if cumulative["15"]!=sum(by_region.values()):
        raise ValueError("Core reference counts disagree.")
    holes=sum(r["stats"]["core_complete_courtyard_buildings"] for r in receipts)
    checks={"exact_48_scenes":len(receipts)==48,
            "all_eleven_scene_intentions":dict(kinds)==COUNTS,
            "at_least_8_regions_with_50_core":sum(n>=50 for n in by_region.values())>=8,
            **{f"complete_ge{k}_at_least_{n}":cumulative[str(k)]>=n for k,n in TARGETS.items()},
            "at_least_100_core_courtyards":holes>=100,
            "background_reference_empty":any(r["window"]["intended_scene"]=="background"
                and r["stats"]["reference_ids"]==0
                and r["stats"]["known_pixels"]>=.95*r["window"]["size"]**2 for r in receipts)}
    return {"complete_area_bins":bins,"cumulative_complete_counts":cumulative,
            "cumulative_targets":{str(k):v for k,v in TARGETS.items()},
            "complete_core_by_region":dict(by_region),"intended_scene_counts":dict(kinds),
            "complete_core_courtyard_buildings":holes,"checks":checks,
            "coverage_screen_passed":all(checks.values())}


def plan48():
    m=source_metadata()
    windows=[window_for(s,m) for s in SITES]
    nonoverlap(windows)
    large=[large_window(w,LARGE_SCENES[w["id"]],m) for w in windows if w["id"] in LARGE_SCENES]
    result={"standard":workload(windows),"large":workload(large),"core_area_m2":CORE,
            "regions":dict(Counter(w["region"] for w in windows)),
            "scene_intentions":dict(Counter(w["intended_scene"] for w in windows)),
            "cumulative_targets":{str(k):v for k,v in TARGETS.items()},
            "qualification":"planning_only"}
    print(json.dumps(result,indent=2),flush=True)
    return result


def run(a):
    if a.action=="plan":
        plan48();return
    if not a.authorized:
        raise ValueError("Review imagery, reference and model permissions before --authorized.")
    if a.action in ("prepare","all"):
        a.dataset.parent.mkdir(parents=True,exist_ok=True)
        a.results.parent.mkdir(parents=True,exist_ok=True)
        if not a.dataset.exists() and min(shutil.disk_usage(a.dataset.parent).free,
                shutil.disk_usage(a.results.parent).free)<30*1024**3:
            raise ValueError("Keep at least 30 GiB free for the urban48 workflow.")
        spec={"name":"massgis-urban48-15m2-v1","core_area_m2":CORE,
              "source_code_sha256":file_sha256(ROOT/"scripts/building_urban48_sources.py"),
              "coverage_code_sha256":file_sha256(Path(__file__)),
              "large_scene_sizes":LARGE_SCENES,"targets":{str(k):v for k,v in TARGETS.items()}}
        prepare(SimpleNamespace(development=a.development,output=a.dataset,authorized=True),
                sites_spec=SITES,screen=screen,extra_plan=spec,core_area_m2=CORE)
    if a.action in ("study","large","all"):
        ds,cov=verify_data(SimpleNamespace(dataset=a.dataset/"dataset.json"))
        if ds["definition"]["provenance"]["core_area_m2"]!=CORE or ds["counts"]["validation"]!=48:
            raise ValueError("Require the frozen 48-scene 15m2 dataset.")
        plan=read_sealed(a.dataset/"plan.json")
        if plan.get("extra_plan",{}).get("name")!="massgis-urban48-15m2-v1":
            raise ValueError("Unexpected urban48 source plan.")
    if a.action in ("study","all"):
        report=a.results/"urban15-study"/"report.json"
        if report.exists():
            r=read_sealed(report);p=read_sealed(report.parent/"plan.json")
            if (r["plan_sha256"]!=p["sha256"] or p["dataset_fingerprint"]!=ds["fingerprint"]
                    or r["coverage_sha256"]!=cov["sha256"] or r["core_area_m2"]!=CORE):
                raise ValueError("Completed urban48 study differs.")
            for n in MODELS:
                _,m,reader=read_bundle(a.results/n,ds,lazy=True)
                if p["bundles"][n]!=m["sha256"]:
                    raise ValueError("Completed urban48 prediction bundle differs.")
                reader.verify_all()
            for name,digest in r["sample_receipts"].items():
                if read_sealed(report.parent/"samples"/name)["sha256"]!=digest:
                    raise ValueError("Completed urban48 sample receipt differs.")
        else:
            subprocess.run([sys.executable,str(ROOT/"scripts/building_urban20_study.py"),"all",
                "--dataset",str(a.dataset/"dataset.json"),"--results",str(a.results),
                "--study",str(a.study),"--data",str(a.data),"--authorized"],cwd=ROOT,check=True)
    if a.action in ("large","all"):
        run_large(a,large_scenes=LARGE_SCENES,core_area_m2=CORE)
    if a.action=="all":
        print("URBAN48 WORKFLOW COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","prepare","study","large","all"))
    p.add_argument("--dataset",type=Path,default=ROOT/"data/building-urban48-development")
    p.add_argument("--results",type=Path,default=ROOT/"data/building-urban48-results")
    p.add_argument("--development",type=Path,default=ROOT/"data/building-multiregion-development/dataset.json")
    p.add_argument("--study",type=Path,default=ROOT/"data/building-qualification-20261128-144423")
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--authorized",action="store_true")
    a=p.parse_args()
    for k in ("dataset","results","development","study","data"):
        setattr(a,k,getattr(a,k).resolve())
    # The new workflow must not be pointed at an earlier 96/26-scene run.
    if a.dataset==a.results or a.dataset.is_relative_to(a.results) or a.results.is_relative_to(a.dataset):
        raise ValueError("Dataset and results must be separate.")
    run(a)
