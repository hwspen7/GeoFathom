"""Create a frozen geographically split dataset from reviewed local chips."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vision.building_global_dataset import SOURCES,ingest
from vision.building_dataset import load_dataset
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("catalog","import","audit"))
    p.add_argument("--source-root",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--dataset",type=Path)
    p.add_argument("--authorized",action="store_true")
    a=p.parse_args()
    if a.action=="catalog":
        print(json.dumps(SOURCES,indent=2));return
    if a.action=="import":
        if not all((a.source_root,a.manifest,a.output)):
            p.error("source-root, manifest and output required")
        path=ingest(a.source_root,a.output,json.loads(a.manifest.read_text(encoding="utf-8")),authorized=a.authorized)
    else:
        path=a.dataset
    ds=load_dataset(path)
    from vision.building_domain_recovery import domain_coverage
    print(json.dumps({"coverage":domain_coverage(ds),"dataset":str(path),"fingerprint":ds["fingerprint"],"counts":ds["counts"],
                      "regions":ds["regions"],"instance_chips":sum("instances" in r["paths"] for r in ds["samples"]),
                      "qualified":False},indent=2))
if __name__=="__main__":
    main()
