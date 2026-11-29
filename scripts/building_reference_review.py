"""Generate and validate explicit frozen-dataset review records."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vision.building_dataset import load_dataset
from vision.building_reference_review import review_template,verify_review,control_points

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("template","verify","controls"))
    p.add_argument("--dataset",type=Path)
    p.add_argument("--review",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.action=="controls":
        result=control_points(json.loads(a.review.read_text(encoding="utf-8")))
    else:
        ds=load_dataset(a.dataset)
        result=review_template(ds) if a.action=="template" else verify_review(ds,json.loads(a.review.read_text(encoding="utf-8")))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({"output":str(a.output),"action":a.action,"automatic_reference_correction":False},indent=2))
