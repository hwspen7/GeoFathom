"""Audit existing streaming Precision artifacts without running a model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vision.building_stream_audit import audit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--result",type=Path,required=True)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    report=audit(a.source,a.result)
    data=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.output:
        with a.output.open("x",encoding="utf-8") as stream:
            stream.write(data)
    print(data,end="")
    raise SystemExit(0 if report["passed"] else 1)
