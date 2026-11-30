"""Validate frozen fusion predictions against three or more independent regions."""
import argparse
import json
from pathlib import Path

from imagery.fusion_validation import assess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=assess(json.loads(a.config.read_text()))
    # Create-only evidence: previous validation reports must be preserved.
    with a.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
