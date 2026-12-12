"""Validate frozen fusion predictions against three or more independent regions."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
from pathlib import Path

from imagery.fusion_validation import assess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = assess(json.loads(a.config.read_text()))
    # Create-only evidence: previous validation reports must be preserved.
    with a.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
