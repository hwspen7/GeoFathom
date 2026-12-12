"""Acquire and decode an actual registered source, preserving its byte receipt."""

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
from imagery.research_acquisition import client
from imagery.trusted_sources import SOURCES, resolve, download


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection', choices=list(SOURCES), required=True)
    p.add_argument('--item', required=True)
    p.add_argument('--role', choices=['data', 'vv', 'vh'], required=True)
    p.add_argument('--byte-budget-mb', type=int, default=128)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    receipt_path = a.output.with_suffix(a.output.suffix + '.receipt.json')
    if a.output.exists() or receipt_path.exists():
        p.error('Choose a new data output and receipt path.')
    with client() as session:
        approved = resolve(session, a.collection, a.item, a.role)
        receipt = download(session, approved, a.output, a.byte_budget_mb)
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    print(
        json.dumps(
            {
                'bytes': receipt['bytes'],
                'source_sha256': receipt['source_sha256'],
                'receipt': str(receipt_path),
                'independent_accuracy_verified': False,
            }
        )
    )


if __name__ == '__main__':
    main()
