"""Add diverse training geography without reading untouched test predictions."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, hashlib, zipfile
from pathlib import Path
import httpx
from imagery.fusion_ranges import RangeReader
from tooling.fusion_natural_benchmark import URL, SIZE, ROOT, read_member

TRAIN = [
    'austin',
    'chicago',
    'tyrolw',
    'dolnoslaskie',
    'christchurch',
    'daressalaam',
    'kagera',
    'kyoto',
    'vienna',
    'baybay',
    'chiangmai',
    'shanghai',
    'soriano',
    'aachen',
    'paris',
    'santiago',
    'tokyo',
]
DEV = ['dhaka', 'kitsap', 'dortmund']


def pin(base, cache, output):
    out = Path(output)
    if out.exists():
        raise ValueError('Expanded protocol cannot overwrite prior evidence.')
    m = json.loads(Path(base).read_text())
    p = m['protocol']
    test = set(p['test'])
    if test & (set(TRAIN) | set(DEV)) or set(TRAIN) & set(DEV):
        raise ValueError('Expanded geographic cohorts overlap.')
    cache = Path(cache)
    members = dict(m['members'])
    regions = dict(m['regions'])
    with (
        httpx.Client(timeout=45, follow_redirects=False) as c,
        RangeReader(
            c,
            URL,
            cache / 'expanded-ranges',
            expected_size=SIZE,
            require_etag=False,
            block_bytes=1048576,
            byte_budget=192 * 1024**2,
        ) as r,
        zipfile.ZipFile(r) as z,
    ):
        for split, population, count in [('train', TRAIN, 3), ('val', DEV, 2)]:
            data, _ = read_member(z, ROOT + split + '.txt')
            available = data.decode().splitlines()
            for region in population:
                names = sorted(
                    n.strip()
                    for n in available
                    if n.strip().startswith(region + '_')
                    and all(
                        ROOT + region + '/' + kind + '/' + n.strip()
                        in z.NameToInfo
                        for kind in ['images', 'labels']
                    )
                )[:count]
                if len(names) != count:
                    raise ValueError('Insufficient original split: ' + region)
                regions[region] = dict(split=split, tiles=names)
                for name in names:
                    for kind in ['images', 'labels']:
                        key = ROOT + region + '/' + kind + '/' + name
                        if key in members:
                            continue
                        data, info = read_member(z, key)
                        sha = hashlib.sha256(data).hexdigest()
                        dest = cache / sha
                        if not dest.exists():
                            dest.write_bytes(data)
                        members[key] = dict(
                            sha256=sha,
                            bytes=len(data),
                            offset=info.header_offset,
                            crc=info.CRC,
                            compressed=info.compress_size,
                        )
        receipt = r.receipt()
    p = {**p, 'train': TRAIN, 'development': DEV}
    m.update(
        protocol=p,
        regions=regions,
        members=members,
        transport=receipt,
        protocol_revision='Earlier failed/evaluated regions are explicitly development/training only. Expanded training diversity and new development regions selected before further fitting. The original untouched test regions and thresholds remain unchanged.',
    )
    out.write_text(json.dumps(m, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    pin(a.base, a.cache, a.output)
