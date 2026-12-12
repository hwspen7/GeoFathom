"""Reject geographic and byte-level leakage before model training or I/O."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

from tooling.fusion_natural_benchmark import ROOT


def validate_partition(manifest):
    protocol = manifest['protocol']
    seen_regions = set()
    seen_images = {}
    for role in ('train', 'development', 'test'):
        regions = protocol[role]
        if (
            not isinstance(regions, list)
            or not regions
            or any(not isinstance(r, str) or not r for r in regions)
        ):
            raise ValueError('Every partition requires named regions.')
        if len(set(regions)) != len(regions) or seen_regions.intersection(
            regions
        ):
            raise ValueError(
                'Training, development and test regions must be distinct.'
            )
        seen_regions.update(regions)
        for region in regions:
            tiles = manifest['regions'][region]['tiles']
            if not tiles or len(set(tiles)) != len(tiles):
                raise ValueError('Each region requires unique frozen tiles.')
            for name in tiles:
                for kind in ('images', 'labels'):
                    spec = manifest['members'][
                        ROOT + region + '/' + kind + '/' + name
                    ]
                    sha = spec['sha256']
                    if (
                        not isinstance(sha, str)
                        or len(sha) != 64
                        or any(c not in '0123456789abcdef' for c in sha)
                    ):
                        raise ValueError(
                            'Each member requires a frozen SHA-256 identity.'
                        )
                    # Constant label tiles can legitimately have identical bytes;
                    # identical source images must not enter different partitions.
                    if kind == 'images':
                        if sha in seen_images and seen_images[sha] != role:
                            raise ValueError(
                                'Identical image bytes cross model partitions.'
                            )
                        seen_images[sha] = role
    return {
        role: list(protocol[role]) for role in ('train', 'development', 'test')
    }
