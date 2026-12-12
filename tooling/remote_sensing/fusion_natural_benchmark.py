"""Pinned OpenEarthMap regional transfer on independent human land-cover labels.

RGB texture/color features are not surface reflectance or NDVI. Holdout regions
never determine sampling, model parameters or thresholds. This benchmark reports
actual failures rather than promoting a model because an evaluation ran.
"""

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
import zipfile

import httpx
import numpy as np
from rasterio.io import MemoryFile
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier

from imagery.fusion_ranges import RangeReader
from imagery.research_acquisition import _canonical
from imagery.remote_windowed import digest

URL = 'https://zenodo.org/records/7223446/files/OpenEarthMap.zip?download=1'
SIZE = 9099481727
ROOT = 'OpenEarthMap_wo_xBD/'
DEFAULT = (
    Path(__file__).resolve().parents[2]
    / "tooling/remote_sensing/fusion-natural-manifest-v2.json"
)
PROTOCOL = dict(
    training_regions=[
        'austin',
        'chicago',
        'tyrolw',
        'dolnoslaskie',
        'christchurch',
        'daressalaam',
    ],
    holdout_regions=['kagera', 'kyoto', 'vienna'],
    training_tiles_per_region=3,
    holdout_tiles_per_region=2,
    stride=12,
    classes=list(range(1, 9)),
    n_estimators=128,
    max_depth=18,
    min_samples_leaf=3,
    seed=20261130,
    block_pixels=128,
    bootstrap_replicates=300,
    minimum_macro_f1=0.4,
    minimum_natural_class_recall=0.4,
    natural_classes=[2, 5, 6, 7],
    minimum_coverage=0.99,
)


def read_member(z, name):
    info = z.getinfo(name)
    if info.file_size > 8 * 1024**2 or info.compress_size > 8 * 1024**2:
        raise ValueError('Benchmark member exceeds eight MiB.')
    data = z.read(info)
    if len(data) != info.file_size:
        raise ValueError('Incomplete benchmark archive member.')
    return data, info


def pin(cache, output):
    if Path(output).exists():
        raise ValueError(
            'Benchmark protocol and member manifest cannot be overwritten.'
        )
    selected = {}
    members = {}
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with (
        httpx.Client(timeout=45, follow_redirects=False) as c,
        RangeReader(
            c,
            URL,
            cache / 'ranges',
            expected_size=SIZE,
            require_etag=False,
            block_bytes=1048576,
            byte_budget=160 * 1024**2,
        ) as r,
        zipfile.ZipFile(r) as z,
    ):
        for split, regions, count in [
            ('train', PROTOCOL['training_regions'], 3),
            ('val', PROTOCOL['holdout_regions'], 2),
        ]:
            listing, _ = read_member(
                z, ROOT + ('train.txt' if split == 'train' else 'val.txt')
            )
            candidates = listing.decode().splitlines()
            print(split, 'names', candidates[:3], flush=True)
            for region in regions:
                chosen = sorted(
                    n.strip()
                    for n in candidates
                    if n.strip().startswith(region + '_')
                )[:count]
                if len(chosen) != count:
                    raise ValueError(
                        'Insufficient preregistered region support in official split: '
                        + region
                    )
                selected[region] = {'split': split, 'tiles': chosen}
                for tile in chosen:
                    if not tile.endswith('.tif'):
                        tile += '.tif'
                    for kind in ['images', 'labels']:
                        name = ROOT + region + '/' + kind + '/' + tile
                        data, info = read_member(z, name)
                        import hashlib

                        h = hashlib.sha256(data).hexdigest()
                        dest = cache / h
                        if not dest.exists():
                            dest.write_bytes(data)
                        members[name] = dict(
                            sha256=h,
                            bytes=len(data),
                            offset=info.header_offset,
                            crc=info.CRC,
                            compressed=info.compress_size,
                        )
        receipt = r.receipt()
    manifest = dict(
        schema='geofathom-independent-natural-benchmark-1',
        dataset='OpenEarthMap',
        doi='10.5281/zenodo.7223446',
        source=URL,
        archive_bytes=SIZE,
        archive_published_md5='64155d1dc9d3b68536063f79878e1a67',
        protocol=PROTOCOL,
        regions=selected,
        members=members,
        label_semantics={
            '1': 'bareland',
            '2': 'rangeland',
            '3': 'developed',
            '4': 'road',
            '5': 'tree',
            '6': 'water',
            '7': 'agriculture',
            '8': 'building',
        },
        license='Source-specific imagery/label terms; see official attribution. Noncommercial research subset; data are not redistributed.',
        protocol_revision_reason='Added rural training regions after a training-only class-support audit found no agriculture examples; no holdout predictions or metrics were evaluated under revision 1.',
        selection='Sorted first official split members in preregistered disjoint regions; selected without reading image or label values.',
        transport=receipt,
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def obtain(manifest, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, spec in manifest['members'].items():
        path = cache / spec['sha256']
        if path.exists():
            if (
                digest(path) != spec['sha256']
                or path.stat().st_size != spec['bytes']
            ):
                raise ValueError('Pinned independent benchmark cache changed.')
        else:
            missing.append(name)
    if missing:
        with (
            httpx.Client(timeout=45, follow_redirects=False) as c,
            RangeReader(
                c,
                URL,
                cache / 'ranges',
                expected_size=SIZE,
                require_etag=False,
                block_bytes=1048576,
                byte_budget=160 * 1024**2,
            ) as r,
            zipfile.ZipFile(r) as z,
        ):
            import hashlib

            for name in missing:
                data, info = read_member(z, name)
                spec = manifest['members'][name]
                if (
                    len(data) != spec['bytes']
                    or hashlib.sha256(data).hexdigest() != spec['sha256']
                    or info.CRC != spec['crc']
                ):
                    raise ValueError(
                        'Published independent benchmark member changed.'
                    )
                (cache / spec['sha256']).write_bytes(data)


def features(rgb):
    x = np.asarray(rgb, dtype=float) / 255.0
    if (
        x.shape[0] != 3
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
    ):
        raise ValueError('Expected original three-channel uint8 RGB.')
    red, green, blue = x
    lum = x.mean(axis=0)
    means = np.stack([uniform_filter(v, 7, mode='reflect') for v in x])
    spread = np.sqrt(
        np.maximum(
            0,
            uniform_filter(lum * lum, 7, mode='reflect')
            - uniform_filter(lum, 7, mode='reflect') ** 2,
        )
    )
    gy, gx = np.gradient(lum)
    return np.concatenate(
        [
            x,
            (2 * green - red - blue)[None],
            ((green - red) / (green + red + 1e-6))[None],
            lum[None],
            means,
            spread[None],
            np.hypot(gx, gy)[None],
        ]
    )


def tile(manifest, cache, region, name):
    values = []
    grids = []
    for kind in ['images', 'labels']:
        key = ROOT + region + '/' + kind + '/' + name
        with (
            MemoryFile(
                (Path(cache) / manifest['members'][key]['sha256']).read_bytes()
            ) as memory,
            memory.open() as ds,
        ):
            grids.append((str(ds.crs), tuple(ds.transform), ds.shape))
            values.append(ds.read() if kind == 'images' else ds.read(1))
    rgb, labels = values
    if (
        rgb.dtype != np.uint8
        or labels.shape != rgb.shape[1:]
        or not np.isin(labels, np.arange(9)).all()
    ):
        raise ValueError(
            'Original RGB and manual label codes differ from pinned protocol.'
        )
    if grids[0] != grids[1] or grids[0][0] == 'None':
        raise ValueError(
            'Natural benchmark imagery and reference georeferencing disagree.'
        )
    return features(rgb), labels, grids[0]


def evaluate(manifest, cache, output):
    if Path(output).exists():
        raise ValueError('Independent benchmark output cannot be overwritten.')
    if set(manifest['protocol']['training_regions']) & set(
        manifest['protocol']['holdout_regions']
    ):
        raise ValueError('Benchmark geographic training/reference leakage.')
    obtain(manifest, cache)
    p = manifest['protocol']
    xs = []
    ys = []
    training_hashes = set()
    test_hashes = set()
    for region in p['training_regions']:
        for name in manifest['regions'][region]['tiles']:
            f, y, _ = tile(manifest, cache, region, name)
            yy, xx = np.indices(y.shape)
            ok = (y > 0) & (yy % p['stride'] == 0) & (xx % p['stride'] == 0)
            xs.append(f[:, ok].T)
            ys.append(y[ok])
            training_hashes |= {
                manifest['members'][ROOT + region + '/' + kind + '/' + name][
                    'sha256'
                ]
                for kind in ['images', 'labels']
            }
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if len(x) > 150000 or not np.array_equal(np.unique(y), p['classes']):
        raise ValueError(
            'Frozen training sample budget or all-class support failed.'
        )
    model = RandomForestClassifier(
        n_estimators=p['n_estimators'],
        max_depth=p['max_depth'],
        min_samples_leaf=p['min_samples_leaf'],
        class_weight='balanced_subsample',
        random_state=p['seed'],
        n_jobs=1,
    ).fit(x, y)
    baseline = int(np.bincount(y).argmax())
    results = []
    for region in p['holdout_regions']:
        matrix = np.zeros((8, 8), np.int64)
        blocks = []
        cells = 0
        baseline_correct = 0
        geography = []
        for name in manifest['regions'][region]['tiles']:
            f, truth, grid = tile(manifest, cache, region, name)
            h, w = truth.shape
            geography.append(
                {
                    'tile': name,
                    'crs': grid[0],
                    'affine': grid[1],
                    'shape': list(grid[2]),
                }
            )
            test_hashes |= {
                manifest['members'][ROOT + region + '/' + kind + '/' + name][
                    'sha256'
                ]
                for kind in ['images', 'labels']
            }
            for r in range(0, h, p['block_pixels']):
                for c in range(0, w, p['block_pixels']):
                    z = f[:, r : r + 128, c : c + 128]
                    t = truth[r : r + 128, c : c + 128]
                    ok = t > 0
                    if not ok.any():
                        continue
                    pred = model.predict(z[:, ok].T)
                    cm = np.bincount(
                        (t[ok].astype(int) - 1) * 8 + pred.astype(int) - 1,
                        minlength=64,
                    ).reshape(8, 8)
                    matrix += cm
                    blocks.append(cm)
                    cells += int(ok.sum())
                    baseline_correct += int(np.sum(t[ok] == baseline))
        from imagery.remote_model_validation import scores, block_intervals

        diagonal = np.diag(matrix)
        support = matrix.sum(axis=1)
        den = support + matrix.sum(axis=0)
        recalls = np.divide(
            diagonal, support, out=np.zeros(8), where=support > 0
        )
        f1 = np.divide(2 * diagonal, den, out=np.zeros(8), where=den > 0)
        metrics = dict(
            zip(['overall_accuracy', 'macro_f1', 'mean_iou'], scores(matrix))
        )
        natural = [k - 1 for k in p['natural_classes'] if support[k - 1] > 0]
        qualified = (
            metrics['macro_f1'] >= p['minimum_macro_f1']
            and bool(natural)
            and all(
                recalls[k] >= p['minimum_natural_class_recall'] for k in natural
            )
        )
        results.append(
            dict(
                region=region,
                cells=cells,
                confusion_matrix_reference_rows=matrix.tolist(),
                class_support=support.tolist(),
                recall=recalls.tolist(),
                f1=f1.tolist(),
                **metrics,
                interval95=block_intervals(
                    blocks, p['bootstrap_replicates'], p['seed']
                ),
                baseline_accuracy=baseline_correct / cells,
                qualified=qualified,
                geography=geography,
            )
        )
        print(region, metrics, 'qualified', qualified, flush=True)
    if training_hashes & test_hashes:
        raise ValueError('Independent reference bytes overlap training inputs.')
    result = dict(
        schema='geofathom-natural-regional-acceptance-1',
        execution_completed=True,
        qualified=all(r['qualified'] for r in results),
        regions=results,
        training_samples=len(y),
        training_class_support=np.bincount(y, minlength=9)[1:].tolist(),
        manifest_sha256=_canonical(manifest),
        protocol=p,
        scope='Real independently annotated land-cover transfer across three unseen regions; RGB/color-texture random forest. Does not validate NDVI, radar, hydrology or height accuracy. No test-region tuning.',
        reference_kind='independent_human_annotation',
        training_member_sha256=sorted(training_hashes),
        holdout_member_sha256=sorted(test_hashes),
    )
    Path(output).write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n'
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pin', action='store_true')
    p.add_argument('--manifest', type=Path, default=DEFAULT)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.pin:
        pin(a.cache, a.manifest)
        return 0
    if a.output is None:
        p.error('--output is required for evaluation')
    result = evaluate(json.loads(a.manifest.read_text()), a.cache, a.output)
    print(
        json.dumps(
            {'execution_completed': True, 'qualified': result['qualified']},
            indent=2,
        )
    )
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
