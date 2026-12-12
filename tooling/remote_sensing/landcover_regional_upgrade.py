"""Frozen offline context-model development and a new untouched regional test.

Previously inspected Kagera/Kyoto/Vienna are development data only. Selection
never sees the new test labels; failures are retained without threshold edits.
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
import hashlib

import httpx
import numpy as np
from rasterio.io import MemoryFile
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from imagery.landcover_context import features
from imagery.fusion_ranges import RangeReader
from tooling.landcover_protocol import validate_partition
from imagery.remote_windowed import digest
from imagery.research_acquisition import _canonical
from tooling.fusion_natural_benchmark import URL, SIZE, ROOT, read_member, obtain

PROTOCOL = dict(
    train=[
        'austin',
        'chicago',
        'tyrolw',
        'dolnoslaskie',
        'christchurch',
        'daressalaam',
    ],
    development=['kagera', 'kyoto', 'vienna'],
    test=['accra', 'buenos_aires', 'rotterdam'],
    tiles_per_test_region=2,
    stride=12,
    seed=20261201,
    maximum_training_samples=150000,
    minimum_macro_f1=0.4,
    minimum_natural_recall=0.4,
    natural_classes=[2, 5, 6, 7],
    candidates=[
        dict(kind='random_forest', trees=128, depth=24, leaf=8),
        dict(kind='extra_trees', trees=160, depth=28, leaf=8),
    ],
    maximum_leaf_nodes=512,
    scales_m=[1.5, 5.0, 15.0],
    selection='Maximum development-region mean macro F1; no test-region choice.',
)


def pin(base, cache, output):
    out = Path(output)
    if out.exists():
        raise ValueError('Protocol cannot be overwritten.')
    base = json.loads(Path(base).read_text())
    members = dict(base['members'])
    regions = dict(base['regions'])
    cache = Path(cache)
    if set(PROTOCOL['test']) & (
        set(PROTOCOL['train']) | set(PROTOCOL['development'])
    ):
        raise ValueError('Geographic test leakage.')
    with (
        httpx.Client(timeout=45, follow_redirects=False) as c,
        RangeReader(
            c,
            URL,
            cache / 'ranges',
            expected_size=SIZE,
            require_etag=False,
            block_bytes=1048576,
            byte_budget=96 * 1024**2,
        ) as r,
        zipfile.ZipFile(r) as z,
    ):
        listing, _ = read_member(z, ROOT + 'val.txt')
        available = listing.decode().splitlines()
        for region in PROTOCOL['test']:
            names = sorted(
                n.strip()
                for n in available
                if n.strip().startswith(region + '_')
            )[:2]
            if len(names) != 2:
                raise ValueError(
                    'Insufficient frozen test membership: ' + region
                )
            regions[region] = {'split': 'val', 'tiles': names}
            for name in names:
                for kind in ['images', 'labels']:
                    key = ROOT + region + '/' + kind + '/' + name
                    data, info = read_member(z, key)
                    sha = hashlib.sha256(data).hexdigest()
                    path = cache / sha
                    if not path.exists():
                        path.write_bytes(data)
                    members[key] = dict(
                        sha256=sha,
                        bytes=len(data),
                        offset=info.header_offset,
                        crc=info.CRC,
                        compressed=info.compress_size,
                    )
        transport = r.receipt()
    result = {
        **base,
        'schema': 'geofathom-context-landcover-protocol-1',
        'protocol': PROTOCOL,
        'regions': regions,
        'members': members,
        'selection': 'Previously evaluated regions are development-only. New test tiles pinned by sorted official split names before predictions.',
        'transport': transport,
    }
    out.write_text(json.dumps(result, indent=2) + '\n')
    return result


def tile(manifest, cache, region, name):
    values = []
    grids = []
    for kind in ['images', 'labels']:
        spec = manifest['members'][ROOT + region + '/' + kind + '/' + name]
        path = Path(cache) / spec['sha256']
        if digest(path) != spec['sha256']:
            raise ValueError('Frozen data changed.')
        with MemoryFile(path.read_bytes()) as memory, memory.open() as ds:
            if (
                not ds.crs
                or not ds.crs.is_projected
                or ds.crs.linear_units not in ('metre', 'meter')
            ):
                raise ValueError(
                    'Context scales require original metric georeferencing.'
                )
            grids.append((str(ds.crs), tuple(ds.transform), ds.shape))
            values.append(ds.read() if kind == 'images' else ds.read(1))
            dx = ds.transform.a
            dy = -ds.transform.e
    if grids[0] != grids[1] or not np.isin(values[1], np.arange(9)).all():
        raise ValueError('Reference geometry or codes conflict.')
    f, names = features(values[0], dx, dy, manifest['protocol']['scales_m'])
    return f, values[1], grids[0], names


def score(model, m, cache, region):
    from imagery.remote_model_validation import scores

    matrix = np.zeros((8, 8), np.int64)
    for name in m['regions'][region]['tiles']:
        f, y, _, _ = tile(m, cache, region, name)
        for row in range(0, y.shape[0], 64):
            truth = y[row : row + 64]
            ok = truth > 0
            prediction = model.predict(f[:, row : row + 64][:, ok].T)
            matrix += np.bincount(
                (truth[ok].astype(int) - 1) * 8 + prediction.astype(int) - 1,
                minlength=64,
            ).reshape(8, 8)
    support = matrix.sum(axis=1)
    recall = np.divide(
        np.diag(matrix), support, out=np.zeros(8), where=support > 0
    )
    a, f, i = scores(matrix)
    natural = [
        k - 1 for k in m['protocol']['natural_classes'] if support[k - 1] > 0
    ]
    return dict(
        region=region,
        overall_accuracy=a,
        macro_f1=f,
        mean_iou=i,
        class_support=support.tolist(),
        recall=recall.tolist(),
        confusion_matrix=matrix.tolist(),
        qualified=f >= m['protocol']['minimum_macro_f1']
        and bool(natural)
        and all(
            recall[k] >= m['protocol']['minimum_natural_recall']
            for k in natural
        ),
    )


def run(manifest, cache, work, evaluate_test=False):
    m = json.loads(Path(manifest).read_text())
    validate_partition(m)
    p = m['protocol']
    work = Path(work)
    work.mkdir(exist_ok=False)
    obtain(m, cache)
    xs = []
    ys = []
    names = None
    for region in p['train']:
        for name in m['regions'][region]['tiles']:
            f, y, _, names = tile(m, cache, region, name)
            rows, cols = np.indices(y.shape)
            ok = (y > 0) & (rows % p['stride'] == 0) & (cols % p['stride'] == 0)
            xs.append(f[:, ok].T)
            ys.append(y[ok])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if len(y) > p['maximum_training_samples'] or not np.array_equal(
        np.unique(y), np.arange(1, 9)
    ):
        raise ValueError('Training support or budget failed.')
    models = []
    evaluations = []
    for spec in p['candidates']:
        cls = (
            RandomForestClassifier
            if spec['kind'] == 'random_forest'
            else ExtraTreesClassifier
        )
        model = cls(
            n_estimators=spec['trees'],
            max_depth=spec['depth'],
            min_samples_leaf=spec['leaf'],
            class_weight='balanced_subsample'
            if spec['kind'] == 'random_forest'
            else 'balanced',
            random_state=p['seed'],
            max_leaf_nodes=p['maximum_leaf_nodes'],
            n_jobs=1,
        ).fit(x, y)
        models.append(model)
        rows = [score(model, m, cache, r) for r in p['development']]
        value = float(np.mean([r['macro_f1'] for r in rows]))
        evaluations.append(dict(spec=spec, macro_f1=value, regions=rows))
        print('DEVELOPMENT', spec, value, flush=True)
    chosen = max(
        range(len(models)), key=lambda i: (evaluations[i]['macro_f1'], -i)
    )
    selection = dict(
        protocol_sha256=_canonical(m),
        candidate=chosen,
        development=evaluations,
        training_samples=len(y),
        feature_names=names,
    )
    (work / 'selection.json').write_text(json.dumps(selection, indent=2))
    frozen = digest(work / 'selection.json')
    # Save numeric tree arrays, never pickle. The model cannot change after
    # the development decision is frozen and before test predictions begin.
    from imagery.remote_model import export_forest

    artifact = dict(
        schema='geofathom-context-forest-1',
        classes=models[chosen].classes_.tolist(),
        trees=export_forest(models[chosen]),
        features=names,
        scales_m=p['scales_m'],
        protocol_sha256=_canonical(m),
        selection_sha256=frozen,
    )
    (work / 'model.json').write_text(
        json.dumps(artifact, separators=(',', ':'), allow_nan=False)
    )
    from imagery.context_forest import compile_model
    from imagery.remote_model import forest_probabilities

    classes, compiled = compile_model(artifact)
    if not np.allclose(
        forest_probabilities(compiled, x[:256]),
        models[chosen].predict_proba(x[:256]),
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError('Portable model differs from the selected estimator.')
    if not evaluate_test:
        result = dict(
            schema='geofathom-context-development-1',
            execution_completed=True,
            development=evaluations,
            selection_sha256=frozen,
            model_sha256=digest(work / 'model.json'),
            test_evaluated=False,
            qualified=False,
            scope='Development only. Untouched test references have not been read for model evaluation.',
        )
        (work / 'report.json').write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        return result
    tests = []
    for region in p['test']:
        row = score(models[chosen], m, cache, region)
        tests.append(row)
        print(
            'UNTOUCHED TEST',
            region,
            row['macro_f1'],
            row['qualified'],
            flush=True,
        )
    if digest(work / 'selection.json') != frozen:
        raise ValueError('Frozen development choice changed.')
    result = dict(
        schema='geofathom-context-regional-evaluation-1',
        execution_completed=True,
        qualified=all(r['qualified'] for r in tests),
        selection_sha256=frozen,
        model_sha256=digest(work / 'model.json'),
        protocol_sha256=_canonical(m),
        test_regions=tests,
        development=evaluations,
        scope='Original georeferenced RGB contextual forest; prior failed holdouts are development-only. New regions test once without tuning. No reflectance/biophysics accuracy claim.',
    )
    (work / 'report.json').write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--base',
        default='tooling/remote_sensing/fusion-natural-manifest-v2.json',
    )
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--pin', action='store_true')
    parser.add_argument('--work')
    parser.add_argument('--evaluate-untouched', action='store_true')
    a = parser.parse_args()
    if a.pin:
        pin(a.base, a.cache, a.manifest)
    else:
        if not a.work:
            parser.error('--work is required')
        r = run(a.manifest, a.cache, a.work, a.evaluate_untouched)
        raise SystemExit(0 if r['qualified'] else 2)
