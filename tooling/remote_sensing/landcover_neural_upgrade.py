"""CPU-capable land-cover adaptation with development-only checkpoint selection.

ImageNet backbone initialization, training geography, optimizer schedule and
candidate checkpoints are frozen before fitting. Untouched test regions are
not consumed by this training command. No OpenEarthMap-pretrained weights.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, copy, time
from pathlib import Path
import numpy as np
from rasterio.io import MemoryFile
from tooling.landcover_protocol import validate_partition
from imagery.remote_windowed import digest
from imagery.research_acquisition import _canonical
from tooling.fusion_natural_benchmark import ROOT, obtain

PROTOCOL = dict(
    seed=20261201,
    steps=600,
    batch=4,
    crop=256,
    head_lr=0.003,
    backbone_lr=0.0001,
    unfreeze_at=200,
    checkpoints=[300, 600],
    architecture='torchvision.lraspp_mobilenet_v3_large',
    initialization='MobileNet_V3_Large_Weights.IMAGENET1K_V2; no OpenEarthMap segmentation initialization',
    class_weight='Training-only inverse square-root frequencies, mean normalized.',
    training_sampler='Uniform target class, then eligible training tile, then original labeled crop center.',
    test_policy='No new test-region predictions or labels used for selection.',
    threads=2,
)


def original(m, cache, region, name):
    values = []
    grids = []
    for kind in ['images', 'labels']:
        spec = m['members'][ROOT + region + '/' + kind + '/' + name]
        path = Path(cache) / spec['sha256']
        if digest(path) != spec['sha256']:
            raise ValueError('Pinned original bytes changed.')
        with MemoryFile(path.read_bytes()) as memory, memory.open() as ds:
            grids.append((str(ds.crs), tuple(ds.transform), ds.shape))
            values.append(ds.read() if kind == 'images' else ds.read(1))
    if (
        grids[0] != grids[1]
        or values[0].dtype != np.uint8
        or not np.isin(values[1], np.arange(9)).all()
    ):
        raise ValueError('Original RGB/reference contract mismatch.')
    return values[0], values[1], grids[0]


def logits(model, rgb, torch):
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return model((rgb.float() / 255.0 - mean) / std)['out']


def predict(model, rgb, torch):
    model.eval()
    h, w = rgb.shape[1:]
    total = np.zeros((8, h, w), np.float32)
    counts = np.zeros((h, w), np.float32)
    # Core windows receive a 32-pixel native halo; every cell is predicted once.
    with torch.inference_mode():
        for row in range(0, h, 256):
            for col in range(0, w, 256):
                top = max(0, row - 32)
                left = max(0, col - 32)
                bottom = min(h, row + 288)
                right = min(w, col + 288)
                value = logits(
                    model,
                    torch.from_numpy(rgb[:, top:bottom, left:right].copy())[
                        None
                    ],
                    torch,
                )[0].numpy()
                height = min(256, h - row)
                width = min(256, w - col)
                total[:, row : row + height, col : col + width] = value[
                    :,
                    row - top : row - top + height,
                    col - left : col - left + width,
                ]
                counts[row : row + height, col : col + width] += 1
    if not np.all(counts == 1):
        raise ValueError(
            'Neural inference did not cover every native cell exactly once.'
        )
    return total.argmax(axis=0).astype(np.uint8) + 1


def evaluate(model, m, cache, torch, regions, resolution=None):
    from imagery.remote_model_validation import scores

    results = []
    for region in regions:
        matrix = np.zeros((8, 8), np.int64)
        for name in m['regions'][region]['tiles']:
            rgb, y, grid = original(m, cache, region, name)
            if resolution:
                from imagery.landcover_metric import normalize, restore

                image, _, metric_grid = normalize(rgb, None, grid, resolution)
                p = restore(predict(model, image, torch), metric_grid, grid)
            else:
                p = predict(model, rgb, torch)
            ok = y > 0
            matrix += np.bincount(
                (y[ok].astype(int) - 1) * 8 + p[ok].astype(int) - 1,
                minlength=64,
            ).reshape(8, 8)
        a, f, i = scores(matrix)
        support = matrix.sum(axis=1)
        recall = np.divide(
            np.diag(matrix), support, out=np.zeros(8), where=support > 0
        )
        results.append(
            dict(
                region=region,
                macro_f1=f,
                mean_iou=i,
                overall_accuracy=a,
                recall=recall.tolist(),
                class_support=support.tolist(),
                confusion_matrix=matrix.tolist(),
            )
        )
    return results


def train(manifest, cache, work, metric=False):
    import torch, torchvision
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large

    m = json.loads(Path(manifest).read_text())
    p = dict(PROTOCOL)
    if metric:
        p.update(
            steps=1200,
            crop=192,
            checkpoints=[600, 1200],
            metric_resolution_m=1.0,
            unfreeze_all=True,
            backbone_lr=0.00005,
        )
    validate_partition(m)
    work = Path(work)
    work.mkdir(exist_ok=False)
    if set(m['protocol']['train']) & (
        set(m['protocol']['development']) | set(m['protocol']['test'])
    ):
        raise ValueError('Training/development/test region leakage.')
    (work / 'protocol.json').write_text(
        json.dumps(
            dict(
                protocol=p,
                data_protocol_sha256=_canonical(m),
                torch=torch.__version__,
                torchvision=torchvision.__version__,
            ),
            indent=2,
        )
    )
    obtain(m, cache)
    torch.manual_seed(p['seed'])
    torch.set_num_threads(p['threads'])
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(p['seed'])
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
    model = lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=weights, num_classes=8
    )
    from urllib.parse import urlsplit

    pretrained = (
        Path(torch.hub.get_dir())
        / 'checkpoints'
        / Path(urlsplit(weights.url).path).name
    )
    init_hash = digest(pretrained)
    data = []
    padded_tiles = 0
    class_tiles = {c: [] for c in range(1, 9)}
    class_counts = np.zeros(8, np.int64)
    for region in m['protocol']['train']:
        for name in m['regions'][region]['tiles']:
            rgb, y, grid = original(m, cache, region, name)
            if metric:
                from imagery.landcover_metric import normalize

                rgb, y, _ = normalize(rgb, y, grid, p['metric_resolution_m'])
            missing_y = max(0, p['crop'] - y.shape[0])
            missing_x = max(0, p['crop'] - y.shape[1])
            if missing_y or missing_x:
                rgb = np.pad(
                    rgb, ((0, 0), (0, missing_y), (0, missing_x)), mode='edge'
                )
                y = np.pad(
                    y,
                    ((0, missing_y), (0, missing_x)),
                    mode='constant',
                    constant_values=0,
                )
                padded_tiles += 1
            index = len(data)
            data.append((rgb, y))
            class_counts += np.bincount(y.ravel(), minlength=9)[1:]
            for c in range(1, 9):
                rr, cc = np.nonzero(y[::8, ::8] == c)
                if len(rr):
                    class_tiles[c].append((index, rr * 8, cc * 8))
    if any(not v for v in class_tiles.values()):
        raise ValueError('Training population lacks a class.')
    class_weight = 1 / np.sqrt(np.maximum(class_counts, 1))
    class_weight /= class_weight.mean()
    weight = torch.tensor(class_weight, dtype=torch.float32)
    for param in model.backbone.parameters():
        param.requires_grad = False
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(), lr=p['head_lr'], weight_decay=0.0001
    )
    history = []
    candidates = []
    best = -1
    started = time.monotonic()
    for step in range(1, p['steps'] + 1):
        if step == p['unfreeze_at'] + 1:
            for name, block in model.backbone.items():
                if name.isdecimal() and (
                    p.get('unfreeze_all') or int(name) >= 12
                ):
                    for param in block.parameters():
                        param.requires_grad = True
            optimizer = torch.optim.AdamW(
                [
                    dict(
                        params=model.classifier.parameters(),
                        lr=p['head_lr'] / 3,
                    ),
                    dict(
                        params=[
                            v
                            for v in model.backbone.parameters()
                            if v.requires_grad
                        ],
                        lr=p['backbone_lr'],
                    ),
                ],
                weight_decay=0.0001,
            )
        batch = []
        labels = []
        for j in range(p['batch']):
            c = 1 + (step * p['batch'] + j) % 8
            choices = class_tiles[c]
            index, rr, cc = choices[int(rng.integers(len(choices)))]
            position = int(rng.integers(len(rr)))
            rgb, y = data[index]
            h, w = y.shape
            n = p['crop']
            top = int(np.clip(rr[position] - n // 2, 0, h - n))
            left = int(np.clip(cc[position] - n // 2, 0, w - n))
            x = rgb[:, top : top + n, left : left + n].copy()
            target = (
                y[top : top + n, left : left + n].copy().astype(np.int64) - 1
            )
            if rng.random() < 0.5:
                x = x[:, :, ::-1]
                target = target[:, ::-1]
            if rng.random() < 0.5:
                x = x[:, ::-1, :]
                target = target[::-1, :]
            x = np.clip(
                (x.astype(float) / 255.0) ** rng.uniform(0.8, 1.2)
                * rng.uniform(0.9, 1.1)
                * 255,
                0,
                255,
            ).astype(np.uint8)
            target[target < 0] = -100
            batch.append(x.copy())
            labels.append(target.copy())
        model.train()
        model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        output = logits(model, torch.from_numpy(np.stack(batch)), torch)
        loss = torch.nn.functional.cross_entropy(
            output,
            torch.from_numpy(np.stack(labels)),
            weight=weight,
            ignore_index=-100,
        )
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite adaptation loss.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % 25 == 0:
            row = dict(
                step=step,
                loss=float(loss.detach()),
                elapsed_seconds=time.monotonic() - started,
            )
            history.append(row)
            print('TRAIN', row, flush=True)
        if step in p['checkpoints']:
            rows = evaluate(
                model,
                m,
                cache,
                torch,
                m['protocol']['development'],
                p.get('metric_resolution_m'),
            )
            value = float(np.mean([r['macro_f1'] for r in rows]))
            candidates.append(dict(step=step, development=rows, macro_f1=value))
            print('DEVELOPMENT', step, value, flush=True)
            if value > best:
                best = value
                torch.save(model.state_dict(), work / 'selected-weights.pt')
                selected_step = step
    result = dict(
        schema='geofathom-neural-development-1',
        execution_completed=True,
        test_evaluated=False,
        qualified=False,
        pretrained_weights_sha256=init_hash,
        pretrained_url=weights.url,
        upstream_pretraining_scope='ImageNet classification; full upstream image lineage not independently audited.',
        training_class_support=class_counts.tolist(),
        training_padded_tiles=padded_tiles,
        development=candidates,
        selected_step=selected_step,
        weights_sha256=digest(work / 'selected-weights.pt'),
        history=history,
        protocol_sha256=digest(work / 'protocol.json'),
        data_protocol_sha256=_canonical(m),
        scope='Actual supervised CPU adaptation on fixed training regions; development-only selection; untouched test not evaluated.',
    )
    (work / 'report.json').write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--metric', action='store_true')
    a = p.parse_args()
    train(a.manifest, a.cache, a.work, a.metric)
