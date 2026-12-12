"""Validated numeric-only contextual forests and halo-complete disk inference."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json, os
import numpy as np
import rasterio
from rasterio.windows import Window
from .landcover_context import features
from .remote_windowed import digest, windows
from .remote_model import forest_probabilities


def compile_model(model):
    if model.get('schema') != 'geofathom-context-forest-1':
        raise ValueError('Unsupported contextual model.')
    classes = np.asarray(model.get('classes'), float)
    names = model.get('features', [])
    trees = model.get('trees', [])
    if (
        classes.ndim != 1
        or not 2 <= len(classes) <= 32
        or not np.isfinite(classes).all()
        or np.any(classes <= 0)
        or np.any(classes != np.floor(classes))
        or len(set(classes)) != len(classes)
    ):
        raise ValueError('Invalid model class identities.')
    if (
        not 1 <= len(names) <= 64
        or len(set(names)) != len(names)
        or not 1 <= len(trees) <= 192
    ):
        raise ValueError('Contextual forest exceeds bounded work budget.')
    compiled = []
    total = 0
    for tree in trees:
        left = np.asarray(tree['left'], np.int64)
        right = np.asarray(tree['right'], np.int64)
        feature = np.asarray(tree['feature'], np.int64)
        threshold = np.asarray(tree['threshold'], float)
        probability = np.asarray(tree['probability'], float)
        n = len(left)
        total += n
        leaf = left == -1
        ids = np.arange(n)
        if (
            not n
            or total > 300000
            or right.shape != left.shape
            or feature.shape != left.shape
            or threshold.shape != left.shape
            or probability.shape != (n, len(classes))
        ):
            raise ValueError('Invalid bounded forest arrays.')
        if (
            np.any(right[leaf] != -1)
            or np.any(left[~leaf] <= ids[~leaf])
            or np.any(left[~leaf] >= n)
            or np.any(right[~leaf] <= ids[~leaf])
            or np.any(right[~leaf] >= n)
        ):
            raise ValueError('Forest children must be forward nodes.')
        if (
            not np.isfinite(threshold).all()
            or not np.isfinite(probability).all()
            or np.any(probability < 0)
            or not np.allclose(probability.sum(axis=1), 1)
            or np.any(feature[~leaf] < 0)
            or np.any(feature[~leaf] >= len(names))
        ):
            raise ValueError('Invalid forest features or probabilities.')
        compiled.append((left, right, feature, threshold, probability))
    return classes.astype(int), compiled


def predict(
    source,
    model_path,
    output,
    *,
    minimum_probability=0.0,
    tile=128,
    check=lambda: None,
):
    source = Path(source)
    model_path = Path(model_path)
    output = Path(output)
    if (
        output.exists()
        or model_path.stat().st_size > 64 * 1024**2
        or type(tile) is not int
        or not 32 <= tile <= 256
        or not 0 <= minimum_probability <= 1
    ):
        raise ValueError(
            'Choose new bounded inference output and confidence threshold.'
        )
    identities = {
        str(source.resolve()): digest(source),
        str(model_path.resolve()): digest(model_path),
    }
    if str(output.resolve()) in identities:
        raise ValueError('Inference output cannot alias inputs.')
    model = json.loads(model_path.read_text())
    classes, compiled = compile_model(model)
    with rasterio.Env(GDAL_CACHEMAX=16 * 1024**2), rasterio.open(source) as src:
        if (
            src.driver != 'GTiff'
            or src.count != 3
            or any(t != 'uint8' for t in src.dtypes)
            or not src.crs
            or not src.crs.is_projected
            or src.crs.linear_units not in ('metre', 'meter')
            or src.transform.b
            or src.transform.d
            or src.width * src.height > 150000000
        ):
            raise ValueError('Use bounded original metric RGB GeoTIFF.')
        scales = model['scales_m']
        dx = src.transform.a
        dy = -src.transform.e
        halo_x = min(64, max(1, int(round(max(scales) / dx))))
        halo_y = min(64, max(1, int(round(max(scales) / dy))))
        # Gradients need one neighboring sample even if the context is tiny.
        halo_x = max(halo_x, 1)
        halo_y = max(halo_y, 1)
        accepted = valid_cells = 0
        with TemporaryDirectory(
            prefix='.context-' + output.stem + '-', dir=output.parent
        ) as folder:
            staged = Path(folder) / 'prediction.tif'
            profile = src.profile.copy()
            profile.update(
                count=3,
                dtype='float32',
                nodata=np.nan,
                compress='deflate',
                tiled=True,
                blockxsize=128,
                blockysize=128,
            )
            with rasterio.open(staged, 'w', **profile) as dst:
                for b, n in enumerate(
                    ['class', 'maximum_vote_probability', 'accepted_support'], 1
                ):
                    dst.set_band_description(b, n)
                for win in windows(src.width, src.height, tile):
                    check()
                    left = max(0, int(win.col_off) - halo_x)
                    top = max(0, int(win.row_off) - halo_y)
                    right = min(
                        src.width, int(win.col_off + win.width) + halo_x
                    )
                    bottom = min(
                        src.height, int(win.row_off + win.height) + halo_y
                    )
                    expanded = Window(left, top, right - left, bottom - top)
                    raw = src.read(window=expanded)
                    mask = src.dataset_mask(window=expanded) > 0
                    values, names = features(raw, dx, dy, scales)
                    if names != model['features']:
                        raise ValueError(
                            'Model contextual feature contract differs.'
                        )
                    # Unsupported pixels cannot contaminate a contextual mean.
                    from scipy.ndimage import minimum_filter

                    support = (
                        minimum_filter(
                            mask.astype(np.uint8),
                            size=(2 * halo_y + 1, 2 * halo_x + 1),
                            mode='reflect',
                        )
                        > 0
                    )
                    sl = np.s_[
                        int(win.row_off)
                        - top : int(win.row_off + win.height)
                        - top,
                        int(win.col_off)
                        - left : int(win.col_off + win.width)
                        - left,
                    ]
                    values = values[:, sl[0], sl[1]]
                    support = support[sl]
                    shape = support.shape
                    out = np.full((3, *shape), np.nan, np.float32)
                    out[2] = 0
                    if support.any():
                        prob = forest_probabilities(
                            compiled, values[:, support].T
                        )
                        best = prob.max(axis=1)
                        keep = best >= minimum_probability
                        labels = classes[prob.argmax(axis=1)].astype(float)
                        labels[~keep] = np.nan
                        out[0, support] = labels
                        out[1, support] = best
                        out[2, support] = keep.astype(float)
                        valid_cells += int(support.sum())
                        accepted += int(keep.sum())
                    dst.write(out, window=win)
                dst.update_tags(
                    MODEL_SHA256=identities[str(model_path.resolve())],
                    CLASSIFICATION_SCOPE='RGB contextual forest; vote probability is not a certified accuracy.',
                    SPECTRAL_UNIT='RGB color, not reflectance',
                )
            if any(digest(p) != sha for p, sha in identities.items()):
                raise ValueError('Inference inputs changed.')
            check()
            result = dict(
                schema='geofathom-context-prediction-1',
                sha256=digest(staged),
                source_sha256=identities,
                valid_context_cells=valid_cells,
                accepted_cells=accepted,
                abstained_cells=valid_cells - accepted,
                minimum_probability=minimum_probability,
                halo=[halo_y, halo_x],
                qualification='Complete native contextual halos and NoData exclusion; vote-based abstention is not independent accuracy qualification.',
            )
            os.link(staged, output)
            return result
