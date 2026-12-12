import copy, json
import numpy as np
import pytest, rasterio
from rasterio.transform import from_origin
from sklearn.ensemble import RandomForestClassifier
from imagery.landcover_context import features
from imagery.context_forest import compile_model, predict
from imagery.remote_model import export_forest, forest_probabilities


def test_portable_model_and_halo_prediction_match_whole_native_image(tmp_path):
    rng = np.random.default_rng(7)
    rgb = rng.integers(1, 255, (3, 160, 192), dtype=np.uint8)
    f, names = features(rgb, 2, 3)
    x = f.reshape(len(names), -1).T
    y = 1 + (rgb[0].ravel() > rgb[1].ravel())
    rf = RandomForestClassifier(
        n_estimators=16, max_depth=5, random_state=4
    ).fit(x[::8], y[::8])
    m = dict(
        schema='geofathom-context-forest-1',
        features=names,
        classes=rf.classes_.tolist(),
        trees=export_forest(rf),
        scales_m=[1.5, 5.0, 15.0],
    )
    classes, forest = compile_model(m)
    np.testing.assert_allclose(
        forest_probabilities(forest, x[:256]),
        rf.predict_proba(x[:256]),
        atol=1e-12,
    )
    src = tmp_path / 'rgb.tif'
    model = tmp_path / 'model.json'
    model.write_text(json.dumps(m))
    out = tmp_path / 'prediction.tif'
    with rasterio.open(
        src,
        'w',
        driver='GTiff',
        height=160,
        width=192,
        count=3,
        dtype='uint8',
        crs='EPSG:32617',
        transform=from_origin(500000, 4500000, 2, 3),
    ) as ds:
        ds.write(rgb)
    receipt = predict(src, model, out, tile=32)
    with rasterio.open(out) as ds:
        np.testing.assert_array_equal(
            ds.read(1), rf.predict(x).reshape(160, 192)
        )
        np.testing.assert_allclose(
            ds.read(2),
            rf.predict_proba(x).max(axis=1).reshape(160, 192),
            atol=3e-8,
        )
    assert receipt['accepted_cells'] == 160 * 192
    bad = copy.deepcopy(m)
    bad['trees'][0]['left'][0] = 0
    with pytest.raises(ValueError, match='forward'):
        compile_model(bad)
    predict(src, model, tmp_path / 'abstention.tif', minimum_probability=1)


def test_physical_context_requires_real_metric_spacing():
    with pytest.raises(ValueError):
        features(np.ones((3, 4, 4), np.uint8), 0, 1)
    with pytest.raises(ValueError):
        features(np.ones((4, 4, 4), np.uint8), 1, 1)


def test_metric_normalization_preserves_reference_geometry_and_class_codes():
    from affine import Affine
    from imagery.landcover_metric import normalize, restore

    rgb = np.full((3, 100, 120), 100, np.uint8)
    labels = np.ones((100, 120), np.uint8)
    labels[:, 60:] = 2
    grid = (
        'EPSG:32617',
        tuple(Affine(0.5, 0, 500000, 0, -0.5, 4500000)),
        (100, 120),
    )
    x, y, g = normalize(rgb, labels, grid, 1.0)
    assert x.shape == (3, 50, 60) and set(np.unique(y)) == {1, 2}
    np.testing.assert_array_equal(restore(y, g, grid), labels)
