"""Nonlinear held-out decisions and class support, independent of fit accuracy."""

import numpy as np
import pytest
from intelligence.research_fusion import classification, splits


def example():
    rng = np.random.default_rng(81)
    x = rng.uniform(-1, 1, (2, 72, 72))
    y = 1 + (x[0] * x[1] > 0).astype(int)
    return x, y, np.ones(y.shape, bool)


def test_nonlinear_forest_beats_linear_centroid_without_training_on_test():
    x, y, valid = example()
    opts = dict(
        block_cells=12,
        folds=3,
        buffer_cells=2,
        max_training_cells=1200,
        trees=48,
        min_leaf=2,
    )
    result = classification(x, y, valid, opts, lambda: None)
    old = classification(
        x,
        y,
        valid,
        {
            k: v
            for k, v in opts.items()
            if k not in ['trees', 'min_leaf', 'max_training_cells']
        }
        | {'classifier': 'nearest_centroid'},
        lambda: None,
    )
    assert (
        result['macro_f1'] > 0.94 and result['macro_f1'] > old['macro_f1'] + 0.2
    )
    assert sum(r['test'] for r in result['fold_results']) == valid.sum()
    assert all(
        r['sampled_train'] <= 1200 < r['train'] for r in result['fold_results']
    )
    assert not result['independent_geographic_accuracy']
    assert result == classification(x, y, valid, opts, lambda: None)
    assert (
        'probability_diagnostics' in result
        and np.asarray(result['confusion_matrix']).sum() == valid.sum()
    )


def test_noninteger_labels_missing_fold_classes_and_cancellation_are_rejected():
    x, y, v = example()
    y = y.astype(float)
    y[0, 0] = 1.5
    with pytest.raises(ValueError, match='integer'):
        classification(x, y, v, {}, lambda: None)
    y[0, 0] = 1
    y[:] = 1
    y[:12, :12] = 2
    with pytest.raises(ValueError, match='Every spatial'):
        classification(x, y, v, {'block_cells': 12}, lambda: None)

    def cancel():
        raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        classification(*example(), {}, cancel)


def test_verified_classification_checks_each_fold_and_reports_macro_metrics():
    from intelligence.research_fusion_verify import verify
    from intelligence.research_plan import LandcoverArgs

    x, y, v = example()
    params = LandcoverArgs(trees=16, max_training_cells=400).model_dump()
    result = classification(x, y, v, params, lambda: None)
    result.update(
        valid_pixels=int(v.sum()),
        covered_pixels=int(v.sum()),
        window_pixels=v.size,
        valid_fraction=1.0,
        cell_area_m2=1.0,
        support_sha256='a' * 64,
    )

    def number(key, lo=None, hi=None):
        value = result[key]
        if lo is not None:
            assert value >= lo
        if hi is not None:
            assert value <= hi
        return value

    metrics = verify(
        'landcover_classification',
        params,
        {'max_pixels': 125000, 'memory_mb': 128},
        result,
        number,
    )
    assert (
        metrics['macro_f1'] == result['macro_f1']
        and metrics['mean_iou'] == result['mean_iou']
    )
    result['fold_results'][0]['confusion_matrix'][0][0] += 1
    with pytest.raises(ValueError, match='Fold confusion'):
        verify(
            'landcover_classification',
            params,
            {'max_pixels': 125000, 'memory_mb': 128},
            result,
            number,
        )
