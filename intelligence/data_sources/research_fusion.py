"""Cross-domain research and spatially blocked optical classification.

Blocks are determined before fitting; every test cell is predicted using
training cells outside its held-out blocks and the declared exclusion buffer.
These are within-scene assessments, not independent regional accuracy.
"""

import math
import numpy as np
from orchestration.reproducibility import canonical_hash

TOOLS = {"terrain_optical_association", "landcover_classification"}


def splits(valid, block, folds, buffer):
    from scipy.ndimage import binary_dilation

    yy, xx = np.indices(valid.shape)
    # Fixed deterministic spatial partition, independent of target labels.
    group = ((yy // block) + (xx // block)) % folds
    if (
        len(np.unique((yy // block * valid.shape[1] + xx // block)[valid]))
        < folds
    ):
        raise ValueError("Too few occupied blocks for spatial validation.")
    for f in range(folds):
        test = valid & (group == f)
        excluded = group == f
        if buffer:
            excluded = binary_dilation(excluded, iterations=buffer)
        train = valid & ~excluded
        if test.sum() < 2 or train.sum() < 3:
            raise ValueError(
                "Spatial fold has insufficient training or test support."
            )
        yield f, train, test


def regression(x, y, valid, options, check):
    rows = []
    for f, train, test in splits(
        valid, options["block_cells"], options["folds"], options["buffer_cells"]
    ):
        check()
        a = x[train]
        b = y[train]
        xc = a - a.mean()
        den = float(xc @ xc)
        if den <= 0:
            raise ValueError("Spatial fold has a constant terrain predictor.")
        slope = float(xc @ (b - b.mean()) / den)
        prediction = b.mean() + slope * (x[test] - a.mean())
        error = y[test] - prediction
        baseline = y[test] - b.mean()
        rows.append(
            {
                "fold": f,
                "train": int(train.sum()),
                "test": int(test.sum()),
                "sse": float(error @ error),
                "baseline_sse": float(baseline @ baseline),
            }
        )
    n = int(valid.sum())
    sse = sum(r["sse"] for r in rows)
    base = sum(r["baseline_sse"] for r in rows)
    if not base > 0:
        raise ValueError(
            "Spatial validation baseline response has no variation."
        )
    return {
        "fold_results": rows,
        "cv_rmse": math.sqrt(sse / n),
        "baseline_rmse": math.sqrt(base / n),
        "cv_skill": 1 - sse / base,
    }


def classification(stack, labels, valid, options, check):
    from imagery.remote_kernels import classify
    from imagery.remote_confidence import probability_scores
    from sklearn.ensemble import RandomForestClassifier
    from .research_plan import LandcoverArgs

    options = LandcoverArgs.model_validate(options).model_dump()
    labels = np.asarray(labels)
    stack = np.asarray(stack, float)
    valid = np.asarray(valid, bool)
    if (
        stack.ndim != 3
        or stack.shape[1:] != labels.shape
        or valid.shape != labels.shape
        or stack.shape[0] > 16
    ):
        raise ValueError("Use aligned bounded optical features and labels.")
    if (
        not np.isfinite(stack[:, valid]).all()
        or not np.isfinite(labels[valid]).all()
        or np.any(labels[valid] <= 0)
        or np.any(labels[valid] != np.floor(labels[valid]))
    ):
        raise ValueError(
            "Classification requires finite features and positive integer reference codes."
        )
    classes = np.unique(labels[valid]).astype(int)
    if not 2 <= len(classes) <= 32:
        raise ValueError(
            "Land-cover labels require 2–32 positive classes; zero is unlabeled."
        )
    matrix = np.zeros((len(classes), len(classes)), np.int64)
    rows = []
    all_prob = []
    all_truth = []
    stack = np.where(valid[None], stack, np.nan)
    for f, train, test in splits(
        valid, options["block_cells"], options["folds"], options["buffer_cells"]
    ):
        check()
        counts = np.array(
            [np.count_nonzero(train & (labels == c)) for c in classes]
        )
        if np.any(counts < 2):
            raise ValueError(
                "Every spatial training fold needs at least two labeled cells per class."
            )
        training_cells = int(train.sum())
        sampled = training_cells
        if options["classifier"] == "nearest_centroid":
            prediction, *_ = classify(stack, np.where(train, labels, 0.0))
            predicted = prediction[test]
            prob = None
        else:
            # The deterministic stratified cap sees training labels only. The
            # held-out cohort and all valid test cells are always retained.
            rng = np.random.default_rng(options['seed'] + f)
            budget = options['max_training_cells']
            indices = []
            share = budget // len(classes)
            for c in classes:
                candidates = np.flatnonzero(train & (labels == c))
                indices.extend(
                    np.sort(
                        rng.choice(
                            candidates,
                            min(len(candidates), share),
                            replace=False,
                        )
                    ).tolist()
                )
            indices = np.sort(indices)
            sampled = len(indices)
            x = stack.reshape(stack.shape[0], -1).T
            forest = RandomForestClassifier(
                n_estimators=options['trees'],
                max_depth=options['max_depth'],
                min_samples_leaf=options['min_leaf'],
                class_weight='balanced_subsample',
                random_state=options['seed'] + f,
                n_jobs=1,
            )
            forest.fit(x[indices], labels.ravel()[indices].astype(int))
            check()
            prob = forest.predict_proba(x[test.ravel()])
            predicted = forest.classes_[np.argmax(prob, axis=1)]
            if not np.array_equal(forest.classes_, classes):
                raise ValueError('Spatial training lost a declared class.')
            all_prob.append(prob)
            all_truth.append(labels[test].astype(int))
        obs = np.searchsorted(classes, labels[test])
        pred = np.searchsorted(classes, predicted)
        if np.any(pred >= len(classes)) or not np.array_equal(
            classes[pred], predicted
        ):
            raise ValueError("Classifier returned an unknown label.")
        m = np.bincount(
            obs * len(classes) + pred, minlength=len(classes) ** 2
        ).reshape(matrix.shape)
        matrix += m
        rows.append(
            {
                "fold": f,
                "train": training_cells,
                "sampled_train": sampled,
                "test": int(test.sum()),
                "correct": int(np.trace(m)),
                "baseline_correct": int(
                    np.count_nonzero(labels[test] == classes[np.argmax(counts)])
                ),
                "confusion_matrix": m.tolist(),
            }
        )
    n = int(valid.sum())
    support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    diagonal = np.diag(matrix)
    recall = np.divide(
        diagonal, support, out=np.zeros(len(classes)), where=support > 0
    )
    f1 = np.divide(
        2 * diagonal,
        support + predicted_support,
        out=np.zeros(len(classes)),
        where=support + predicted_support > 0,
    )
    iou = np.divide(
        diagonal,
        support + predicted_support - diagonal,
        out=np.zeros(len(classes)),
        where=support + predicted_support - diagonal > 0,
    )
    result = {
        "classes": classes.tolist(),
        "confusion_matrix": matrix.tolist(),
        "fold_results": rows,
        "overall_accuracy": float(np.trace(matrix) / n),
        "majority_baseline_accuracy": sum(r["baseline_correct"] for r in rows)
        / n,
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "mean_iou": float(iou.mean()),
        "class_support": support.tolist(),
        "class_recall": recall.tolist(),
        "class_f1": f1.tolist(),
        "classifier": options['classifier'],
        "parameters": options,
        "sampling": "Deterministic class-stratified training-only cap; every valid out-of-fold test cell retained.",
        "independent_geographic_accuracy": False,
    }
    if all_prob:
        result['probability_diagnostics'] = {
            **probability_scores(
                np.concatenate(all_prob), np.concatenate(all_truth), classes
            ),
            'interpretation': 'Uncalibrated spatial out-of-fold forest votes; not a deployment confidence guarantee.',
        }
    check()
    return result


def execute(path, second, payload, check):
    from .research_optical import _read, reflectance
    from .research_raster import read

    op = payload["operation"]
    opts = payload["options"]
    cfg = payload["optical_config"]
    area = payload["geometry"]
    cap = min(
        125000, payload["max_pixels"], payload["memory_mb"] * 1024**2 // 512
    )
    if op == "terrain_optical_association":
        y, valid, covered, grid, _, cell = _read(
            path, area, opts, cfg, cap, check
        )
        import rasterio
        from terrain.engine import _check_dem
        from terrain.professional import derivatives

        with rasterio.open(second) as src:
            _check_dem(src)
        stack, c2, g2, dx, dy = read(
            second, area, {"mode": "continuous", "bands": [1]}, cap, check
        )
        if grid != g2 or not np.array_equal(covered, c2):
            raise ValueError(
                "Terrain and optical sources require exactly aligned native AOI grids."
            )
        z = stack[0]
        dem_valid = np.isfinite(z)
        slope = derivatives(z, dem_valid, dx, dy)["slope_map"]
        # Explicit common-support comparison excludes edge cells lacking
        # a complete derivative stencil even for elevation and flow.
        if opts.get("common_terrain_support", False):
            valid &= np.isfinite(slope)
        if opts["predictor"] == "elevation":
            x = z
        elif opts["predictor"] == "slope":
            x = slope
        else:
            from .research_nature import _condition, _flow

            working, _ = _condition(z, dem_valid, dx, dy, "fill", check)
            _, acc, _, _ = _flow(working, dem_valid, dx, dy, "d8", 1.1, check)
            x = np.log1p(acc)
        valid &= np.isfinite(x)
        if valid.sum() < 12:
            raise ValueError("Insufficient common terrain and optical support.")
        xx = x[valid] - x[valid].mean()
        yy = y[valid] - y[valid].mean()
        den = float((xx @ xx) * (yy @ yy))
        if not den > 0:
            raise ValueError("Constant cross-domain variable.")
        corr = float(np.clip((xx @ yy) / math.sqrt(den), -1, 1))
        result = {
            "pearson_r": corr,
            "r_squared": corr * corr,
            **regression(x, y, valid, opts, check),
            "warning": "Exact native aligned AOI, spatially buffered within-scene regression of optical index on selected terrain variable. No causal inference, no independent geographic test or physical-process prediction.",
        }
    elif op == "landcover_classification":
        roles = sorted(cfg["bands"])
        bands, valid, covered, grid, _, cell = reflectance(
            path, area, roles, cfg, cap, check
        )
        stack = np.stack([bands[k] for k in roles])
        labels, c2, g2, dx, dy = read(
            second, area, payload["raster_config"], cap, check
        )
        if grid != g2 or not np.array_equal(covered, c2):
            raise ValueError(
                "Optical and label sources require exactly aligned native AOI grids."
            )
        labels = labels[0]
        valid &= np.isfinite(labels) & (labels > 0)
        if valid.sum() < 12:
            raise ValueError(
                "Insufficient labeled, quality-valid optical support."
            )
        result = classification(stack, labels, valid, opts, check)
        result["warning"] = (
            "Spatially buffered out-of-fold classification on operator-provided positive integer class labels; zero is unlabeled. Training-only stratified cap is reported per fold; all held-out cells are scored. No independent geographic accuracy or causal inference."
        )
    else:
        raise ValueError("Unknown cross-domain tool.")
    count = int(valid.sum())
    result.update(
        valid_pixels=count,
        covered_pixels=int(covered.sum()),
        window_pixels=int(covered.size),
        cell_area_m2=cell,
        valid_fraction=count / int(covered.sum()),
        support_sha256=canonical_hash(
            {**grid, "mask": np.packbits(valid).tobytes().hex()}
        ),
    )
    check()
    return result
