"""Verify out-of-fold result counts, aggregate losses and support contracts."""

import math
import numpy as np


def verify(tool, params, context, result, number):
    cap = min(
        125000, context["max_pixels"], context["memory_mb"] * 1024**2 // 512
    )
    n = number("valid_pixels", 12)
    covered = number("covered_pixels", n)
    window = number("window_pixels", covered, cap)
    fraction = number("valid_fraction", 0, 1)
    if (
        any(type(x) is not int for x in (n, covered, window))
        or abs(fraction - n / covered) > 1e-12
    ):
        raise ValueError("Cross-domain support mismatch.")
    digest = result.get("support_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Missing cross-domain support identity.")
    metrics = {
        "valid_pixels": n,
        "covered_pixels": covered,
        "window_pixels": window,
        "valid_fraction": fraction,
        "cell_area_m2": number("cell_area_m2", 1e-12),
    }
    rows = result["fold_results"]
    if [r["fold"] for r in rows] != list(range(params["folds"])):
        raise ValueError("Spatial folds differ from approval.")

    def count(v, lo, hi):
        if type(v) is not int or not lo <= v <= hi:
            raise ValueError("Invalid spatial fold count.")
        return v

    for row in rows:
        test = count(row["test"], 2, n)
        count(row["train"], 3, n - test)
    if sum(r["test"] for r in rows) != n:
        raise ValueError("Spatial folds do not partition validation support.")

    def compare(k, expected, lo=None, hi=None):
        value = number(k, lo, hi)
        if abs(value - expected) > max(1e-10, abs(expected) * 1e-12):
            raise ValueError("Cross-domain arithmetic mismatch: " + k)
        metrics[k] = value

    if tool == "terrain_optical_association":
        for row in rows:
            if any(
                not isinstance(row[k], (int, float))
                or isinstance(row[k], bool)
                or not math.isfinite(row[k])
                or row[k] < 0
                for k in ("sse", "baseline_sse")
            ):
                raise ValueError("Invalid fold losses.")
        sse = sum(r["sse"] for r in rows)
        base = sum(r["baseline_sse"] for r in rows)
        if base <= 0:
            raise ValueError("Undefined baseline skill.")
        corr = number("pearson_r", -1, 1)
        metrics["pearson_r"] = corr
        compare("r_squared", corr * corr, 0, 1)
        compare("cv_rmse", math.sqrt(sse / n), 0)
        compare("baseline_rmse", math.sqrt(base / n), 0)
        compare("cv_skill", 1 - sse / base, None, 1)
    else:
        classes = result["classes"]
        k = len(classes)
        matrix = result["confusion_matrix"]
        if (
            not 2 <= k <= 32
            or len(set(classes)) != k
            or any(type(c) is not int or not 1 <= c <= 65535 for c in classes)
            or len(matrix) != k
            or any(len(row) != k for row in matrix)
        ):
            raise ValueError("Invalid classification classes or matrix.")
        for row in matrix:
            for v in row:
                count(v, 0, n)
        m = np.asarray(matrix)
        correct = sum(count(r["correct"], 0, r["test"]) for r in rows)
        baseline = sum(count(r["baseline_correct"], 0, r["test"]) for r in rows)
        if m.sum() != n or np.trace(m) != correct or np.any(m.sum(axis=1) == 0):
            raise ValueError(
                "Classification matrix disagrees with fold evidence."
            )
        compare("overall_accuracy", correct / n, 0, 1)
        compare("majority_baseline_accuracy", baseline / n, 0, 1)
        compare(
            "macro_recall", float(np.mean(np.diag(m) / m.sum(axis=1))), 0, 1
        )
        from .research_plan import LandcoverArgs

        approved = LandcoverArgs.model_validate(params).model_dump()
        if (
            result.get('classifier') != approved['classifier']
            or result.get('parameters') != approved
            or result.get('independent_geographic_accuracy') is not False
        ):
            raise ValueError(
                'Classifier parameters or qualification differ from approval.'
            )
        matrices = []
        for row in rows:
            sampled = count(row['sampled_train'], 2, row['train'])
            if (
                approved['classifier'] == 'random_forest'
                and sampled > approved['max_training_cells']
            ):
                raise ValueError('Forest sample cap exceeded.')
            part = np.asarray(row['confusion_matrix'])
            if (
                part.shape != (k, k)
                or not np.issubdtype(part.dtype, np.integer)
                or np.any(part < 0)
                or int(part.sum()) != row['test']
                or int(np.trace(part)) != row['correct']
            ):
                raise ValueError(
                    'Fold confusion matrix differs from held-out evidence.'
                )
            matrices.append(part)
        if not np.array_equal(sum(matrices), m):
            raise ValueError('Fold confusion matrices do not aggregate.')
        support = m.sum(axis=1)
        pred = m.sum(axis=0)
        diag = np.diag(m)
        f1 = np.divide(
            2 * diag, support + pred, out=np.zeros(k), where=support + pred > 0
        )
        iou = np.divide(
            diag,
            support + pred - diag,
            out=np.zeros(k),
            where=support + pred - diag > 0,
        )
        compare('macro_f1', float(f1.mean()), 0, 1)
        compare('mean_iou', float(iou.mean()), 0, 1)
        if (
            result.get('class_support') != support.tolist()
            or not np.allclose(result.get('class_recall'), diag / support)
            or not np.allclose(result.get('class_f1'), f1)
        ):
            raise ValueError(
                'Per-class diagnostics differ from reference counts.'
            )
    return metrics
