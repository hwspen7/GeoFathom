"""Offline evaluation and cross-region expert calibration.

Reference labels are permitted only in diagnostic/fit functions, never in
candidate generation, routing or prediction. Calibration is rejected on
unseen expert identities or regions used to fit it.
"""

from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi
from .building_candidate_pool import mask, window, validate_pool, pair_iou, optimize_conflicts
from .building_study_cache import sealed
from .building_urban_metrics import area_bins


def union_mask(pool, shape):
    validate_pool(pool, shape)
    out = np.zeros(shape, bool)
    for c in pool:
        out[window(c)] |= mask(c)
    return out


def scene_features(rgb, valid, gsd):
    if rgb.shape != (*valid.shape, 3) or not valid.any() or min(gsd) <= 0:
        raise ValueError("Invalid expert scene")
    gray = rgb.astype(np.float32).mean(2) / 255.0
    dy, dx = np.gradient(gray)
    return [
        float(np.log(np.sqrt(gsd[0] * gsd[1]))),
        float(gray[valid].mean()),
        float(gray[valid].std()),
        float(np.hypot(dx, dy)[valid].mean()),
        float(np.abs(dx[valid]).mean()),
        float(np.abs(dy[valid]).mean()),
    ]


def diagnostic(pool, truth, valid, gsd, oracle_report):
    """Quantify failure modes, translation sensitivity and reference censoring.

    Translation search is LABEL-DEPENDENT and never used to generate masks.
    A shift improving overlap does not prove roof/ground displacement.
    """
    pred = union_mask(pool, truth.shape) & valid
    ref = (truth > 0) & valid

    def iou(a, b, v):
        u = ((a | b) & v).sum()
        return float((a & b & v).sum() / u) if u else None

    # Equal comparison support for every tested shift.
    common = ndi.binary_erosion(valid, iterations=8, border_value=0)
    orig = iou(pred, ref, common)
    best = (orig, 0, 0)
    if orig is not None:
        for y in range(-8, 9, 2):
            for x in range(-8, 9, 2):
                moved = (
                    ndi.shift(
                        pred.astype(np.uint8),
                        (y, x),
                        order=0,
                        mode="constant",
                        cval=0,
                        prefilter=False,
                    )
                    > 0
                )
                value = iou(moved, ref, common)
                if value is not None and value > best[0] + 1e-12:
                    best = (value, y, x)
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    ids = set(np.unique(truth[valid])) - {0}
    clipped = set(np.unique(truth[edge])) - {0}
    bests = [r["best_iou"] for r in oracle_report["references"]]
    sizes = {}
    for label, lo, hi in area_bins(oracle_report.get("core_area_m2", 15)):
        members = [
            r for r in oracle_report["references"] if lo <= r["area_m2"] < hi
        ]
        sizes[label] = {
            "reference": len(members),
            "matched75": sum(r["best_iou"] >= 0.75 for r in members),
        }
    return {
        "all_reference_ids": len(ids),
        "boundary_cut_reference_ids": len(clipped),
        "eligible_reference_ids": len(bests),
        "candidate_count": len(pool),
        "pixel_union_iou": iou(pred, ref, valid),
        "no_overlap": sum(v == 0 for v in bests),
        "low_overlap": sum(0 < v < 0.25 for v in bests),
        "rough_localization": sum(0.25 <= v < 0.5 for v in bests),
        "geometry_error": sum(0.5 <= v < 0.75 for v in bests),
        "high_quality_available": sum(v >= 0.75 for v in bests),
        "size_diagnostics": sizes,
        "translation": {
            "unshifted_iou": orig,
            "best_iou": best[0],
            "dy": best[1],
            "dx": best[2],
            "support_pixels": int(common.sum()),
            "label_dependent_diagnostic_only": True,
        },
    }


def calibration_rows(
    pool, truth, valid, gsd, best_ious, region, group, sample, scene
):
    """Produce per-candidate fit rows with an explicit source-family identity."""
    if len(pool) != len(best_ious):
        raise ValueError("Calibration target length differs")
    rows = []
    edge = valid & ~ndi.binary_erosion(valid, border_value=0)
    clipped_ids = set(np.unique(truth[edge])) - {0}
    for c, q in zip(pool, best_ious):
        m = mask(c)
        # Ignore candidate touching the evaluation boundary, where no full
        # reference can be established. Never use this to filter inference.
        w = window(c)
        if (
            not valid[w][m].all()
            or (edge[w] & m).any()
            or c["metadata"].get("tile_edge", False)
            or clipped_ids.intersection(np.unique(truth[w][m]))
        ):
            continue
        score = c["native_score"]
        rows.append(
            {
                "family": c["family"],
                "region": region,
                "group": group,
                "sample": sample,
                "scene": scene,
                "score": score,
                "area_m2": float(m.sum() * gsd[0] * gsd[1]),
                "target": float(q >= 0.75),
            }
        )
    return rows


def bucket(score, area):
    return (
        "unknown" if score is None else str(min(4, int(score * 5))),
        "small" if area < 100 else "medium" if area < 500 else "large",
    )


def fit_calibration(rows, identities):
    """Smoothed family/score/size likelihood; leave-one-region-out validation."""
    regions = sorted({r["region"] for r in rows})
    if len(regions) < 3 or not rows:
        raise ValueError("Calibration requires at least three disjoint regions")
    families = set(identities)
    if any(
        r["family"] not in families or r["target"] not in (0.0, 1.0)
        for r in rows
    ):
        raise ValueError("Calibration family/target differs")

    def fit(data):
        tables = defaultdict(list)
        for r in data:
            f = r["family"]
            k = bucket(r["score"], r["area_m2"])
            tables[f].append(r["target"])
            tables[f + "|" + "|".join(k)].append(r["target"])
        return {
            k: {"n": len(v), "p": float((sum(v) + 2) / (len(v) + 4))}
            for k, v in tables.items()
        }

    def predict(table, row):
        f = row["family"]
        k = f + "|" + "|".join(bucket(row["score"], row["area_m2"]))
        family = table.get(f, {"n": 0, "p": 0.5})
        b = table.get(k, family)
        return (b["n"] * b["p"] + 20 * family["p"]) / (b["n"] + 20)

    errors = []
    baseline = []
    for region in regions:
        table = fit([r for r in rows if r["region"] != region])
        for row in (r for r in rows if r["region"] == region):
            q = predict(table, row)
            errors.append((q - row["target"]) ** 2)
            baseline.append(
                (
                    (0.5 if row["score"] is None else row["score"])
                    - row["target"]
                )
                ** 2
            )
    result = {
        "schema": "expert-calibration",
        "identities": identities,
        "regions": regions,
        "groups": sorted({r["group"] for r in rows}),
        "table": fit(rows),
        "oof_brier": float(np.mean(errors)),
        "baseline_brier": float(np.mean(baseline)),
        "supported": bool(np.mean(errors) < np.mean(baseline)),
        "qualified": False,
    }
    return sealed(result)


def calibrated_probability(profile, c, gsd):
    f = c["family"]
    score = c["native_score"]
    area = mask(c).sum() * gsd[0] * gsd[1]
    k = f + "|" + "|".join(bucket(score, area))
    table = profile["table"]
    if f not in table:
        return None
    fam = table[f]
    b = table.get(k, fam)
    return (b["n"] * b["p"] + 20 * fam["p"]) / (b["n"] + 20)


def fuse(pool, valid, gsd, profile, identities, region, group):
    """Calibrated whole-object conflict optimization, no semantic gate."""
    if (
        not profile["supported"]
        or identities != profile["identities"]
        or region in profile["regions"]
        or group in profile["groups"]
    ):
        raise ValueError("Unqualified or overlapping calibration")
    validate_pool(pool, valid.shape)
    scores = np.zeros(len(pool))
    eligible = []
    for i, c in enumerate(pool):
        m = mask(c)
        p = calibrated_probability(profile, c, gsd)
        if (
            p is None
            or p < 0.5
            or m.sum() < 4
            or ndi.label(m)[1] != 1
            or (m & ~valid[window(c)]).any()
        ):
            continue
        scores[i] = p
        eligible.append(i)
    chosen, trace = optimize_conflicts(pool, eligible, scores)
    ids = np.zeros(valid.shape, np.int32)
    for j, i in enumerate(chosen, 1):
        c = pool[i]
        ids[window(c)][mask(c)] = j
    return ids, {"selected": chosen, "optimization": trace, "qualified": False}


def route(
    catalog, available, gsd, *, off_nadir=False, max_experts=4, quality=None
):
    """Resolution-aware advisory routing; never activate unavailable models.

    This is deterministic role routing, not a learned claim of accuracy.
    A calibration profile can rank supported experts within each role.
    """
    if (
        not 1 <= max_experts <= len(catalog)
        or len(gsd) != 2
        or not np.isfinite(gsd).all()
        or min(gsd) <= 0
    ):
        raise ValueError("Invalid expert route")
    scale = float(np.sqrt(gsd[0] * gsd[1]))
    roles = (
        ("resolution",)
        if 3 <= scale <= 5
        else (
            ("perspective", "instance", "geometry", "topology", "semantic")
            if off_nadir
            else ("instance", "geometry", "topology", "semantic")
        )
    )
    chosen = []
    for role in roles:
        options = [
            n
            for n, s in catalog.items()
            if n in available
            and s["role"] == role
            and (
                "gsd_range" not in s
                or min(gsd) >= s["gsd_range"][0]
                and max(gsd) <= s["gsd_range"][1]
            )
        ]
        if quality:
            options.sort(key=lambda n: (-quality.get(n, 0.0), n))
        if options:
            chosen.append(options[0])
        if len(chosen) == max_experts:
            break
    return {
        "experts": chosen,
        "abstain": not chosen,
        "source_gsd_m": list(gsd),
        "off_nadir_declared": off_nadir,
        "qualified": False,
    }
