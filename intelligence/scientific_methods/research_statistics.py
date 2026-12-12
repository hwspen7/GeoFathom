"""Bounded reference-cohort comparisons and explicitly qualified uncertainty."""

from itertools import combinations
from math import comb, isfinite, sqrt
from statistics import NormalDist
from orchestration.reproducibility import canonical_hash


def _numeric(x):
    return (
        not isinstance(x, bool) and isinstance(x, (int, float)) and isfinite(x)
    )


def _digest(x):
    return (
        isinstance(x, str)
        and len(x) == 64
        and all(c in "0123456789abcdef" for c in x)
    )


def validate_cohort(evidence, metrics, threshold):
    if (
        not isinstance(evidence, dict)
        or evidence.get("iou_threshold") != threshold
    ):
        raise ValueError("Reference evaluation threshold changed.")
    rows = evidence["observations"]
    if (
        not isinstance(rows, list)
        or len(rows) > 500
        or len(rows) != metrics["references"]
    ):
        raise ValueError("Reference cohort count inconsistent.")
    ids = []
    hits = 0
    for row in rows:
        identity = row["reference_sha256"]
        area = row["area_m2"]
        score = row["matched_iou"]
        if not _digest(identity) or not _numeric(area) or area <= 0:
            raise ValueError("Invalid reference identity or area.")
        ids.append(identity)
        if score is not None:
            if not _numeric(score) or not threshold <= score <= 1:
                raise ValueError("Matched IoU outside approved range.")
            hits += 1
    if (
        len(set(ids)) != len(ids)
        or canonical_hash(ids) != evidence["cohort_sha256"]
        or hits != metrics["matched"]
    ):
        raise ValueError("Reference matching evidence inconsistent.")
    support = evidence.get("support")
    if support is not None:
        n, k = support["aoi_pixels"], support["valid_pixels"]
        if (
            type(n) is not int
            or type(k) is not int
            or not 0 < k <= n
            or not _digest(support["sha256"])
            or not _numeric(support["valid_fraction"])
            or abs(support["valid_fraction"] - k / n) > 1e-12
        ):
            raise ValueError("Invalid inference support evidence.")
    from .research_spatial_statistics import validate_memberships

    validate_memberships(evidence)
    return rows


def wilson(success, total, confidence=0.95):
    """Descriptive Wilson interval under an independent Bernoulli assumption."""
    if (
        type(success) is not int
        or type(total) is not int
        or not 0 <= success <= total
        or total <= 0
    ):
        raise ValueError(
            "Wilson interval requires integer counts and positive denominator."
        )
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = (
        z
        * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / denominator
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def _harmonic(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def exact_discordance(a, b):
    """Two-sided exact McNemar/binomial test, conditional on discordant pairs."""
    n = a + b
    return (
        min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)
        if n
        else 1.0
    )


def _paired(a, b):
    ar = a["observations"]
    br = b["observations"]
    left = sum(
        x["matched_iou"] is not None and y["matched_iou"] is None
        for x, y in zip(ar, br)
    )
    right = sum(
        x["matched_iou"] is None and y["matched_iou"] is not None
        for x, y in zip(ar, br)
    )
    return {
        "a_only": left,
        "b_only": right,
        "recall_difference_b_minus_a": (right - left) / len(ar),
        "p_exact": exact_discordance(left, right),
    }


def _holm(pairs):
    previous = 0.0
    for rank, row in enumerate(sorted(pairs, key=lambda x: x["p_exact"])):
        previous = max(previous, min(1.0, (len(pairs) - rank) * row["p_exact"]))
        row["p_holm"] = previous


def evaluate_reference_protocol(rule, by_step):
    candidates = []
    cohorts = {}
    reasons = []
    for sid in rule["validation_steps"]:
        section = by_step.get(sid, {})
        metrics = section.get("metrics", {})
        evidence = section.get("comparison_evidence")
        row = {"step": sid, "status": "inconclusive"}
        if (
            section.get("status") != "completed"
            or not section.get("output_sha256")
            or not evidence
        ):
            row["reason"] = "Missing verified paired evidence."
        else:
            try:
                observations = validate_cohort(
                    evidence, metrics, evidence["iou_threshold"]
                )
                n, m, tp = (
                    metrics[k] for k in ("predictions", "references", "matched")
                )
                if any(
                    type(v) is not int for v in (n, m, tp)
                ) or not 0 <= tp <= min(n, m):
                    raise ValueError("Invalid integer confusion counts.")
                row.update(
                    predictions=n,
                    references=m,
                    matched=tp,
                    output_sha256=section["output_sha256"],
                )
                if n:
                    row["precision"] = tp / n
                if m:
                    row["recall"] = tp / m
                if n + m:
                    row["f1"] = 2 * tp / (n + m)
                if (
                    m < rule["minimum_references"]
                    or n < rule["minimum_predictions"]
                ):
                    row["reason"] = (
                        "Insufficient reference or prediction sample."
                    )
                elif (
                    not evidence.get("support")
                    or evidence["support"]["valid_fraction"]
                    < rule["minimum_valid_fraction"]
                ):
                    row["reason"] = (
                        "Insufficient verified native image support."
                    )
                else:
                    row["valid_fraction"] = evidence["support"][
                        "valid_fraction"
                    ]
                    # Individual Wilson intervals; harmonic lower score is a
                    # conservative descriptive ranking heuristic, not a joint F1 CI.
                    pi = wilson(tp, n, rule["confidence_level"])
                    ri = wilson(tp, m, rule["confidence_level"])
                    row.update(
                        precision_interval=pi,
                        recall_interval=ri,
                        wilson_lower_f1=_harmonic(pi[0], ri[0]),
                    )
                    strata = []
                    for label, low, high in (
                        ("under_100_m2", 0, 100),
                        ("100_to_500_m2", 100, 500),
                        ("at_least_500_m2", 500, float("inf")),
                    ):
                        group = [
                            x
                            for x in observations
                            if low <= x["area_m2"] < high
                        ]
                        hits = sum(x["matched_iou"] is not None for x in group)
                        strata.append(
                            {
                                "size": label,
                                "references": len(group),
                                "matched": hits,
                                "recall": hits / len(group) if group else None,
                            }
                        )
                    row["size_strata"] = strata
                    row["rank_score"] = (
                        row["f1"]
                        if rule["ranking"] == "point_f1"
                        else row["wilson_lower_f1"]
                    )
                    row["status"] = (
                        "eligible"
                        if all(
                            row[k] >= rule["minimum_" + k]
                            for k in ("precision", "recall", "f1")
                        )
                        else "below_threshold"
                    )
                    cohorts[sid] = evidence
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                row["reason"] = str(error)[:200]
        if row.get("reason"):
            reasons.append(sid + ": " + row["reason"])
        candidates.append(row)
    preferred = []
    pairs = []
    comparable = len(cohorts) == len(candidates)
    if comparable:
        first = next(iter(cohorts.values()))
        identity = lambda e: (
            e["cohort_sha256"],
            e["support"],
            e["source_sha256"],
            e["iou_threshold"],
            [(x["reference_sha256"], x["area_m2"]) for x in e["observations"]],
            e.get("spatial_blocks"),
        )
        comparable = all(
            identity(e) == identity(first) for e in cohorts.values()
        )
        if not comparable:
            reasons.append(
                "Candidate reference cohorts, actual valid pixel masks, source identities or IoU thresholds differ."
            )
    if not comparable:
        status = "inconclusive"
    else:
        for a, b in combinations(rule["validation_steps"], 2):
            pairs.append({"a": a, "b": b, **_paired(cohorts[a], cohorts[b])})
        _holm(pairs)
        eligible = [c for c in candidates if c["status"] == "eligible"]
        if not eligible:
            status = "no_eligible_candidate"
        else:
            best = max(c["rank_score"] for c in eligible)
            preferred = [
                c["step"]
                for c in eligible
                if best - c["rank_score"] <= rule["tie_tolerance"] + 1e-12
            ]
            status = "tie" if len(preferred) > 1 else "preferred"
    result = {
        "status": status,
        "preferred_steps": preferred,
        "candidates": candidates,
        "rule": rule,
        "paired_recall": pairs,
        "reasons": reasons,
        "scope": "Same approved reference cohort and actual native image support. Size-stratum recall is descriptive. Wilson intervals and Holm-adjusted exact paired recall tests assume independent objects; spatial dependence is not accounted for. The harmonic lower score is not an F1 confidence interval. No held-out generalization, significance-based promotion or automatic deployment.",
    }
    # Preserve legacy report serialization when historical evidence lacks
    # spatial memberships. New evidence carries a separate qualified analysis.
    if (
        comparable
        and len(cohorts) > 1
        and all("spatial_blocks" in e for e in cohorts.values())
    ):
        from .research_spatial_statistics import compare

        result["spatial_block_recall"] = compare(cohorts)
    return result
