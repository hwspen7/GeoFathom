"""Evidence-driven bounded midpoint refinement of continuous factorial axes.

This is sampled descriptive sensitivity, not an optimizer or a convergence proof.
"""

from math import isfinite
from .research_factorial import PROTOCOLS, specification, recognize, evaluate

POLICY = {"runoff_factorial": 1.0, "savi_factorial": 0.01}
QUALIFICATION = (
    "Exploratory midpoint interpolation checks on the same native cells. "
    "A tolerance applies only at sampled points, not the entire parameter space. "
    "No accuracy, significance, independent validation or automatic promotion."
)


def _matches(actual, expected):
    return len(actual) == len(expected) and all(
        a.get("id") == b["id"]
        and a.get("tool") == b["tool"]
        and a.get("params") == b["params"]
        and not a.get("depends_on")
        and not a.get("when")
        for a, b in zip(actual, expected)
    )


def _steps(family, axis, positions, first):
    tool, a, aa, b, bb, fixed, _, _ = PROTOCOLS[family]
    levels, other, other_levels = (aa, b, bb) if axis == a else (bb, a, aa)
    return [
        {
            "id": "refine_" + str(first + i * 2 + j),
            "tool": tool,
            "params": {
                **fixed,
                axis: levels[0] + t * (levels[1] - levels[0]),
                other: y,
            },
        }
        for i, t in enumerate(positions)
        for j, y in enumerate(other_levels)
    ]


def decision(plan, evidence):
    """Return exact next steps or a terminal reason; never truncate a round."""
    steps = plan.get("steps", [])
    if any(
        plan.get(k)
        for k in ("holdout", "optimization", "model_selection", "hypotheses")
    ):
        raise ValueError("Campaign requires an unmodified factorial protocol.")
    family = recognize({**plan, "steps": steps[:4]})
    if family not in POLICY or len(steps) not in (4, 6, 10):
        raise ValueError(
            "Campaign supports continuous runoff and SAVI factorial roots only."
        )
    tool, a, aa, b, bb, _, metric, unit = PROTOCOLS[family]
    tol = POLICY[family]
    base = {
        "family": family,
        "metric": metric,
        "unit": unit,
        "tolerance": tol,
        "total_planned_jobs": len(steps),
        "max_total_jobs": 10,
        "remaining_jobs": 10 - len(steps),
        "next_steps": [],
        "qualification": QUALIFICATION,
    }
    root = evaluate(family, evidence)
    if root["status"] != "descriptive_comparison":
        return {**base, "status": "inconclusive", "reason": root["reason"]}
    effects = root["contrasts"]["simple_effects"]
    # Deterministic tie-break: original factor order. Same response units.
    axis = max(
        (a, b), key=lambda k: max(abs(r["difference"]) for r in effects[k])
    )
    base["axis"] = axis
    expected = specification(family)["steps"]
    midpoint = _steps(family, axis, [0.5], 0)
    quarters = _steps(family, axis, [0.25, 0.75], 2)
    if len(steps) >= 6:
        expected += midpoint
    if len(steps) == 10:
        expected += quarters
    if not _matches(steps, expected):
        raise ValueError(
            "Campaign graph differs from the deterministic protocol."
        )
    # Root order is a0b0,a0b1,a1b0,a1b1.
    v = [r["value"] for r in root["arms"]]
    low, high = (
        ([v[0], v[1]], [v[2], v[3]])
        if axis == a
        else ([v[0], v[2]], [v[1], v[3]])
    )
    base["endpoint_effects"] = [y - x for x, y in zip(low, high)]
    if len(steps) == 4:
        return {
            **base,
            "status": "next_round",
            "reason": "Sample the midpoint of the axis with the greatest endpoint sensitivity.",
            "next_steps": midpoint,
        }
    reference = evidence["factorial_0"]
    raw = reference["result"]
    m = reference["metrics"]

    def values(ids):
        out = []
        for sid in ids:
            row = evidence.get(sid, {})
            r = row.get("result", {})
            metrics = row.get("metrics", {})
            value = metrics.get(metric)
            h = row.get("output_sha256")
            try:
                finite = type(value) in (int, float) and isfinite(value)
            except OverflowError:
                finite = False
            if (
                row.get("status") != "completed"
                or not finite
                or not isinstance(h, str)
                or len(h) != 64
                or any(c not in "0123456789abcdef" for c in h)
                or r.get("support_sha256") != raw["support_sha256"]
                or r.get("provenance", {}).get("source_sha256")
                != raw["provenance"]["source_sha256"]
                or type(metrics.get("valid_pixels")) is not int
                or metrics["valid_pixels"] != m["valid_pixels"]
                or type(metrics.get("cell_area_m2")) not in (int, float)
                or metrics["cell_area_m2"] != m["cell_area_m2"]
            ):
                return None
            params = next(s["params"] for s in steps if s["id"] == sid)
            if (
                not 0
                <= value
                <= (
                    params["rainfall_mm"] if family == "runoff_factorial" else 1
                )
            ):
                return None
            out.append(value)
        return out

    mid = values(["refine_0", "refine_1"])
    if mid is None:
        return {
            **base,
            "status": "inconclusive",
            "reason": "Midpoint evidence missing, invalid or on different support.",
        }

    def monotone(rows):
        if family == "runoff_factorial":
            return all(
                x <= y
                for left, right in zip(rows, rows[1:])
                for x, y in zip(left, right)
            ) and all(r[0] <= r[1] for r in rows)
        if axis == "threshold":
            return all(
                x >= y
                for left, right in zip(rows, rows[1:])
                for x, y in zip(left, right)
            )
        return all(r[0] >= r[1] for r in rows)

    if not monotone([low, mid, high]):
        return {
            **base,
            "status": "inconclusive",
            "reason": "Refined observations violate physical monotonicity.",
        }

    def residual(x, y, z):
        return [abs(b - (a / 2 + c / 2)) for a, b, c in zip(x, y, z)]

    errors = residual(low, mid, high)
    base["midpoint_residuals"] = errors
    if len(steps) == 6:
        if max(errors) <= tol:
            return {
                **base,
                "status": "sampled_tolerance_met",
                "reason": "Both midpoint residuals meet the fixed exploratory tolerance.",
            }
        return {
            **base,
            "status": "next_round",
            "reason": "Midpoint residual exceeds tolerance; sample both quarter points at both fixed levels.",
            "next_steps": quarters,
        }
    q1 = values(["refine_2", "refine_3"])
    q3 = values(["refine_4", "refine_5"])
    if q1 is None or q3 is None or not monotone([low, q1, mid, q3, high]):
        return {
            **base,
            "status": "inconclusive",
            "reason": "Quarter-point evidence missing, invalid or violates monotonicity.",
        }
    # A quarter round is only admissible if it was warranted by prior evidence.
    if max(errors) <= tol:
        raise ValueError(
            "Campaign contains an unnecessary quarter-point round."
        )
    local = residual(low, q1, mid) + residual(mid, q3, high)
    return {
        **base,
        "local_residuals": local,
        "status": "sampled_tolerance_met"
        if max(local) <= tol
        else "budget_exhausted",
        "reason": "All four local midpoint residuals meet tolerance."
        if max(local) <= tol
        else "Ten-job campaign limit reached without meeting all sampled tolerances.",
    }


def preview(project, run_id):
    """Recompute from immutable verified child receipts; reuse existing DAG leases."""
    from . import research_revision as revision
    from . import research_executor as engine
    from .research_plan import Plan
    from .research_preflight import check
    from orchestration.reproducibility import canonical_hash

    parent = engine.get(project, run_id)
    if parent["status"] not in ("completed", "failed", "cancelled"):
        raise ValueError("Finish the current campaign round before review.")
    document = engine.report(project, run_id)
    plan = Plan.model_validate(parent["plan"])
    n = len(plan.steps)
    receipt = parent["context"].get("revision_receipt", {})
    if (
        n == 4
        and receipt
        or n in (6, 10)
        and (
            receipt.get("round") != {6: 1, 10: 2}[n]
            or receipt.get("cumulative_new_jobs") != n - 4
            or set(receipt.get("checkpoints", {}))
            != {s.id for s in plan.steps[: (4 if n == 6 else 6)]}
        )
    ):
        raise ValueError(
            "Campaign requires the original root and reused revision checkpoints."
        )
    evidence = {}
    for step in plan.steps:
        node = parent["steps"][step.id]
        if node.get("attempt") != 1 or node.get("history"):
            raise ValueError(
                "Campaign excludes retried arms from its fixed distinct-job budget."
            )
        if node["status"] != "completed":
            continue
        source_run, source_plan = revision._source(parent, node)
        verified = revision._checkpoint(
            project,
            step,
            parent["context"],
            parent["steps"],
            source_run,
            source_plan,
        )
        job = engine._read_child(project, node["job_id"])
        if (
            not job
            or canonical_hash(job["result"]) != verified["output_sha256"]
        ):
            raise ValueError("Campaign evidence changed during review.")
        evidence[step.id] = {
            "status": "completed",
            "result": job["result"],
            "metrics": verified["metrics"],
            "output_sha256": verified["output_sha256"],
        }
    result = decision(parent["plan"], evidence)
    if engine.get(project, run_id) != parent:
        raise ValueError("Campaign parent changed during review.")
    result["parent_report_sha256"] = document["report_sha256"]
    result["proposal"] = None
    if result["status"] == "next_round" and parent["status"] != "completed":
        result.update(
            status="inconclusive",
            reason="Current round was not successfully completed.",
            next_steps=[],
        )
    if result["status"] == "next_round":
        from storage.database import _connect

        with _connect() as conn:
            engine._schema(conn)
            child = conn.execute(
                "SELECT child_run_id FROM research_revision_links WHERE parent_run_id=?",
                (run_id,),
            ).fetchone()
        if child:
            return {
                **result,
                "status": "already_extended",
                "reason": "An approved child already exists.",
                "next_steps": [],
                "child_run_id": child["child_run_id"],
            }
        ids = [s.id for s in plan.steps]
        envelope = revision.Envelope(
            allowed_tools=[plan.steps[0].tool],
            max_new_jobs=len(result["next_steps"]),
            max_model_passes=0,
        )
        patch = revision.Patch(
            title="Adaptive campaign: " + result["family"],
            reason=result["reason"],
            evidence_steps=ids,
            reuse=ids,
            steps=result["next_steps"],
        )
        proposal, _ = revision.prepare(
            project, run_id, envelope, patch, (parent, document)
        )
        # The normal prepare check re-resolves frozen inputs; preflight also
        # checks native resource and physical constraints for the added arms.
        check(Plan.model_validate(proposal["plan"]), proposal["context"])
        result["proposal"] = proposal
    return result


def approve(project, run_id, approved_hash):
    from . import research_revision as revision

    result = preview(project, run_id)
    proposal = result["proposal"]
    if proposal is None or proposal["plan_sha256"] != approved_hash:
        raise ValueError(
            "Campaign proposal or evidence changed; review the current decision."
        )
    receipt = proposal["context"]["revision_receipt"]
    return revision.create(
        project,
        run_id,
        revision.Envelope.model_validate(receipt["envelope"]),
        revision.Patch.model_validate(receipt["patch"]),
        approved_hash,
    )
