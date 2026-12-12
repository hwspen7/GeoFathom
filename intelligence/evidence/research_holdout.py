"""Locked, geographically disjoint evaluation after adaptive calibration.

Separation is enforced for the selected AOIs, image bytes and reference layers.
The operator must attest that these data were not used to train or tune the
candidate; external training history cannot be certified by this software.
"""

from shapely.geometry import shape
from .research_plan import Plan, route_models
from .research_statistics import evaluate_reference_protocol


def locked_plan(parent):
    opt = parent.get("optimization")
    if (
        parent.get("status") != "completed"
        or not opt
        or opt.get("stop_reason")
        not in (
            "target_met",
            "plateau",
            "trial_budget_exhausted",
            "model_pass_budget_exhausted",
            "search_exhausted",
        )
        or not opt.get("incumbent")
    ):
        raise ValueError(
            "Holdout requires a completed calibration with a verified incumbent."
        )
    sid = opt["incumbent"]
    by_id = {s["id"]: s for s in parent["plan"]["steps"]}
    validation = by_id[sid]
    extraction = by_id[validation["params"]["source_step"]]
    if not any(
        s["step"] == sid and s["status"] == "completed"
        for s in parent["sections"]
    ):
        raise ValueError(
            "Calibration incumbent has no completed validation evidence."
        )
    return Plan.model_validate(
        {
            "title": "Locked geographic holdout",
            "holdout": True,
            "steps": [
                {
                    "id": "extract",
                    "tool": "building_extraction",
                    "params": extraction["params"],
                },
                {
                    "id": "validate",
                    "tool": "building_reference_validation",
                    "depends_on": ["extract"],
                    "params": {
                        **validation["params"],
                        "source_step": "extract",
                    },
                },
            ],
        }
    )


def prepare_receipt(project, parent, supplied, frozen, plan):
    from analysis.selection import select_features
    from .research_plan import vector_fingerprint
    from storage.database import _connect

    if not supplied.holdout_unused_confirmed:
        raise ValueError(
            "Confirm that holdout imagery and reference were not used for training or calibration."
        )
    if plan.model_dump(mode="json") != locked_plan(parent).model_dump(
        mode="json"
    ):
        raise ValueError(
            "Holdout plan must preserve the calibrated model and parameters."
        )
    previous = parent["context"]
    if not shape(previous["area"]).disjoint(shape(frozen["area"])):
        raise ValueError(
            "Holdout AOI must be geographically disjoint, including its boundary."
        )
    current_image = (
        frozen["assets"].get("building_image") or frozen["assets"]["image"]
    )
    previous_image = (
        previous["assets"].get("building_image") or previous["assets"]["image"]
    )
    if current_image["sha256"] == previous_image["sha256"]:
        raise ValueError("Holdout requires different image bytes.")
    if not current_image["covers_aoi"]:
        raise ValueError("Holdout image must cover the full AOI.")
    if frozen["reference_layer"]["id"] == previous["reference_layer"]["id"]:
        raise ValueError("Holdout requires a separate reference layer.")
    if (
        frozen["models"] != previous["models"]
        or frozen["memory_mb"] != previous["memory_mb"]
    ):
        raise ValueError(
            "Holdout requires the original approved model bytes, order and memory budget."
        )
    if frozen["max_pixels"] != previous["max_pixels"]:
        raise ValueError(
            "Holdout requires the original approved raster pixel budget."
        )
    if frozen["software"] != previous["software"]:
        raise ValueError(
            "Holdout requires the same scientific software identity."
        )
    with _connect() as conn:
        if (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_holdout_claims'"
            ).fetchone()
            and conn.execute(
                "SELECT 1 FROM research_holdout_claims WHERE parent_run_id=?",
                (parent["run_id"],),
            ).fetchone()
        ):
            raise ValueError(
                "This calibration parent already has an approved holdout run."
            )
    selected = select_features(
        project,
        frozen["area"],
        "intersects",
        [frozen["reference_layer"]["id"]],
        limit=500,
        visible_only=False,
    )
    aoi = shape(frozen["area"])
    if selected["total"] != len(selected["results"]) or not selected["results"]:
        raise ValueError(
            "Holdout requires a nonempty complete reference selection of at most 500 objects."
        )
    from .research_tools import _area

    small_count = 0
    for item in selected["results"]:
        geom = shape(item["geometry"])
        if (
            not geom.is_valid
            or geom.geom_type not in ("Polygon", "MultiPolygon")
            or not aoi.contains(geom)
            or geom.intersects(aoi.boundary)
        ):
            raise ValueError(
                "Holdout reference objects must be valid polygons wholly inside the AOI without touching its boundary."
            )
        if _area(geom) < 100:
            small_count += 1
    if vector_fingerprint(project) != frozen["vector_sha256"]:
        raise ValueError("Reference data changed while preparing holdout.")
    rule = parent["plan"]["optimization"]
    if len(selected["results"]) < rule["minimum_references"]:
        raise ValueError(
            "Holdout reference count is below the original preregistered minimum."
        )
    if (
        rule["small_recall_target"] is not None
        and small_count < rule["minimum_small_references"]
    ):
        raise ValueError(
            "Holdout small-reference count is below the original preregistered minimum."
        )
    incumbent = next(
        c
        for c in parent["optimization"]["comparison"]["candidates"]
        if c["step"] == parent["optimization"]["incumbent"]
    )
    primary, secondary = route_models(
        frozen["models"],
        plan.steps[0].params["strategy"],
        frozen["memory_mb"],
        plan.steps[0].params.get("model_index"),
    )
    return {
        "protocol": "geographic_holdout_v1",
        "parent_run_id": parent["run_id"],
        "parent_report_sha256": parent["report_sha256"],
        "calibration_step": incumbent["step"],
        "calibration_metrics": {
            k: incumbent[k] for k in ("precision", "recall", "f1")
        },
        "rule": {**rule, "validation_steps": ["validate"]},
        "expected_reference_count": len(selected["results"]),
        "expected_small_reference_count": small_count,
        "models": [m["id"] for m in (primary, secondary) if m],
        "operator_unused_attestation": True,
        "qualification": "Disjoint AOIs, different image bytes and separate reference layers verified. Independence from external training and prior tuning is operator-attested, not certified. One approved evaluation per calibration parent; no automatic promotion.",
    }


def evaluate_holdout(receipt, sections, run_status):
    by_step = {s["step"]: s for s in sections}
    evaluated = evaluate_reference_protocol(receipt["rule"], by_step)
    candidate = evaluated["candidates"][0]
    status = "inconclusive"
    reason = candidate.get("reason")
    if (
        run_status == "completed"
        and candidate["status"] in ("eligible", "below_threshold")
        and candidate["references"] == receipt["expected_reference_count"]
    ):
        status = (
            "targets_met"
            if candidate["status"] == "eligible"
            else "targets_not_met"
        )
        target = receipt["rule"]["small_recall_target"]
        if target is not None:
            small = next(
                g
                for g in candidate["size_strata"]
                if g["size"] == "under_100_m2"
            )
            if (
                small["references"]
                < receipt["rule"]["minimum_small_references"]
            ):
                status = "inconclusive"
                reason = "Insufficient small-reference sample."
            elif small["references"] != receipt.get(
                "expected_small_reference_count", small["references"]
            ):
                status = "inconclusive"
                reason = "Small-reference population differs from the approved holdout."
            elif small["recall"] < target:
                status = "targets_not_met"
    elif (
        run_status == "completed"
        and candidate.get("references") != receipt["expected_reference_count"]
    ):
        reason = "Reference population differs from the approved holdout."
    delta = {
        k: candidate[k] - receipt["calibration_metrics"][k]
        for k in ("precision", "recall", "f1")
        if k in candidate
    }
    return {
        "status": status,
        "reason": reason,
        "candidate": candidate,
        "calibration_metrics": receipt["calibration_metrics"],
        "holdout_minus_calibration": delta,
        "parent_report_sha256": receipt["parent_report_sha256"],
        "qualification": receipt["qualification"]
        + " Differences are descriptive, not a paired significance test across regions.",
    }
