"""Data-independent design preview; never a sealed executable approval."""

from typing import Literal
from pydantic import Field, model_validator
from .research_plan import Strict, Plan
from .research_intelligence import capabilities, input_requirements
from orchestration.reproducibility import canonical_hash


class Design(Strict):
    status: Literal["designed", "clarification", "unsupported"]
    plan: Plan | None = None
    clarification: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def coherent(self):
        if (self.status == "designed") != (self.plan is not None):
            raise ValueError("Only a designed response contains a plan.")
        if self.plan is not None and self.plan.holdout:
            raise ValueError(
                "Locked holdout cannot be designed by a language model."
            )
        if self.status == "clarification":
            if (
                not self.clarification
                or not self.clarification.strip().endswith(("?", "？"))
            ):
                raise ValueError("Clarification must be a question.")
        elif self.clarification is not None:
            raise ValueError("Unexpected clarification.")
        return self


def dependency_layers(plan):
    """Deterministic topological waves, not an execution schedule."""
    remaining = {s.id: set(s.depends_on) for s in plan.steps}
    layers = []
    while remaining:
        ready = sorted(k for k, v in remaining.items() if not v)
        if not ready:
            raise ValueError("Cyclic research plan.")
        layers.append(ready)
        for key in ready:
            del remaining[key]
        for deps in remaining.values():
            deps.difference_update(ready)
    return layers


def requirements(plan, context):
    """Derive all declared input constraints from registered tool contracts."""
    from .research_optical import ROLES

    available = capabilities(context)
    required = input_requirements(
        {"separate_building_image": context.separate_building_image}
    )
    rows = {}
    for step in plan.steps:
        keys = set(required[step.tool])
        if step.tool in (
            "optical_profile",
            "optical_change",
            "terrain_optical_association",
        ):
            keys.update(
                "optical_role:" + r for r in ROLES[step.params["index"]]
            )
        if step.tool == "building_extraction":
            count = max(
                2 if step.params["strategy"] == "ensemble" else 1,
                (step.params.get("model_index") or 0) + 1,
            )
            keys.add("building_models_at_least:" + str(count))
        for key in keys:
            rows.setdefault(key, []).append(step.id)

    def present(key):
        if key.startswith("optical_role:"):
            return bool(
                available["optical_config"]
                and key.split(":", 1)[1] in available["optical_roles"]
            )
        if key.startswith("building_models_at_least:"):
            return available["building_models"] >= int(key.split(":", 1)[1])
        return bool(available.get(key))

    # GRD cannot supply the complex samples needed for interferometric coherence.
    optical_tools = {
        "optical_profile",
        "optical_change",
        "terrain_optical_association",
        "landcover_classification",
    }
    tools = {s.tool for s in plan.steps}
    imagery_hint = (
        ["sentinel-2-l2a", "landsat-c2-l2"] if tools & optical_tools else []
    )
    conflicts = []
    building_image_tools = {
        "building_extraction",
        "building_statistics",
        "building_terrain",
        "building_sensitivity",
        "building_reference_validation",
    }
    # The automatic adapters bind one image asset to the plan. Do not label
    # this as missing models, nor permit reflectance/RGB substitution.
    # Explicitly supplied assets are handled by native input validation.
    if (
        not context.separate_building_image
        and not context.image_id
        and tools & building_image_tools
        and tools & optical_tools
    ):
        conflicts.append(
            "Automatic source preparation requires separate aerial RGB and calibrated optical reflectance assets for this mixed design; the current run has one image role. Review the scientific scope or supply a physically compatible approved image."
        )
    modes = {k for k in rows if k.startswith("raster_")}
    if len(modes) > 1:
        conflicts.append(
            "The current ResearchContext supports only one raster configuration mode per run."
        )
    if (
        "after_image" in rows
        and "landcover_classification" in tools
        and tools & {"optical_change", "spectral_change"}
    ):
        conflicts.append(
            "A single after_image cannot safely serve as both optical acquisition and categorical training labels."
        )
    result = []
    for key in sorted(rows):
        result.append(
            {
                "key": key,
                "status": "declared" if present(key) else "missing",
                "steps": sorted(rows[key]),
                "catalog_hints": imagery_hint if key == "image" else [],
            }
        )
    return {
        "requirements": result,
        "conflicts": conflicts,
        "dependency_layers": dependency_layers(plan),
        "step_count": len(plan.steps),
        "conditional_step_count": sum(s.when is not None for s in plan.steps),
        "qualification": "Declared input availability is not byte, grid, physical-semantic or accuracy verification. Catalog hints are metadata only. Dependency layers are not a resource schedule.",
    }


def preview(design, context, project, question, *, prepare=False):
    """Compute a non-executable design receipt; never approve or enqueue."""
    if design.plan is None:
        return {
            "status": design.status,
            "clarification": design.clarification,
            "plan": None,
            "assessment": None,
            "execution_authorized": False,
            "proposal": None,
        }
    plan = design.plan
    assessment = requirements(plan, context)
    from .research_source_preparation import schedule

    assessment["source_preparation"] = schedule(plan, context)
    if assessment["conflicts"]:
        state = "incompatible_design"
    elif any(r["status"] == "missing" for r in assessment["requirements"]):
        state = "needs_inputs"
    else:
        from .research_plan import freeze_context
        from .research_intelligence import validate_capability
        from .research_preflight import check
        from storage.database import StorageError

        try:
            validate_capability(plan, capabilities(context))
            frozen = freeze_context(project, context, plan)
            assessment["native_grids"] = check(plan, frozen)
            state = "ready_for_review"
        except (
            StorageError,
            ValueError,
            OSError,
            TypeError,
            KeyError,
        ) as error:
            assessment["diagnostic"] = str(error)[:300]
            state = "incompatible_inputs"
    assessment["status"] = state
    proposal = None
    if prepare and state == "ready_for_review":
        from .research_plan import seal

        frozen["question"] = question
        proposal = {
            "plan": plan.model_dump(mode="json"),
            "context": frozen,
            "plan_sha256": seal(project, plan, frozen),
            "planner": {"mode": "reviewed_scientific_design"},
            "status": "requires_approval",
        }
    normalized = plan.model_dump(mode="json")
    return {
        "status": "designed",
        "clarification": None,
        "plan": normalized,
        "assessment": assessment,
        "design_sha256": canonical_hash(
            {
                "schema": "geofathom-design-preview-1",
                "project": project,
                "question": question,
                "plan": normalized,
                "context": context.model_dump(mode="json"),
            }
        ),
        "execution_authorized": False,
        "proposal": proposal,
    }
