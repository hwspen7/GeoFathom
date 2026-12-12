"""Append-only dynamic DAG revisions with a sealed scope and reusable checkpoints.

A revision is a new durable run, not an edit to a historical plan. LLMs may
generate a new graph inside an operator-authorized envelope. No provider
output can mutate a checkpoint, change an original objective, or enlarge
the frozen inputs or the additional workload budget.
"""

import copy
import json
from uuid import uuid4
from pydantic import Field, model_validator
from storage.database import _connect, _now, StorageError
from orchestration.reproducibility import canonical_hash
from .research_plan import Strict, Step, Plan, ResearchContext, TOOLS, freeze_context, seal, route_models
from .research_intelligence import capabilities, validate_capability, input_requirements, safe_decisions, safe_optimization
from .research_tools import payload_for, verify_result
from . import research_executor as engine

MAX_ROUNDS = 3
MAX_ADDITIONAL_JOBS = 12
MAX_ADDITIONAL_MODEL_PASSES = 12


class Envelope(Strict):
    allowed_tools: list[str] = Field(min_length=1, max_length=len(TOOLS))
    max_new_jobs: int = Field(default=3, ge=1, le=6)
    max_model_passes: int = Field(default=0, ge=0, le=12)

    @model_validator(mode="after")
    def tools(self):
        if len(set(self.allowed_tools)) != len(self.allowed_tools) or any(
            t not in TOOLS for t in self.allowed_tools
        ):
            raise ValueError(
                "Revision tool allowlist must contain distinct registered tools."
            )
        return self


class Patch(Strict):
    title: str = Field(min_length=1, max_length=180)
    reason: str = Field(min_length=2, max_length=500)
    evidence_steps: list[str] = Field(min_length=1, max_length=24)
    reuse: list[str] = Field(default_factory=list, max_length=24)
    steps: list[Step] = Field(min_length=1, max_length=6)


def _supplied(context):
    assets = context["assets"]
    return ResearchContext.model_validate(
        {
            "area": context["area"],
            "image_id": assets.get("image", {}).get("id"),
            "separate_building_image": "building_image" in assets,
            "building_image_id": assets.get("building_image", {}).get("id"),
            "after_image_id": assets.get("after_image", {}).get("id"),
            "dem_id": assets.get("dem", {}).get("id"),
            "dem_meters_confirmed": "dem" in assets,
            "cloud_id": context.get("cloud_assets", {})
            .get("cloud", {})
            .get("id"),
            "reference_cloud_id": context.get("cloud_assets", {})
            .get("reference_cloud", {})
            .get("id"),
            "optical_config": context.get("optical_config"),
            "raster_config": context.get("raster_config"),
            "optical_period_composite_confirmed": any(
                a.get("temporal_semantics", {}).get("kind")
                == "period_composite"
                for a in assets.values()
            ),
            "spectral_bands": context["spectral_bands"],
            "full_image_spectral_confirmed": bool(context["spectral_bands"]),
            "model_ids": [m["id"] for m in context["models"]],
            "reference_layer_id": (context.get("reference_layer") or {}).get(
                "id"
            ),
            "reference_complete_confirmed": bool(
                context.get("reference_layer")
            ),
            "network_layer_id": (context.get("network_layer") or {}).get("id"),
            "network_topology_confirmed": bool(context.get("network_layer")),
            "max_pixels": context["max_pixels"],
            "memory_mb": context["memory_mb"],
        }
    )


def _snapshot(project, parent_id):
    parent = engine.get(project, parent_id)
    if parent["status"] not in ("completed", "failed") or parent["plan"].get(
        "holdout"
    ):
        raise ValueError(
            "Revision requires a completed or failed non-holdout run."
        )
    with _connect() as c:
        engine._schema(c)
        if c.execute(
            "SELECT 1 FROM research_revision_links WHERE parent_run_id=?",
            (parent_id,),
        ).fetchone():
            raise ValueError(
                "This parent already has an approved DAG revision."
            )
    document = engine.report(project, parent_id)
    if engine.get(project, parent_id) != parent:
        raise ValueError("Parent changed during evidence review.")
    return parent, document


def _signature(step):
    return canonical_hash({"tool": step.tool, "params": step.params})


def _checkpoint(project, step, context, state, expected_run, expected_plan):
    node = state[step.id]
    job = engine._read_child(project, node["job_id"])
    if (
        not job
        or job["id"] != node["job_id"]
        or job["status"] != "completed"
        or canonical_hash(job["result"]) != node["output_sha256"]
    ):
        raise ValueError("Checkpoint output missing or changed.")
    kind, payload = payload_for(step, context, state)
    if kind == "building_extraction":
        from geospatial_vision.buildings import validate

        payload = validate(payload).model_dump(mode="json")
    submitted = job["payload"].get("_research_receipt", {})
    actual = {
        k: v for k, v in job["payload"].items() if k != "_research_receipt"
    }
    if (
        job["kind"] != kind
        or canonical_hash(actual) != canonical_hash(payload)
        or submitted.get("run_id") != expected_run
        or submitted.get("plan_sha256") != expected_plan
        or submitted.get("step_id") != step.id
    ):
        raise ValueError("Checkpoint execution identity or parameters changed.")
    verified = verify_result(step, context, job)
    if any(node.get(key) != value for key, value in verified.items()):
        raise ValueError(
            "Checkpoint cached scientific evidence differs from verified output."
        )
    if any(state[d]["status"] != "completed" for d in step.depends_on):
        raise ValueError("Checkpoint prerequisite did not complete.")
    if step.when:
        decision = engine.condition_receipt(project, step, state)
        if not decision["decision"] or node.get("condition") != decision:
            raise ValueError(
                "Checkpoint conditional decision differs from verified evidence."
            )
    elif node.get("condition") is not None:
        raise ValueError("Unexpected checkpoint conditional decision.")
    return verified


def _source(parent, node):
    imported = node.get("reused_checkpoint")
    return (
        (imported["run_id"], imported["plan_sha256"])
        if imported
        else (parent["id"], parent["plan_sha256"])
    )


class RepeatedComputationError(ValueError):

    def __init__(self, step):
        self.step = {"id": step.id, "tool": step.tool, "params": step.params}
        super().__init__(
            "Revision repeats a previously planned computation; reuse completed evidence or change parameters."
        )


def prepare(project, parent_id, envelope, patch, snapshot=None):
    parent, document = snapshot or _snapshot(project, parent_id)
    old_context = parent["context"]
    old = Plan.model_validate(parent["plan"])
    prior = old_context.get("revision_receipt", {})
    round_no = prior.get("round", 0) + 1
    if round_no > MAX_ROUNDS:
        raise ValueError("Revision lineage round limit reached.")
    if len(patch.steps) > envelope.max_new_jobs:
        raise ValueError("Revision exceeds approved new-job budget.")
    total_jobs = prior.get("cumulative_new_jobs", 0) + len(patch.steps)
    if total_jobs > MAX_ADDITIONAL_JOBS:
        raise ValueError("Revision lineage job budget exhausted.")
    by_id = {s.id: s for s in old.steps}
    sections = {s["step"]: s for s in document["sections"]}
    if len(set(patch.evidence_steps)) != len(patch.evidence_steps) or any(
        s not in sections
        or sections[s]["status"] not in ("completed", "failed", "blocked")
        for s in patch.evidence_steps
    ):
        raise ValueError(
            "Revision must cite existing completed, failed or blocked steps."
        )
    # Expand the full dependency closure, never recreate a completed job.
    if len(set(patch.reuse)) != len(patch.reuse):
        raise ValueError("Duplicate checkpoint.")
    retained = set(patch.reuse)
    while True:
        if any(
            s not in by_id or parent["steps"][s]["status"] != "completed"
            for s in retained
        ):
            raise ValueError("Only verified completed steps can be reused.")
        closure = retained | {d for s in retained for d in by_id[s].depends_on}
        if closure == retained:
            break
        retained = closure
    history_ids = set(prior.get("historical_step_ids", [])) | set(by_id)
    new_ids = {s.id for s in patch.steps}
    if len(new_ids) != len(patch.steps) or history_ids & new_ids:
        raise ValueError(
            "New steps must have fresh identities across the revision lineage."
        )
    seen = set(prior.get("seen_computations", [])) | {
        _signature(s) for s in old.steps
    }
    for s in patch.steps:
        if s.tool not in envelope.allowed_tools:
            raise ValueError("Revision tool not allowed by the operator.")
        signature = _signature(s)
        if signature in seen:
            raise RepeatedComputationError(s)
        seen.add(signature)
    # A revision of calibration may run new experiments but cannot silently
    # redefine the IoU criterion. It never changes the parent decision.
    thresholds = set(prior.get("reference_thresholds", [])) or {
        s.params["iou_threshold"]
        for s in old.steps
        if s.tool == "building_reference_validation"
    }
    if thresholds and any(
        s.tool == "building_reference_validation"
        and s.params["iou_threshold"] not in thresholds
        for s in patch.steps
    ):
        raise ValueError(
            "Revision changes the original reference IoU standard."
        )
    plan = Plan.model_validate(
        {
            "title": patch.title,
            "steps": [
                s.model_dump(mode="json") for s in old.steps if s.id in retained
            ]
            + [s.model_dump(mode="json") for s in patch.steps],
        }
    )
    supplied = _supplied(old_context)
    validate_capability(plan, capabilities(supplied))
    fresh = freeze_context(project, supplied, plan)
    for key in ("area_sha256", "software", "max_pixels", "memory_mb"):
        if fresh[key] != old_context[key]:
            raise ValueError("Frozen revision input changed: " + key)
    for role, asset in fresh["assets"].items():
        if asset != old_context["assets"].get(role):
            raise ValueError("Frozen raster changed: " + role)
    for role, asset in fresh.get("cloud_assets", {}).items():
        if asset != old_context.get("cloud_assets", {}).get(role):
            raise ValueError("Frozen point cloud changed: " + role)
    for key in (
        "models",
        "spectral_bands",
        "reference_layer",
        "network_layer",
        "vector_sha256",
        "optical_config",
        "raster_config",
    ):
        if fresh.get(key) and fresh[key] != old_context.get(key):
            raise ValueError("Frozen revision input changed: " + key)
    passes = 0
    for step in patch.steps:
        if step.tool == "building_extraction":
            _, secondary = route_models(
                old_context["models"],
                step.params["strategy"],
                old_context["memory_mb"],
                step.params.get("model_index"),
            )
            passes += 1 + int(secondary is not None)
    total_passes = prior.get("cumulative_model_passes", 0) + passes
    if (
        passes > envelope.max_model_passes
        or total_passes > MAX_ADDITIONAL_MODEL_PASSES
    ):
        raise ValueError("Revision exceeds authorized model-pass budget.")
    checkpoints = {}
    for step in old.steps:
        if step.id in retained:
            node = parent["steps"][step.id]
            source_run, source_plan = _source(parent, node)
            _checkpoint(
                project,
                step,
                old_context,
                parent["steps"],
                source_run,
                source_plan,
            )
            checkpoints[step.id] = {
                "run_id": source_run,
                "plan_sha256": source_plan,
                "job_id": node["job_id"],
                "output_sha256": node["output_sha256"],
            }
    # Validate the full evidence dependency closure even when it is not reused.
    # In particular a conditional checkpoint must not rely on tampered cached
    # metrics from an omitted source node.
    cited = {
        sid
        for sid in patch.evidence_steps
        if parent["steps"][sid]["status"] == "completed"
    }
    while True:
        closure = cited | {d for sid in cited for d in by_id[sid].depends_on}
        if closure == cited:
            break
        cited = closure
    for step in old.steps:
        if step.id in cited - retained:
            node = parent["steps"][step.id]
            if node["status"] != "completed":
                raise ValueError(
                    "Cited evidence has an incomplete prerequisite."
                )
            source_run, source_plan = _source(parent, node)
            _checkpoint(
                project,
                step,
                old_context,
                parent["steps"],
                source_run,
                source_plan,
            )
    context = copy.deepcopy(old_context)
    context["parent_research"] = {
        "run_id": parent_id,
        "report_sha256": document["report_sha256"],
        "area_sha256": old_context["area_sha256"],
    }
    context["revision_receipt"] = {
        "protocol": "append_only_dag_v1",
        "parent_run_id": parent_id,
        "parent_report_sha256": document["report_sha256"],
        "round": round_no,
        "envelope": envelope.model_dump(mode="json"),
        "patch": patch.model_dump(mode="json"),
        "checkpoints": checkpoints,
        "new_jobs": len(patch.steps),
        "model_passes": passes,
        "cumulative_new_jobs": total_jobs,
        "cumulative_model_passes": total_passes,
        "historical_step_ids": sorted(history_ids | new_ids),
        "seen_computations": sorted(seen),
        "reference_thresholds": sorted(thresholds),
        "historical_computations": list(
            {
                row["id"]: row
                for row in [
                    *prior.get("historical_computations", []),
                    *[s.model_dump(mode="json") for s in old.steps],
                    *[s.model_dump(mode="json") for s in patch.steps],
                ]
            }.values()
        ),
        "qualification": "New experiments are exploratory extensions. The original objectives, failures and decisions remain in the parent report; no retroactive claim of target attainment.",
    }
    return {
        "plan": plan.model_dump(mode="json"),
        "context": context,
        "plan_sha256": seal(project, plan, context),
        "status": "requires_approval",
    }, parent


def reviewable_sensitivity_options(rows, allowed, seen):
    """Offer physically interpretable unexecuted parameter variants for review."""
    options = []
    completed = {
        row["step"]["id"] for row in rows if row["status"] == "completed"
    }
    for row in rows:
        if row["status"] != "completed":
            continue
        step = Step.model_validate(row["step"])
        if (
            step.tool != "building_terrain"
            or step.tool not in allowed
            or step.when is not None
        ):
            continue
        if (
            step.params["source_step"] not in completed
            or not set(step.depends_on) <= completed
        ):
            continue
        # Building counts/statistics reuse fixed footprints. Buffer radius
        # has a distinct, meaningful physical interpretation; varying it
        # tests sensitivity without rerunning extraction or changing criteria.
        base = step.params["buffer_m"]
        for value in sorted(
            {max(1.0, base / 2), min(100.0, base * 2)} - {base}
        ):
            variant = Step.model_validate(
                {
                    **step.model_dump(mode="json"),
                    "params": {**step.params, "buffer_m": value},
                }
            )
            if _signature(variant) in seen:
                continue
            options.append(
                {
                    "tool": variant.tool,
                    "params": variant.params,
                    "depends_on": variant.depends_on,
                    "evidence_step": step.id,
                    "purpose": "Assess sensitivity to the physical building-neighborhood buffer; reuse the same extracted footprints. Not independent accuracy.",
                }
            )
    return options[:8]


def prompt_data(project, parent_id, envelope):
    parent, document = _snapshot(project, parent_id)
    prior = parent["context"].get("revision_receipt", {})
    if prior.get("round", 0) >= MAX_ROUNDS:
        raise ValueError("Revision lineage round limit reached.")
    remaining_jobs = MAX_ADDITIONAL_JOBS - prior.get("cumulative_new_jobs", 0)
    remaining_passes = MAX_ADDITIONAL_MODEL_PASSES - prior.get(
        "cumulative_model_passes", 0
    )
    if remaining_jobs <= 0:
        raise ValueError("Revision lineage job budget exhausted.")
    old = Plan.model_validate(parent["plan"])
    available = capabilities(_supplied(parent["context"]))
    rows = []
    for step in old.steps:
        n = parent["steps"][step.id]
        row = {"step": step.model_dump(mode="json"), "status": n["status"]}
        if n["status"] == "completed":
            source_run, source_plan = _source(parent, n)
            row["metrics"] = _checkpoint(
                project,
                step,
                parent["context"],
                parent["steps"],
                source_run,
                source_plan,
            )["metrics"]
        elif n["status"] in ("failed", "blocked"):
            err = n.get("error", "")
            row["failure_class"] = (
                "scientific_verification"
                if err.startswith("Scientific verification:")
                else "dependency"
                if n["status"] == "blocked"
                else "execution_or_input_failure"
            )
        rows.append(row)
    from .research_protocol import typed_schema, tool_descriptions

    effective_passes = min(remaining_passes, envelope.max_model_passes)
    allowed = [
        t
        for t in envelope.allowed_tools
        if t != "building_extraction" or effective_passes > 0
    ]
    schema = typed_schema(
        Patch, allowed_tools=allowed or envelope.allowed_tools
    )
    fields = schema["properties"]
    fields["steps"][
        "minItems"
    ] = 0  # transport-level explicit abstention only; Patch itself stays strict
    fields["steps"]["maxItems"] = (
        min(remaining_jobs, envelope.max_new_jobs) if allowed else 0
    )
    completed_ids = [
        row["step"]["id"] for row in rows if row["status"] == "completed"
    ]
    evidence_ids = [
        row["step"]["id"]
        for row in rows
        if row["status"] in ("completed", "failed", "blocked")
    ]
    if completed_ids:
        fields["reuse"]["items"]["enum"] = completed_ids
    else:
        fields["reuse"]["maxItems"] = 0
    if evidence_ids:
        fields["evidence_steps"]["items"]["enum"] = evidence_ids
    data = {
        "original_question": parent["context"]["question"],
        "previous_steps": rows,
        "previous_computations": prior.get("historical_computations", []),
        "reviewable_sensitivity_options": reviewable_sensitivity_options(
            rows,
            allowed,
            set(prior.get("seen_computations", []))
            | {_signature(s) for s in old.steps},
        ),
        "previous_decisions": safe_decisions(document),
        "previous_optimization": safe_optimization(document),
        "available": available,
        "tools": tool_descriptions(allowed),
        "envelope": envelope.model_dump(mode="json"),
        "remaining_lineage_jobs": remaining_jobs,
        "remaining_lineage_model_passes": remaining_passes,
        "effective_new_job_limit": min(remaining_jobs, envelope.max_new_jobs),
        "effective_model_pass_limit": min(
            remaining_passes, envelope.max_model_passes
        ),
        "historical_step_ids": sorted(
            set(prior.get("historical_step_ids", []))
            | {s.id for s in old.steps}
        ),
        "seen_computations": sorted(
            set(prior.get("seen_computations", []))
            | {_signature(s) for s in old.steps}
        ),
        "original_reference_thresholds": prior.get("reference_thresholds")
        or sorted(
            {
                s.params["iou_threshold"]
                for s in old.steps
                if s.tool == "building_reference_validation"
            }
        ),
        "unavailable_tool_inputs": input_requirements(available),
        "patch_schema": schema,
    }
    return data, (parent, document)


def create(project, parent_id, envelope, patch, approved_hash, autonomous=True):
    proposal, parent = prepare(project, parent_id, envelope, patch)
    if proposal["plan_sha256"] != approved_hash:
        raise ValueError(
            "Revision or evidence changed; approve the current preview."
        )
    plan = Plan.model_validate(proposal["plan"])
    context = proposal["context"]
    uid = str(uuid4())
    now = _now()
    state = {
        s.id: {
            "status": "pending",
            "attempt": 1,
            "job_id": engine._job_id(uid, s.id, 1),
            "history": [],
        }
        for s in plan.steps
    }
    for step in plan.steps:
        checkpoint = context["revision_receipt"]["checkpoints"].get(step.id)
        if checkpoint:
            node = parent["steps"][step.id]
            state[step.id] = {
                **copy.deepcopy(node),
                "reused_checkpoint": checkpoint,
            }
    with _connect() as c:
        engine._schema(c)
        c.execute("BEGIN IMMEDIATE")
        current = engine._decode(engine._row(c, project, parent_id))
        if current != parent:
            raise ValueError("Parent changed before revision approval.")
        if c.execute(
            "SELECT 1 FROM research_revision_links WHERE parent_run_id=?",
            (parent_id,),
        ).fetchone():
            raise ValueError(
                "This parent already has an approved DAG revision."
            )
        if (
            c.execute(
                "SELECT COUNT(*) FROM research_runs WHERE project_id=? AND status NOT IN ('completed','failed','cancelled')",
                (project,),
            ).fetchone()[0]
            >= 8
        ):
            raise StorageError("Too many active research runs in this project.")
        c.execute(
            """INSERT INTO research_runs(id,project_id,plan,context,plan_sha256,state,status,created_at,updated_at)
                     VALUES(?,?,?,?,?,?,'ready',?,?)""",
            (
                uid,
                project,
                plan.model_dump_json(),
                json.dumps(context, allow_nan=False),
                approved_hash,
                json.dumps(state, allow_nan=False),
                now,
                now,
            ),
        )
        c.execute(
            "INSERT INTO research_revision_links(parent_run_id,child_run_id) VALUES(?,?)",
            (parent_id, uid),
        )
        if autonomous:
            c.execute(
                "INSERT INTO research_autonomous(run_id) VALUES(?)", (uid,)
            )
    return engine.get(project, uid)


def verify_run(project, record, plan):
    """Fail closed before submitting any new work or exporting a revision."""
    receipt = record["context"]["revision_receipt"]
    if not 1 <= receipt["round"] <= MAX_ROUNDS:
        raise ValueError("Invalid revision depth.")
    with _connect() as c:
        row = c.execute(
            "SELECT parent_run_id FROM research_revision_links WHERE child_run_id=?",
            (record["id"],),
        ).fetchone()
        if not row or row["parent_run_id"] != receipt["parent_run_id"]:
            raise ValueError("Missing revision lineage link.")
    parent = engine.get(project, receipt["parent_run_id"])
    if (
        parent["context"].get("revision_receipt", {}).get("round", 0)
        != receipt["round"] - 1
    ):
        raise ValueError("Invalid revision ancestry.")
    if (
        engine.report(project, parent["id"])["report_sha256"]
        != receipt["parent_report_sha256"]
    ):
        raise ValueError("Parent evidence changed after revision approval.")
    for step in plan.steps:
        node = record["steps"][step.id]
        checkpoint = receipt["checkpoints"].get(step.id)
        if checkpoint:
            if (
                node["status"] != "completed"
                or node.get("reused_checkpoint") != checkpoint
                or any(
                    node[k] != checkpoint[k]
                    for k in ("job_id", "output_sha256")
                )
            ):
                raise ValueError("Reused checkpoint identity changed.")
            _checkpoint(
                project,
                step,
                record["context"],
                record["steps"],
                checkpoint["run_id"],
                checkpoint["plan_sha256"],
            )
        else:
            if (
                node.get("reused_checkpoint")
                or node["attempt"] != 1
                or node["job_id"] != engine._job_id(record["id"], step.id, 1)
            ):
                raise ValueError("New revision job identity changed.")
            if node["status"] == "completed":
                _checkpoint(
                    project,
                    step,
                    record["context"],
                    record["steps"],
                    record["id"],
                    record["plan_sha256"],
                )


# Only fixed server-authored diagnostics are sent back to a provider.
_SAFE_REPAIR_REASONS = (
    "Revision exceeds approved new-job budget.",
    "Revision lineage job budget exhausted.",
    "Revision must cite existing completed, failed or blocked steps.",
    "Duplicate checkpoint.",
    "Only verified completed steps can be reused.",
    "New steps must have fresh identities across the revision lineage.",
    "Revision tool not allowed by the operator.",
    "Revision repeats a previously planned computation; reuse completed evidence or change parameters.",
    "Revision changes the original reference IoU standard.",
    "Revision exceeds authorized model-pass budget.",
    "Unknown or self dependency.",
    "Cyclic research plan.",
    "Duplicate step ID.",
    "Duplicate dependency.",
    "Statistics requires the matching upstream result.",
    "Conditional gate must reference a verified metric of a direct dependency.",
    "Soil L applies only to SAVI.",
)


def safe_repair_reason(error):
    message = str(error)
    for known in _SAFE_REPAIR_REASONS:
        if message == known or message == "Value error, " + known:
            return known
    return "Check the evidence, frozen inputs, dependency graph, allowed tools, unique identities and remaining budgets."


def bind_referenced_checkpoints(raw, data):
    """Reuse only actual completed checkpoints referenced by new operations."""
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        return raw
    from copy import deepcopy

    result = deepcopy(raw)
    reuse = result.get("reuse", [])
    if not isinstance(reuse, list) or not all(
        isinstance(s, str) for s in reuse
    ):
        return raw
    completed = {
        row["step"]["id"]
        for row in data["previous_steps"]
        if row["status"] == "completed"
    }
    for step in result["steps"]:
        if not isinstance(step, dict):
            continue
        deps = step.get("depends_on", [])
        if not isinstance(deps, list):
            continue
        for dep in deps:
            if isinstance(dep, str) and dep in completed and dep not in reuse:
                reuse.append(dep)
    result["reuse"] = reuse
    return result


def reuse_identical_completed_steps(raw, data):
    """Translate repeated completed nodes into actual checkpoint references.

    Only exact tool/parameters/dependencies and condition identity qualifies.
    A patch containing no fresh computation is left invalid for explicit
    model repair or abstention; it is not turned into a successful revision.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        return raw, []
    try:
        patch = Patch.model_validate(raw)
        completed = [
            Step.model_validate(row["step"])
            for row in data["previous_steps"]
            if row["status"] == "completed"
        ]
    except (ValueError, KeyError, TypeError):
        return raw, []
    old_ids = set(data.get("historical_step_ids", [])) | {
        row["step"]["id"] for row in data["previous_steps"]
    }
    if len({s.id for s in patch.steps}) != len(patch.steps) or any(
        s.id in old_ids for s in patch.steps
    ):
        return raw, []
    aliases = {}
    pending = {s.id: s for s in patch.steps}
    fresh = []
    reuse = list(patch.reuse)

    def remap(step):
        doc = step.model_dump(mode="json")
        doc["depends_on"] = [aliases.get(d, d) for d in doc["depends_on"]]
        for key in ("source_step", "comparison_step"):
            if key in doc["params"]:
                doc["params"][key] = aliases.get(
                    doc["params"][key], doc["params"][key]
                )
        if doc["when"]:
            doc["when"]["source_step"] = aliases.get(
                doc["when"]["source_step"], doc["when"]["source_step"]
            )
        doc["depends_on"] = list(dict.fromkeys(doc["depends_on"]))
        return Step.model_validate(doc)

    while pending:
        ready = [
            s for s in pending.values() if not set(s.depends_on) & set(pending)
        ]
        if not ready:
            return raw, []
        for step in ready:
            try:
                current = remap(step)
            except (ValueError, TypeError):
                return raw, []
            matches = [
                s
                for s in completed
                if s.tool == current.tool
                and s.params == current.params
                and set(s.depends_on) == set(current.depends_on)
                and s.when == current.when
            ]
            if len(matches) == 1:
                aliases[current.id] = matches[0].id
                if matches[0].id not in reuse:
                    reuse.append(matches[0].id)
            else:
                fresh.append(current.model_dump(mode="json"))
            del pending[step.id]
    if not aliases or not fresh:
        return raw, []
    return {**raw, "steps": fresh, "reuse": reuse}, [
        {"proposed_id": k, "checkpoint_id": v} for k, v in aliases.items()
    ]


def reviewed_novel_variants(data):
    """Bounded fallback proposals from completed evidence, not model invention.

    Only existing scientifically interpretable variants within the approved
    envelope qualify. The caller must run the ordinary prepare/verify/create
    pipeline; absence of a valid variant is a failure, not a successful stop.
    """
    completed = {
        r["step"]["id"]: Step.model_validate(r["step"])
        for r in data["previous_steps"]
        if r["status"] == "completed"
    }
    seen = set(data.get("seen_computations", [])) | {
        _signature(s) for s in completed.values()
    }
    used = set(data.get("historical_step_ids", [])) | set(completed)
    allowed = set(data["envelope"]["allowed_tools"])
    if data["effective_new_job_limit"] < 1:
        return []
    proposals = []
    for option in data.get("reviewable_sensitivity_options", []):
        original = completed.get(option["evidence_step"])
        if (
            original is None
            or original.tool != option["tool"]
            or original.tool not in allowed
            or original.when is not None
        ):
            continue
        if not set(option["depends_on"]) <= set(completed):
            continue
        # Re-derive allowed physical variants from the actual completed nodes.
        valid = reviewable_sensitivity_options(
            data["previous_steps"], allowed, seen
        )
        if option not in valid:
            continue
        sid = (
            "sensitivity_"
            + canonical_hash({"step": original.id, "params": option["params"]})[
                :16
            ]
        )
        if sid in used:
            continue
        step = Step.model_validate(
            {
                "id": sid,
                "tool": option["tool"],
                "params": option["params"],
                "depends_on": option["depends_on"],
            }
        )
        if _signature(step) in seen:
            continue
        proposals.append(
            Patch(
                title="Evidence-based parameter sensitivity",
                reason=option["purpose"],
                evidence_steps=[original.id],
                reuse=list(dict.fromkeys(option["depends_on"])),
                steps=[step],
            )
        )
    return proposals[:8]
