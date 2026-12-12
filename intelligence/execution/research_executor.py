"""Durable, project-scoped DAG orchestration over the existing GIS job queue.
Advance is idempotent and may be driven by the service or an explicit client. Workers execute real scientific jobs;
the orchestrator never occupies a worker waiting for another worker.
"""

import json
import time
from uuid import UUID, uuid4, uuid5
from storage.database import _connect, _required_project, _now, StorageError
from orchestration.reproducibility import canonical_hash
from .research_plan import Plan, freeze_context, seal
from .research_tools import payload_for, verify_result

TERMINAL = {"completed", "failed", "cancelled"}
ACTIVE = {"queued", "running"}
JOB_TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
MAX_PARALLEL = 2
MAX_ATTEMPTS = 3
LEASE_SECONDS = 120.0


def _schema(c):
    c.execute(
        """CREATE TABLE IF NOT EXISTS research_runs(
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        plan TEXT NOT NULL, context TEXT NOT NULL, plan_sha256 TEXT NOT NULL,
        state TEXT NOT NULL, status TEXT NOT NULL, cancel_requested INTEGER NOT NULL DEFAULT 0,
        owner TEXT, expires REAL NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"""
    )
    c.execute(
        "CREATE INDEX IF NOT EXISTS research_runs_project ON research_runs(project_id,created_at)"
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS research_revision_links(
        parent_run_id TEXT PRIMARY KEY REFERENCES research_runs(id) ON DELETE CASCADE,
        child_run_id TEXT NOT NULL UNIQUE REFERENCES research_runs(id) ON DELETE CASCADE)"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS research_holdout_claims(
        parent_run_id TEXT PRIMARY KEY REFERENCES research_runs(id) ON DELETE CASCADE,
        holdout_run_id TEXT NOT NULL UNIQUE REFERENCES research_runs(id) ON DELETE CASCADE)"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS research_autonomous(
        run_id TEXT PRIMARY KEY REFERENCES research_runs(id) ON DELETE CASCADE)"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS research_approval_requests(
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        request_id TEXT NOT NULL, request_sha256 TEXT NOT NULL,
        run_id TEXT NOT NULL UNIQUE REFERENCES research_runs(id) ON DELETE CASCADE,
        PRIMARY KEY(project_id,request_id))"""
    )


def _row(c, project, run):
    _required_project(c, project)
    _schema(c)
    row = c.execute(
        "SELECT r.*,EXISTS(SELECT 1 FROM research_autonomous a WHERE a.run_id=r.id) AS autonomous FROM research_runs r WHERE project_id=? AND id=?",
        (project, run),
    ).fetchone()
    if row is None:
        raise StorageError("Research run not found.")
    return row


def _decode(row):
    result = {
        k: row[k]
        for k in (
            "id",
            "project_id",
            "plan_sha256",
            "status",
            "created_at",
            "updated_at",
        )
    }
    result.update(
        plan=json.loads(row["plan"]),
        context=json.loads(row["context"]),
        steps=json.loads(row["state"]),
        cancel_requested=bool(row["cancel_requested"]),
        autonomous=bool(row["autonomous"]),
    )
    result["progress"] = sum(
        s["status"]
        in ("completed", "failed", "blocked", "cancelled", "not_applicable")
        for s in result["steps"].values()
    ) / len(result["steps"])
    return result


def _job_id(run, step, attempt):
    return str(uuid5(UUID(run), step + ":" + str(attempt)))


def _approval_replay(c, project, request_id, digest):
    if request_id is None:
        return None
    row = c.execute(
        "SELECT request_sha256,run_id FROM research_approval_requests WHERE project_id=? AND request_id=?",
        (project, request_id),
    ).fetchone()
    if row is None:
        return None
    if row["request_sha256"] != digest:
        raise ValueError(
            "Approval request ID was already used with different inputs."
        )
    return _decode(_row(c, project, row["run_id"]))


def create(
    project,
    plan,
    supplied,
    approved_hash,
    question,
    autonomous=False,
    parent_run_id=None,
    request_id=None,
):
    request_digest = canonical_hash(
        {
            "plan": plan.model_dump(mode="json"),
            "context": supplied.model_dump(mode="json"),
            "approved_hash": approved_hash,
            "question": question,
            "autonomous": autonomous,
            "parent": parent_run_id,
        }
    )
    if request_id is not None:
        request_id = str(UUID(request_id))
        with _connect() as c:
            _required_project(c, project)
            _schema(c)
            existing = _approval_replay(c, project, request_id, request_digest)
            if existing is not None:
                return existing
    context = freeze_context(project, supplied, plan)
    context["question"] = question
    if parent_run_id:
        from .research_intelligence import prior_evidence, parent_receipt

        parent = prior_evidence(project, parent_run_id)
        if parent["plan"].get("holdout"):
            raise ValueError(
                "Holdout results cannot be used as an automatic planning parent."
            )
        context["parent_research"] = parent_receipt(parent)
        if plan.holdout:
            from .research_holdout import prepare_receipt

            context["holdout_receipt"] = prepare_receipt(
                project, parent, supplied, context, plan
            )
    elif plan.holdout:
        raise ValueError("Holdout requires its completed calibration parent.")
    digest = seal(project, plan, context)
    if approved_hash != digest:
        raise ValueError(
            "Plan or data changed; preview and approve the current plan again."
        )
    uid = str(uuid4())
    state = {
        s.id: {
            "status": "pending",
            "attempt": 1,
            "job_id": _job_id(uid, s.id, 1),
            "history": [],
        }
        for s in plan.steps
    }
    now = _now()
    with _connect() as c:
        _required_project(c, project)
        _schema(c)
        c.execute("BEGIN IMMEDIATE")
        existing = _approval_replay(c, project, request_id, request_digest)
        if existing is not None:
            return existing
        if (
            c.execute(
                "SELECT COUNT(*) FROM research_runs WHERE project_id=? AND status NOT IN ('completed','failed','cancelled')",
                (project,),
            ).fetchone()[0]
            >= 8
        ):
            raise StorageError("Too many active research runs in this project.")
        if (
            plan.holdout
            and c.execute(
                "SELECT 1 FROM research_holdout_claims WHERE parent_run_id=?",
                (parent_run_id,),
            ).fetchone()
        ):
            raise ValueError(
                "This calibration parent already has an approved holdout run."
            )
        c.execute(
            """INSERT INTO research_runs(id,project_id,plan,context,plan_sha256,state,status,created_at,updated_at)
                  VALUES(?,?,?,?,?,?,'ready',?,?)""",
            (
                uid,
                project,
                plan.model_dump_json(),
                json.dumps(context, allow_nan=False),
                digest,
                json.dumps(state),
                now,
                now,
            ),
        )
        if plan.holdout:
            c.execute(
                "INSERT INTO research_holdout_claims(parent_run_id,holdout_run_id) VALUES(?,?)",
                (parent_run_id, uid),
            )
        if autonomous:
            c.execute(
                "INSERT INTO research_autonomous(run_id) VALUES(?)", (uid,)
            )
        if request_id is not None:
            c.execute(
                "INSERT INTO research_approval_requests VALUES(?,?,?,?)",
                (project, request_id, request_digest, uid),
            )
    return get(project, uid)


def get(project, run):
    with _connect() as c:
        return _decode(_row(c, project, run))


def list_runs(project):
    with _connect() as c:
        _required_project(c, project)
        _schema(c)
        rows = c.execute(
            """SELECT id,status,plan_sha256,created_at,updated_at FROM research_runs
                         WHERE project_id=? ORDER BY created_at DESC,id LIMIT 50""",
            (project,),
        ).fetchall()
        return [dict(r) for r in rows]


def _claim(project, run):
    owner = str(uuid4())
    with _connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row = _row(c, project, run)
        if row["status"] in TERMINAL or (
            row["owner"] and row["expires"] > time.time()
        ):
            return None, _decode(row)
        c.execute(
            "UPDATE research_runs SET owner=?,expires=? WHERE id=? AND project_id=?",
            (owner, time.time() + LEASE_SECONDS, run, project),
        )
        return owner, _decode(row)


def _guard(c, project, run, owner):
    row = c.execute(
        "SELECT owner,expires,cancel_requested FROM research_runs WHERE id=? AND project_id=?",
        (run, project),
    ).fetchone()
    if (
        row is None
        or row["owner"] != owner
        or row["expires"] <= time.time()
        or row["cancel_requested"]
    ):
        raise StorageError("Research execution lease lost or cancelled.")


def _renew(project, run, owner):
    with _connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row = _row(c, project, run)
        if row["owner"] != owner or row["expires"] <= time.time():
            raise StorageError("Research execution lease expired.")
        c.execute(
            "UPDATE research_runs SET expires=? WHERE id=? AND owner=?",
            (time.time() + LEASE_SECONDS, run, owner),
        )
        return bool(row["cancel_requested"])


def _publish(project, run, owner, state, status):
    with _connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row = _row(c, project, run)
        if row["owner"] != owner or row["expires"] <= time.time():
            raise StorageError(
                "Research execution lease expired before publication."
            )
        # A concurrent cancel wins; child submission is also guarded atomically.
        if row["cancel_requested"]:
            status = (
                "cancelling"
                if any(
                    s["status"] in ACTIVE or s["status"] == "pending"
                    for s in state.values()
                )
                else "cancelled"
            )
        c.execute(
            """UPDATE research_runs SET state=?,status=?,updated_at=?,expires=?
                     WHERE id=? AND owner=?""",
            (
                json.dumps(state, allow_nan=False),
                status,
                _now(),
                time.time() + LEASE_SECONDS,
                run,
                owner,
            ),
        )


def _release(project, run, owner):
    with _connect() as c:
        c.execute(
            "UPDATE research_runs SET owner=NULL,expires=0 WHERE id=? AND project_id=? AND owner=?",
            (run, project, owner),
        )


def _read_child(project, job_id):
    from orchestration.queue import get_job

    try:
        return get_job(project, job_id)
    except StorageError as error:
        if str(error) == "Job not found.":
            return None
        raise


def _finish(step, context, node, job):
    if job["status"] == "completed":
        try:
            node.update(verify_result(step, context, job))
            node["status"] = "completed"
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            node.update(
                status="failed",
                error="Scientific verification: " + str(error)[:300],
            )
    elif job["status"] in JOB_TERMINAL:
        node.update(
            status="failed", error=str(job.get("error") or job["status"])[:300]
        )
    else:
        node["status"] = job["status"]
        node["progress"] = job.get("progress", 0)


def _verified_checkpoint(project, step, context, node):
    job = _read_child(project, node["job_id"])
    if (
        not job
        or job["status"] != "completed"
        or canonical_hash(job["result"]) != node["output_sha256"]
    ):
        raise ValueError("Completed checkpoint evidence is missing or changed.")
    verified = verify_result(step, context, job)
    if any(
        verified[k] != node[k]
        for k in ("metrics", "output_sha256", "limitations")
    ):
        raise ValueError("Completed checkpoint metrics or limitations changed.")
    return verified


def condition_receipt(project, step, state):
    """Evaluate only a verified and still intact direct dependency."""
    import operator
    from math import isfinite

    gate = step.when
    upstream = state[gate.source_step]
    job = _read_child(project, upstream["job_id"])
    if (
        not job
        or job["status"] != "completed"
        or canonical_hash(job["result"]) != upstream["output_sha256"]
    ):
        raise ValueError("Conditional evidence missing or changed.")
    value = upstream["metrics"].get(gate.metric)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        raise ValueError(
            "Conditional metric is unavailable; cannot infer a branch."
        )
    decision = {
        "lt": operator.lt,
        "le": operator.le,
        "gt": operator.gt,
        "ge": operator.ge,
        "eq": operator.eq,
        "ne": operator.ne,
    }[gate.operator](value, gate.threshold)
    return {
        **gate.model_dump(),
        "observed": value,
        "decision": decision,
        "source_output_sha256": upstream["output_sha256"],
    }


def _optimization_sections(project, plan, context, state):
    """Resolve every completed trial against actual extraction and validation jobs."""
    from .research_optimization import pairs
    from .research_statistics import validate_cohort

    by_id = {s.id: s for s in plan.steps}
    sections = {}
    for sid, extract in pairs(plan).items():
        node = state[sid]
        if node["status"] != "completed":
            continue
        job = _read_child(project, node["job_id"])
        parent = _read_child(project, state[extract.id]["job_id"])
        if (
            not job
            or not parent
            or job["status"] != "completed"
            or parent["status"] != "completed"
            or canonical_hash(job["result"]) != node["output_sha256"]
            or canonical_hash(parent["result"])
            != state[extract.id]["output_sha256"]
        ):
            raise ValueError(
                "Optimization trial evidence is missing or changed."
            )
        verified = verify_result(by_id[sid], context, job)
        verify_result(extract, context, parent)
        evidence = job["result"]["comparison_evidence"]
        validate_cohort(
            evidence, verified["metrics"], by_id[sid].params["iou_threshold"]
        )
        if (
            verified["metrics"] != node["metrics"]
            or job["result"]["source_job_id"] != parent["id"]
            or job["result"]["source_output_sha256"]
            != state[extract.id]["output_sha256"]
            or evidence["support"] != parent["result"].get("evaluation_support")
            or evidence["source_sha256"]
            != parent["result"].get("provenance", {}).get("source_sha256")
        ):
            raise ValueError(
                "Optimization trial receipt does not match verified scientific evidence."
            )
        sections[sid] = {
            "step": sid,
            "status": "completed",
            **verified,
            "comparison_evidence": evidence,
        }
    return sections


def advance(project, run):
    from orchestration.queue import queue_job, cancel_job, _ensure
    from orchestration.leases import recover_expired

    _ensure()
    with _connect() as c:
        c.execute("BEGIN IMMEDIATE")
        recover_expired(c)
    owner, record = _claim(project, run)
    if owner is None:
        return record
    state = record["steps"]
    context = record["context"]
    try:
        if (
            canonical_hash(
                {
                    "schema": "geofathom-research-plan-1",
                    "project_id": project,
                    "plan": record["plan"],
                    "context": context,
                }
            )
            != record["plan_sha256"]
        ):
            raise StorageError(
                "Research plan or frozen inputs differ from the approved identity."
            )
        plan = Plan.model_validate(record["plan"])
        cancelling = _renew(project, run, owner)
        # Reconcile persisted child IDs even if the caller crashed after enqueue
        # and before recording the status. A child is never submitted twice.
        for step in plan.steps:
            node = state[step.id]
            if node["status"] not in ("pending", "queued", "running"):
                continue
            job = _read_child(project, node["job_id"])
            if cancelling:
                if job and job["status"] in ACTIVE:
                    job = cancel_job(project, job["id"])
                if job and job["status"] in ACTIVE:
                    node["status"] = job["status"]
                else:
                    node["status"] = "cancelled"
                continue
            if job:
                _finish(step, context, node, job)
            elif node["status"] in ACTIVE:
                node.update(
                    status="failed",
                    error="Previously submitted job is no longer available.",
                )
        if context.get("revision_receipt") and not cancelling:
            from .research_revision import verify_run

            try:
                verify_run(project, {**record, "steps": state}, plan)
            except (
                StorageError,
                ValueError,
                KeyError,
                TypeError,
                OverflowError,
            ):
                # Never run new work on invalid historical evidence. Cancel
                # only jobs owned by this revision, never imported checkpoints.
                for sid, node in state.items():
                    if sid in context["revision_receipt"]["checkpoints"]:
                        continue
                    if node["status"] in ("pending", "queued", "running"):
                        child = _read_child(project, _job_id(run, sid, 1))
                        if child and child["status"] in ACTIVE:
                            child = cancel_job(project, child["id"])
                        if child and child["status"] in ACTIVE:
                            node["status"] = child["status"]
                        else:
                            node.update(
                                status="failed",
                                error="Revision evidence failed revalidation.",
                            )
                status = (
                    "running"
                    if any(n["status"] in ACTIVE for n in state.values())
                    else "failed"
                )
                _publish(project, run, owner, state, status)
                return get(project, run)
        if not cancelling:
            # Revalidate completed direct prerequisites before launching work.
            by_id = {step.id: step for step in plan.steps}
            required = {
                dep
                for step in plan.steps
                if state[step.id]["status"] == "pending"
                for dep in step.depends_on
                if state[dep]["status"] == "completed"
            }
            for dep in sorted(required):
                try:
                    _verified_checkpoint(
                        project, by_id[dep], context, state[dep]
                    )
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    OverflowError,
                ) as error:
                    state[dep].update(
                        status="failed",
                        error="Checkpoint verification: " + str(error)[:240],
                    )
            # Fixed point for dependent failures, independent branches may proceed.
            changed = True
            while changed:
                changed = False
                for step in plan.steps:
                    node = state[step.id]
                    if node["status"] == "pending" and any(
                        state[d]["status"] in ("failed", "blocked", "cancelled")
                        for d in step.depends_on
                    ):
                        node.update(
                            status="blocked",
                            error="A prerequisite did not pass verification.",
                        )
                        changed = True
                    elif node["status"] == "pending" and any(
                        state[d]["status"] == "not_applicable"
                        for d in step.depends_on
                    ):
                        node.update(
                            status="not_applicable",
                            reason="An approved prerequisite branch was not applicable.",
                        )
                        changed = True
            allowed = None
            if plan.optimization:
                from . import research_optimization as optimization

                try:
                    sections = _optimization_sections(
                        project, plan, context, state
                    )
                    costs = optimization.model_pass_costs(plan, context)
                    choice = optimization.decision(plan, state, sections, costs)
                except (
                    StorageError,
                    ValueError,
                    KeyError,
                    TypeError,
                    OverflowError,
                ) as error:
                    # Never schedule more work from stale or inconsistent evidence.
                    for node in state.values():
                        if node["status"] == "pending":
                            node.update(
                                status="blocked",
                                error="Optimization evidence: "
                                + str(error)[:240],
                            )
                    choice = {
                        "status": "stopped",
                        "stop_reason": "invalid_evidence",
                    }
                    # A failed verification must not become a successful run even
                    # if all candidate slots already finished.
                    if not any(
                        n["status"] in ("failed", "blocked")
                        for n in state.values()
                    ):
                        last = next(
                            (
                                n
                                for n in reversed(list(state.values()))
                                if n["status"] == "completed"
                            ),
                            None,
                        )
                        if last is not None:
                            last.update(
                                status="failed",
                                error="Optimization evidence failed revalidation.",
                            )
                if choice["status"] == "stopped":
                    optimization.stop_pending(state, choice["stop_reason"])
                    allowed = set()
                else:
                    sid = choice["next_validation"]
                    allowed = {sid, optimization.pairs(plan)[sid].id}
                    if optimization.reserve(plan, state, choice):
                        # Durable reservation BEFORE queue submission. On a crash the
                        # same pair and deterministic child ID are reconciled.
                        _publish(project, run, owner, state, "running")
            capacity = MAX_PARALLEL - sum(
                n["status"] in ACTIVE for n in state.values()
            )
            for step in plan.steps:
                if allowed is not None and step.id not in allowed:
                    continue
                node = state[step.id]
                if capacity <= 0:
                    break
                if node["status"] != "pending" or not all(
                    state[d]["status"] == "completed" for d in step.depends_on
                ):
                    continue
                if _renew(project, run, owner):
                    break
                try:
                    if step.when:
                        decision = condition_receipt(project, step, state)
                        node["condition"] = decision
                        if not decision["decision"]:
                            node.update(
                                status="not_applicable",
                                reason="Approved condition evaluated false.",
                            )
                            continue
                    kind, payload = payload_for(step, context, state)
                    job = queue_job(
                        project,
                        kind,
                        payload,
                        job_id=node["job_id"],
                        guard=lambda c: _guard(c, project, run, owner),
                        research_receipt={
                            "run_id": run,
                            "step_id": step.id,
                            "plan_sha256": record["plan_sha256"],
                            "software": context["software"],
                        },
                    )
                    _finish(step, context, node, job)
                    capacity -= 1
                except (StorageError, ValueError, TypeError, KeyError) as error:
                    if _renew(project, run, owner):
                        break
                    # Queue congestion is backpressure, not a scientific failure.
                    if str(error) == "Local background job queue is full.":
                        break
                    node.update(status="failed", error=str(error)[:300])
        status = "running"
        if all(
            n["status"] in ("completed", "not_applicable")
            for n in state.values()
        ):
            status = "completed"
        elif all(
            n["status"] not in ("pending", "queued", "running")
            for n in state.values()
        ):
            status = "cancelled" if cancelling else "failed"
        _publish(project, run, owner, state, status)
    finally:
        _release(project, run, owner)
    if status == "completed":
        from .research_publication import automatically

        automatically(project, run, record["plan"])
    return get(project, run)


def cancel(project, run):
    with _connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row = _row(c, project, run)
        if row["status"] not in TERMINAL:
            c.execute(
                "UPDATE research_runs SET cancel_requested=1,status='cancelling',updated_at=? WHERE id=? AND project_id=?",
                (_now(), run, project),
            )
    return advance(project, run)


def retry(project, run):
    """Explicit retry, with stable successful checkpoints and bounded attempts."""
    record = get(project, run)
    if record["status"] != "failed":
        raise ValueError("Only terminal failed research runs may be retried.")
    plan = Plan.model_validate(record["plan"])
    if seal(project, plan, record["context"]) != record["plan_sha256"]:
        raise ValueError("Frozen plan identity changed.")
    for step in plan.steps:
        if record["steps"][step.id]["status"] == "completed":
            _verified_checkpoint(
                project, step, record["context"], record["steps"][step.id]
            )
    with _connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row = _row(c, project, run)
        if row["status"] != "failed" or (
            row["owner"] and row["expires"] > time.time()
        ):
            raise ValueError(
                "Only terminal failed research runs may be retried."
            )
        if (
            json.loads(row["context"]).get("revision_receipt")
            or c.execute(
                "SELECT 1 FROM research_revision_links WHERE parent_run_id=?",
                (run,),
            ).fetchone()
        ):
            raise ValueError(
                "Revision lineage checkpoints are immutable; retry is not permitted."
            )
        if json.loads(row["plan"]).get("holdout"):
            raise ValueError(
                "Holdout is a one-shot evaluation; retry is not permitted."
            )
        if json.loads(row["plan"]).get("optimization"):
            raise ValueError(
                "Optimization trials have a fixed budget; approve a new campaign instead of retrying."
            )
        state = json.loads(row["state"])
        if (
            state != record["steps"]
            or row["plan_sha256"] != record["plan_sha256"]
        ):
            raise ValueError(
                "Research state changed during retry verification."
            )
        if (
            c.execute(
                "SELECT COUNT(*) FROM research_runs WHERE project_id=? AND status NOT IN ('completed','failed','cancelled')",
                (project,),
            ).fetchone()[0]
            >= 8
        ):
            raise StorageError("Too many active research runs in this project.")
        for step, node in state.items():
            if node["status"] in ("failed", "blocked"):
                if node["attempt"] >= MAX_ATTEMPTS:
                    raise ValueError("Research retry limit reached.")
                history = node["history"] + [
                    {k: v for k, v in node.items() if k != "history"}
                ]
                attempt = node["attempt"] + 1
                state[step] = {
                    "status": "pending",
                    "attempt": attempt,
                    "job_id": _job_id(run, step, attempt),
                    "history": history,
                }
        c.execute(
            "UPDATE research_runs SET state=?,status='ready',owner=NULL,expires=0,updated_at=? WHERE id=? AND project_id=?",
            (json.dumps(state), _now(), run, project),
        )
    return get(project, run)


def report(project, run):
    """Facts are assembled from validated outputs, never synthesized by a model."""
    record = get(project, run)
    if (
        canonical_hash(
            {
                "schema": "geofathom-research-plan-1",
                "project_id": project,
                "plan": record["plan"],
                "context": record["context"],
            }
        )
        != record["plan_sha256"]
    ):
        raise StorageError(
            "Research plan or frozen inputs differ from the approved identity."
        )
    if record["context"].get("revision_receipt"):
        from .research_revision import verify_run

        try:
            verify_run(project, record, Plan.model_validate(record["plan"]))
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise StorageError(
                "Revision report failed evidence verification."
            ) from error
    sections = []
    for step in record["plan"]["steps"]:
        node = record["steps"][step["id"]]
        section = {
            "step": step["id"],
            "tool": step["tool"],
            "status": node["status"],
        }
        if node.get("reused_checkpoint"):
            section["reused_checkpoint"] = node["reused_checkpoint"]
        if node.get("optimization_trial"):
            section["optimization_trial"] = node["optimization_trial"]
        if node.get("condition"):
            section["condition"] = node["condition"]
        if node.get("reason"):
            section["reason"] = node["reason"]
        if node["status"] == "completed":
            job = _read_child(project, node["job_id"])
            if (
                not job
                or job["status"] != "completed"
                or canonical_hash(job["result"]) != node["output_sha256"]
            ):
                raise StorageError(
                    "Recorded scientific result missing or altered; cannot issue report."
                )
            # Recompute metrics for decision-bearing plans from the actual output.
            # Preserve legacy report serialization for historical parent hashes.
            if (
                record["plan"].get("hypotheses")
                or record["plan"].get("model_selection")
                or record["plan"].get("optimization")
                or record["plan"].get("holdout")
                or record["plan"].get("figures")
                or record["plan"].get("figure_policy") == "all_steps"
            ):
                from .research_plan import Step

                try:
                    verified = verify_result(
                        Step.model_validate(step), record["context"], job
                    )
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    OverflowError,
                ) as error:
                    raise StorageError(
                        "Scientific evidence failed revalidation."
                    ) from error
                if verified["metrics"] != node["metrics"]:
                    raise StorageError(
                        "Recorded scientific metrics differ from verified job output."
                    )
            section.update(
                {
                    k: node[k]
                    for k in (
                        "metrics",
                        "limitations",
                        "verification",
                        "accuracy_validation",
                        "output_sha256",
                        "artifacts",
                    )
                }
            )
            if (
                record["plan"].get("holdout")
                or (
                    record["plan"].get("optimization")
                    or record["plan"].get("model_selection")
                    or {}
                ).get("protocol")
                == "paired_reference_v1"
            ) and step["tool"] == "building_reference_validation":
                from .research_statistics import validate_cohort

                cohort = job["result"].get("comparison_evidence")
                if cohort is not None:
                    try:
                        validate_cohort(
                            cohort,
                            node["metrics"],
                            step["params"]["iou_threshold"],
                        )
                    except (ValueError, TypeError, KeyError) as error:
                        raise StorageError(
                            "Paired reference evidence failed revalidation."
                        ) from error
                    if (
                        record["plan"].get("holdout")
                        and job["result"]["source_job_id"]
                        != record["steps"]["extract"]["job_id"]
                    ):
                        raise StorageError(
                            "Holdout validation is not bound to its locked extraction job."
                        )
                    upstream = _read_child(
                        project, job["result"]["source_job_id"]
                    )
                    if (
                        not upstream
                        or upstream["status"] != "completed"
                        or canonical_hash(upstream["result"])
                        != job["result"]["source_output_sha256"]
                        or cohort["support"]
                        != upstream["result"].get("evaluation_support")
                        or cohort["source_sha256"]
                        != upstream["result"]
                        .get("provenance", {})
                        .get("source_sha256")
                    ):
                        raise StorageError(
                            "Paired comparison source support differs from its extraction evidence."
                        )
                    section["comparison_evidence"] = cohort
            section["evidence"] = {
                "project_id": project,
                "job_id": node["job_id"],
                "kind": job["kind"],
                "parameters": job["payload"],
                "created_at": job["created_at"],
                "completed_at": job["updated_at"],
                "source_provenance": job["result"].get("provenance"),
                "execution_receipt": job["result"].get("research_execution"),
                "artifact_manifest": job["result"].get("artifacts", {}),
            }
        elif node.get("error"):
            section["error"] = node["error"]
        sections.append(section)
    document = {
        "schema": "geofathom-research-report-1",
        "run_id": run,
        "project_id": project,
        "status": record["status"],
        "plan_sha256": record["plan_sha256"],
        "title": record["plan"]["title"],
        "plan": record["plan"],
        "context": record["context"],
        "sections": sections,
        "qualification": "Engineering contract checks do not establish independent scientific accuracy.",
        "complete": record["status"] == "completed",
    }
    from .research_decisions import evaluate_decisions

    if record["plan"].get("hypotheses") or record["plan"].get(
        "model_selection"
    ):
        document["decisions"] = evaluate_decisions(record["plan"], sections)
    if record["plan"].get("optimization"):
        from .research_optimization import decision, model_pass_costs

        plan = Plan.model_validate(record["plan"])
        # Recheck dependency identity, not just the cached validation summary.
        try:
            verified_sections = _optimization_sections(
                project, plan, record["context"], record["steps"]
            )
            costs = model_pass_costs(plan, record["context"])
            document["optimization"] = decision(
                plan, record["steps"], verified_sections, costs
            )
            # Queue-to-completion duration is observable wall-clock latency,
            # not worker-only execution or GPU time. Use terminal child timestamps.
            from datetime import datetime

            elapsed = 0.0
            for trial in document["optimization"]["trials"]:
                timing = {}
                for role in ("extraction", "validation"):
                    node = record["steps"][trial[role]]
                    child = _read_child(project, node["job_id"])
                    if child and child["status"] in JOB_TERMINAL:
                        seconds = (
                            datetime.fromisoformat(child["updated_at"])
                            - datetime.fromisoformat(child["created_at"])
                        ).total_seconds()
                        if seconds < 0:
                            raise ValueError("Invalid terminal job timing.")
                        timing[role] = seconds
                        elapsed += seconds
                trial["queue_to_terminal_seconds"] = timing
            document["optimization"]["observed_job_latency_seconds"] = elapsed
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise StorageError(
                "Optimization report failed evidence verification."
            ) from error
        document["optimization"][
            "qualification"
        ] = "Adaptive search on the same calibration reference; not independent validation. Trial and model-pass budgets count reserved work; observed latency includes queue time and is not GPU execution time. No automatic promotion."
    if record["plan"].get("holdout"):
        from .research_holdout import evaluate_holdout

        receipt = record["context"]["holdout_receipt"]
        parent = get(project, receipt["parent_run_id"])
        if parent["plan"].get("holdout") or not parent["plan"].get(
            "optimization"
        ):
            raise StorageError("Holdout parent is not a calibration run.")
        if (
            report(project, parent["id"])["report_sha256"]
            != receipt["parent_report_sha256"]
        ):
            raise StorageError(
                "Calibration evidence changed after holdout approval."
            )
        document["holdout_validation"] = evaluate_holdout(
            receipt, sections, record["status"]
        )
    if record["context"].get("revision_receipt"):
        receipt = record["context"]["revision_receipt"]
        document["revision"] = {
            **receipt,
            "reused_steps": list(receipt["checkpoints"]),
            "executed_new_steps": [
                s["step"]
                for s in sections
                if s["status"] == "completed" and not s.get("reused_checkpoint")
            ],
        }
    document["report_sha256"] = canonical_hash(document)
    return document


def advance_autonomous(limit=8):
    """Fair, bounded scheduler tick; existing run leases arbitrate multiple services."""
    import logging

    with _connect() as c:
        # Do not acquire a write lock on every idle scheduler tick.
        if not c.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_autonomous'"
        ).fetchone():
            return 0
        rows = c.execute(
            """SELECT r.project_id,r.id FROM research_runs r
            JOIN research_autonomous a ON a.run_id=r.id
            WHERE r.status NOT IN ('completed','failed','cancelled')
            AND (r.owner IS NULL OR r.expires<=?)
            ORDER BY r.updated_at,r.id LIMIT ?""",
            (time.time(), limit),
        ).fetchall()
    for row in rows:
        try:
            advance(row["project_id"], row["id"])
        except (StorageError, RuntimeError, ValueError, OSError):
            logging.getLogger(__name__).exception(
                "Research scheduler could not advance %s", row["id"]
            )
    from .research_publication import recover_pending

    recover_pending()
    return len(rows)


def bundle_evidence(project, document):
    """Revalidate every exported child against the report and bound memory."""
    evidence = {}
    total = 0
    for section in document["sections"]:
        if section["status"] != "completed":
            continue
        job = _read_child(project, section["evidence"]["job_id"])
        if (
            not job
            or job["status"] != "completed"
            or canonical_hash(job["result"]) != section["output_sha256"]
        ):
            raise StorageError("Evidence changed during export.")
        result = job["result"]
        total += len(
            json.dumps(result, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
        )
        if total > 30_000_000:
            raise ValueError(
                "Research evidence bundle exceeds 30 MB; download individual evidence."
            )
        evidence[section["step"]] = result
    return evidence
