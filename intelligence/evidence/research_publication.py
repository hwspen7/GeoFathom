"""Persistent, project-scoped illustrated scientific publication.

Science completion and publication completion are distinct. The immutable
bundle is committed atomically, tied to the verified report hash and checked
on every read. No user/model supplied output paths are accepted.
"""

import hashlib
import io
import json
import logging
import threading
import zipfile

from storage.database import _connect, StorageError

_LOCK = threading.RLock()
_LIMIT = 48_000_000
_LOG = logging.getLogger(__name__)


def schema(c):
    c.execute(
        """CREATE TABLE IF NOT EXISTS research_publications(
        run_id TEXT PRIMARY KEY REFERENCES research_runs(id) ON DELETE CASCADE,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        report_sha256 TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('ready','failed')),
        bundle_sha256 TEXT, byte_count INTEGER, bundle BLOB, error TEXT)"""
    )


def requested(plan):
    return bool(
        plan.get("figures")
        or plan.get("figure_policy") in ("all_steps", "professional")
    )


def _receipt(project, run):
    with _connect() as c:
        schema(c)
        row = c.execute(
            """SELECT status,report_sha256,bundle_sha256,byte_count,error
                        FROM research_publications WHERE project_id=? AND run_id=?""",
            (project, run),
        ).fetchone()
        return dict(row) if row else None


def _cached(project, run, digest):
    with _connect() as c:
        schema(c)
        row = c.execute(
            """SELECT status,report_sha256,bundle_sha256,byte_count,bundle
                    FROM research_publications WHERE project_id=? AND run_id=?""",
            (project, run),
        ).fetchone()
    if not row or row["status"] != "ready":
        return None
    if row["report_sha256"] != digest:
        raise StorageError(
            "Published report differs from the current verified report."
        )
    data = bytes(row["bundle"])
    if (
        len(data) != row["byte_count"]
        or len(data) > _LIMIT
        or hashlib.sha256(data).hexdigest() != row["bundle_sha256"]
    ):
        raise StorageError(
            "Published research bundle failed integrity verification."
        )
    return data


def _validate(data, document):
    if len(data) > _LIMIT:
        raise ValueError("Publication exceeds the bounded archive size.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("manifest.json"))
        if len(names) != len(set(names)) or set(manifest) != set(names) - {
            "manifest.json"
        }:
            raise ValueError("Publication member manifest mismatch.")
        if sum(x.file_size for x in archive.infolist()) > _LIMIT + 100_000:
            raise ValueError(
                "Publication expanded size exceeds resource budget."
            )
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Publication member checksum mismatch.")
        report = json.loads(archive.read("report.json"))
        from orchestration.reproducibility import canonical_hash

        if canonical_hash(report) != canonical_hash(document):
            raise ValueError("Publication report identity mismatch.")
        receipts = json.loads(archive.read("figures/receipts.json"))
        from .research_figure_catalog import resolved_specs

        expected = {
            (x["kind"], x["source_step"])
            for x in resolved_specs(document["plan"])
        }
        actual = {(x["kind"], x["source_step"]) for x in receipts}
        if expected != actual or len(receipts) != len(expected):
            raise ValueError("Publication figure coverage mismatch.")
        markdown = archive.read("report.md").decode("utf-8")
        sections = {s["step"]: s for s in document["sections"]}
        for receipt in receipts:
            section = sections[receipt["source_step"]]
            if receipt["status"] == "not_applicable":
                if section["status"] != "not_applicable":
                    raise ValueError("Unexplained figure omission.")
                continue
            if (
                receipt["status"] != "rendered"
                or section["status"] != "completed"
                or receipt["source_output_sha256"] != section["output_sha256"]
            ):
                raise ValueError("Publication figure identity mismatch.")
            if (
                "](" + receipt["png"] + ")" not in markdown
                or not archive.read(receipt["png"]).startswith(
                    b"\x89PNG\r\n\x1a\n"
                )
                or b"<svg" not in archive.read(receipt["svg"])
            ):
                raise ValueError(
                    "Publication image or Markdown reference is invalid."
                )
    return receipts


def build(project, run, document=None):
    from . import research_executor as executor
    from .research_reporting import evidence_bundle

    document = document or executor.report(project, run)
    if (
        document["project_id"] != project
        or document["run_id"] != run
        or not document["complete"]
        or not requested(document["plan"])
    ):
        raise ValueError("A completed illustrated research run is required.")
    digest = document["report_sha256"]
    with _LOCK:
        cached = _cached(project, run, digest)
        if cached is not None:
            return cached
        try:
            data = evidence_bundle(
                document, executor.bundle_evidence(project, document)
            )
            _validate(data, document)
            # Refuse publication if the immutable scientific evidence changed
            # while rendering. Do not hold a SQLite write lock during plotting.
            if executor.report(project, run)["report_sha256"] != digest:
                raise StorageError(
                    "Research report changed during publication."
                )
            checksum = hashlib.sha256(data).hexdigest()
            with _connect() as c:
                schema(c)
                c.execute(
                    """INSERT INTO research_publications(run_id,project_id,report_sha256,status,bundle_sha256,byte_count,bundle,error)
                          VALUES(?,?,?,'ready',?,?,?,NULL)
                          ON CONFLICT(run_id) DO UPDATE SET report_sha256=excluded.report_sha256,
                          status='ready',bundle_sha256=excluded.bundle_sha256,byte_count=excluded.byte_count,
                          bundle=excluded.bundle,error=NULL
                          WHERE research_publications.status='failed'""",
                    (run, project, digest, checksum, len(data), data),
                )
            return _cached(project, run, digest)
        except Exception as error:
            with _connect() as c:
                schema(c)
                c.execute(
                    """INSERT INTO research_publications(run_id,project_id,report_sha256,status,error)
                          VALUES(?,?,?,'failed',?)
                          ON CONFLICT(run_id) DO UPDATE SET status='failed',error=excluded.error
                          WHERE research_publications.status='failed'""",
                    (run, project, digest, type(error).__name__),
                )
            raise


def automatically(project, run, plan):
    if not requested(plan):
        return
    try:
        build(project, run)
    except Exception:
        _LOG.exception("Illustrated research publication failed for %s", run)


def recover_pending(limit=1):
    """Recover a completed run if a process exited before publishing it."""
    with _connect() as c:
        if not c.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_runs'"
        ).fetchone():
            return 0
        schema(c)
        rows = c.execute(
            """SELECT r.project_id,r.id,r.plan FROM research_runs r
                      LEFT JOIN research_publications p ON p.run_id=r.id
                      WHERE r.status='completed' AND p.run_id IS NULL
                      AND (json_extract(r.plan,'$.figure_policy') IN ('all_steps','professional')
                           OR json_array_length(json_extract(r.plan,'$.figures'))>0)
                      ORDER BY r.updated_at,r.id LIMIT ?""",
            (limit,),
        ).fetchall()
    for row in rows:
        automatically(row["project_id"], row["id"], json.loads(row["plan"]))
    return len(rows)


def status(project, run):
    from . import research_executor as executor

    record = executor.get(project, run)
    if not requested(record["plan"]):
        return {"status": "not_requested", "figures": []}
    receipt = _receipt(project, run)
    if not receipt:
        return {"status": "pending", "figures": []}
    if receipt["status"] != "ready":
        return {**receipt, "figures": []}
    document = executor.report(project, run)
    data = _cached(project, run, document["report_sha256"])
    figures = _validate(data, document)
    # Do not transfer full numeric arrays through the preview listing.
    return {
        **receipt,
        "figures": [
            {k: v for k, v in figure.items() if k != "data"}
            for figure in figures
        ],
    }


def member(project, run, name):
    import re
    from . import research_executor as executor

    if name != "report.md" and not re.fullmatch(
        r"figures/[0-9]{2,3}-[a-z0-9-]+\.(png|svg)", name
    ):
        raise ValueError("Unsupported publication member.")
    document = executor.report(project, run)
    data = build(project, run, document)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if name not in archive.namelist():
            raise StorageError("Publication member not found.")
        return archive.read(name)
