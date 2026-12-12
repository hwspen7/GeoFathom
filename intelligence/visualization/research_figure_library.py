"""Supplemental figure generation bound to completed scientific evidence.

The original approved plan, published report, and its hashes are unchanged.
An additional product is explicitly requested against a verified source step.
"""

import hashlib
import io
import json
import zipfile

from .research_figure_catalog import REGISTRY
from .research_figures import render
from .research_figure_transparency import FORMATS
from orchestration.reproducibility import canonical_hash


def render_supplement(document, verified, kind, format):
    if format not in (*FORMATS, "zip") or kind not in REGISTRY:
        raise ValueError("Unknown supplemental scientific figure or format.")
    if not document.get("complete") or document.get("status") != "completed":
        raise ValueError(
            "Supplemental figures require a completed verified run."
        )
    step = verified["step"]
    result = verified["result"]
    section = next((s for s in document["sections"] if s["step"] == step), None)
    if (
        not section
        or section["tool"] != REGISTRY[kind][0]
        or section["tool"] != verified["tool"]
        or section["status"] != "completed"
        or section["output_sha256"] != verified["output_sha256"]
        or canonical_hash(result) != verified["output_sha256"]
    ):
        raise ValueError(
            "Figure is incompatible with the verified source step."
        )
    # The ephemeral view only changes figure scope. It never becomes a report
    # or approved plan, and does not change the original scientific identity.
    view = {
        **document,
        "plan": {
            **document["plan"],
            "figure_policy": "selected",
            "figures": [{"kind": kind, "source_step": step}],
        },
    }
    files, receipts = render(
        view, {step: result}, transparent_variants=format not in ("png", "svg")
    )
    if len(receipts) != 1 or receipts[0]["status"] != "rendered":
        raise ValueError(
            "Supplemental figure could not be rendered from actual source evidence."
        )
    r = receipts[0]
    if format != "zip":
        return files[r[format]], r
    metadata = {
        **r,
        "schema": "geofathom-supplemental-figure-1",
        "run_id": document["run_id"],
        "project_id": document["project_id"],
        "parent_report_sha256": document["report_sha256"],
        "parent_plan_sha256": document["plan_sha256"],
        "qualification": "Explicit supplemental rendering; no change to approved report or scientific results.",
    }
    files["receipt.json"] = json.dumps(
        metadata, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode("utf-8")
    files["manifest.json"] = json.dumps(
        {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        sort_keys=True,
    ).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    if buf.tell() > 36_000_000:
        raise ValueError("Supplemental figure exceeds bounded archive size.")
    return buf.getvalue(), r
