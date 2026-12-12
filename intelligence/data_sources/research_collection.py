"""Verified, bounded scientific result collections over one approved AOI."""

from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile
from orchestration.reproducibility import canonical_hash

MAX_COLLECTION_BYTES = 1024 * 1024**2


def safe_member(name):
    p = PurePosixPath(name)
    if (
        not name
        or p.is_absolute()
        or any(x in ("", "..", ".") for x in name.split("/"))
        or "\\" in name
        or ":" in name
    ):
        raise ValueError("Unsafe publication archive member")
    return p


def verified_collection(output, title, area, rows, coverage, *, identity=None):
    from .research_publication import _validate
    from .research_figure_style import PROFILE, validate_artifacts

    output = Path(output)
    if output.exists():
        raise ValueError("Collection already exists")
    tmp = output.with_name("." + output.name + ".tmp")
    if tmp.exists():
        raise ValueError("Collection temporary file already exists")
    manifest = {}
    total = 0
    figures = 0
    identities = set()
    project = None
    lines = [
        "# " + str(title).replace("\n", " "),
        "",
        "## Scientific results",
        "",
    ]
    try:
        with zipfile.ZipFile(
            tmp, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True
        ) as dest:

            def add(name, data):
                nonlocal total
                safe_member(name)
                if name in manifest:
                    raise ValueError("Duplicate publication member")
                total += len(data)
                if total > MAX_COLLECTION_BYTES:
                    raise ValueError("Collection byte budget exceeded")
                dest.writestr(name, data)
                manifest[name] = sha256(data).hexdigest()

            for row in rows:
                label = row["label"]
                if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,90}", label):
                    raise ValueError("Invalid collection label")
                report = row["report"]
                project = project or report["project_id"]
                if report["project_id"] != project:
                    raise ValueError("Collection crosses project identities")
                if (
                    identity is not None
                    and report["context"]["software"] != identity
                ):
                    raise ValueError("Collection software differs")
                key = (project, report["run_id"])
                if key in identities:
                    raise ValueError("Repeated scientific run")
                identities.add(key)
                if (
                    canonical_hash(
                        {
                            k: v
                            for k, v in report.items()
                            if k != "report_sha256"
                        }
                    )
                    != report["report_sha256"]
                ):
                    raise ValueError("Invalid collection report digest")
                if canonical_hash(report["context"]["area"]) != canonical_hash(
                    area
                ):
                    raise ValueError("Collection AOI differs")
                if not report["complete"] or report["status"] != "completed":
                    raise ValueError("Incomplete scientific run")
                for section in report["sections"]:
                    if (
                        section["status"] != "completed"
                        or section.get("verification")
                        != "contract_and_input_identity_checked"
                        or not section.get("evidence", {}).get(
                            "execution_receipt"
                        )
                    ):
                        raise ValueError("Unverified scientific step")
                source = Path(row["archive"])
                if not source.is_file() or source.stat().st_size > 48_000_000:
                    raise ValueError("Missing or oversized child publication")
                data = source.read_bytes()
                receipts = _validate(data, report)
                prefix = "results/" + label + "/"
                lines.extend(
                    [
                        "### " + report["title"],
                        "",
                        "[Full results and evidence](" + prefix + "report.md)",
                        "",
                    ]
                )
                with zipfile.ZipFile(io.BytesIO(data)) as src:
                    for receipt in receipts:
                        if receipt["status"] != "rendered":
                            raise ValueError(
                                "Incomplete figure in positive collection"
                            )
                        quality = validate_artifacts(
                            src.read(receipt["png"]), src.read(receipt["svg"])
                        )
                        recorded = receipt["render_quality"]
                        if recorded.get("profile") != PROFILE or any(
                            recorded.get(k) != v for k, v in quality.items()
                        ):
                            raise ValueError(
                                "Child publication figure quality mismatch"
                            )
                        figures += 1
                        caption = (
                            str(receipt["title"])
                            .replace("[", "")
                            .replace("]", "")
                        )
                        lines.append(
                            "- ["
                            + caption
                            + "]("
                            + prefix
                            + receipt["png"]
                            + ") · [SVG]("
                            + prefix
                            + receipt["svg"]
                            + ")"
                        )
                    for info in src.infolist():
                        safe_member(info.filename)
                        add(prefix + info.filename, src.read(info))
                lines.append("")
            lines.extend(["## Coverage", "", "| Tool | Status |", "|---|---|"])
            for row in coverage:
                lines.append("| " + row["tool"] + " | " + row["status"] + " |")
            lines.extend(
                [
                    "",
                    "See coverage.json for unavailable and failed operations.",
                    "Engineering verification does not establish independent field accuracy.",
                    "",
                ]
            )
            index = {
                "schema": "geofathom-scientific-collection-1",
                "title": title,
                "area": area,
                "runs": len(rows),
                "figures": figures,
                "coverage": coverage,
                "qualification": "Completed verified child publications only; no unavailable tool is counted as passed.",
            }
            add("report.md", "\n".join(lines).encode("utf-8"))
            add(
                "coverage.json",
                json.dumps(
                    index, ensure_ascii=False, indent=2, allow_nan=False
                ).encode("utf-8"),
            )
            dest.writestr(
                "manifest.json",
                json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8"),
            )
        with zipfile.ZipFile(tmp) as verify:
            if set(verify.namelist()) != set(manifest) | {"manifest.json"}:
                raise ValueError("Collection member manifest mismatch")
            for name, digest in manifest.items():
                h = sha256()
                with verify.open(name) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(block)
                if h.hexdigest() != digest:
                    raise ValueError("Collection member checksum mismatch")
        tmp.replace(output)
        return index
    finally:
        tmp.unlink(missing_ok=True)
