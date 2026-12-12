"""Export supplemental atlas figures from a completed immutable collection.

This does not reapprove, modify or rerun an original scientific study.
Each supplemental plot retains its original source report and output digest.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile
import time
import os
from contextlib import closing
from tooling.atlas_render_runtime import (
    Cache,
    Checkpoint,
    CheckpointError,
    output_lease,
    admitted_workers,
    atomic,
    digest_file,
    software_identity,
    task_identity,
    pool,
    ordered_jobs,
)

from orchestration.reproducibility import canonical_hash
from intelligence.research_collection import safe_member, MAX_COLLECTION_BYTES
from intelligence.research_atlas_catalog import ATLAS, CURATED
from intelligence.research_native_catalog import NATIVE, BY_TOOL

SUPPLEMENTAL = {**ATLAS, **NATIVE}
from intelligence.research_figures import render
from intelligence.research_atlas import SpatialSupportError


def load_collection(path):
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        names = [x.filename for x in infos]
        if (
            len(names) != len(set(names))
            or sum(x.file_size for x in infos)
            > MAX_COLLECTION_BYTES + 1_000_000
        ):
            raise ValueError("Invalid or oversized source collection")
        for name in names:
            safe_member(name)
        manifest = json.loads(z.read("manifest.json"))
        if set(names) != set(manifest) | {"manifest.json"}:
            raise ValueError("Collection manifest mismatch")
        for name, digest in manifest.items():
            with z.open(name) as f:
                h = sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != digest:
                raise ValueError("Collection checksum mismatch: " + name)
        reports = [
            name
            for name in names
            if name.startswith("results/")
            and name.count("/") == 2
            and name.endswith("/report.json")
        ]
        for name in sorted(reports):
            prefix = name.rsplit("/", 1)[0] + "/"
            report = json.loads(z.read(name))
            if (
                canonical_hash(
                    {k: v for k, v in report.items() if k != "report_sha256"}
                )
                != report["report_sha256"]
            ):
                raise ValueError("Source report checksum mismatch")
            if not report["complete"] or report["status"] != "completed":
                raise ValueError("Source run incomplete")
            child = json.loads(z.read(prefix + "manifest.json"))
            expected = {
                n[len(prefix) :] for n in names if n.startswith(prefix)
            } - {"manifest.json"}
            if set(child) != expected or any(
                manifest[prefix + n] != d for n, d in child.items()
            ):
                raise ValueError("Child publication manifest mismatch")
            evidence = {}
            for section in report["sections"]:
                if (
                    section["status"] != "completed"
                    or section["verification"]
                    != "contract_and_input_identity_checked"
                    or not section.get("evidence", {}).get("execution_receipt")
                ):
                    raise ValueError("Unverified source section")
                step = section["step"]
                result = json.loads(
                    z.read(prefix + "evidence/" + step + ".json")
                )
                if canonical_hash(result) != section["output_sha256"]:
                    raise ValueError("Original result evidence hash differs")
                evidence[step] = result
            yield prefix.split("/")[1], report, evidence


def _export(
    source,
    output,
    profile="curated",
    kinds=None,
    *,
    composition=True,
    vertices_wgs84=None,
    unique_recipes=False,
    max_output_bytes=MAX_COLLECTION_BYTES,
    workers=1,
    cache_dir=None,
    cache_budget=8 * MAX_COLLECTION_BYTES,
    resume=False,
    backend="cpu",
):
    if (
        type(max_output_bytes) is not int
        or not 0 < max_output_bytes <= 8 * MAX_COLLECTION_BYTES
    ):
        raise ValueError("Invalid atlas output budget")
    output = Path(output)
    if backend not in ("cpu", "cuda", "cpp", "cpp-cuda"):
        raise ValueError("Unknown figure numerical backend")
    if not 0 < cache_budget <= 64 * MAX_COLLECTION_BYTES:
        raise ValueError("Invalid cache budget")
    workers = admitted_workers(workers, backend)
    software = (
        software_identity(backend)
        if source is not None or cache_dir is not None
        else {"test": True}
    )
    identity = (
        {
            "source_sha256": digest_file(source),
            "software": software,
            "profile": profile,
            "kinds": sorted(kinds or ()),
            "unique_recipes": unique_recipes,
            "composition": composition,
            "vertices_wgs84": vertices_wgs84,
        }
        if source is not None
        else None
    )
    selected = set(kinds or ())
    if not selected <= set(SUPPLEMENTAL):
        raise ValueError("Unknown atlas recipe")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    checkpoint = Checkpoint(output, identity, resume, max_output_bytes)
    cache = Cache(cache_dir, cache_budget)
    cache_hits = 0
    resumed_figures = 0
    cache_writes = 0
    worker_results = 0
    rows = []
    errors = []
    omitted = []
    manifest = {}
    seen = set()
    total = 0
    attempted = set()
    source_tools = set()
    completed_kinds = set()
    budget_exhausted = False
    skipped_repeats = 0
    render_attempts = 0
    started = time.monotonic()
    scheduling = {}
    cache_warnings = []
    with closing(cache), pool(workers, backend) as executor:
        for label, report, evidence in load_collection(source):
            for section in report["sections"]:
                tool = section["tool"]
                step = section["step"]
                source_tools.add(tool)
                choices = (
                    [k for k, v in SUPPLEMENTAL.items() if v[0] == tool]
                    if profile == "all" or selected
                    else list(CURATED.get(tool, ()))
                    + list(BY_TOOL.get(tool, ())[:1])
                )
                if selected:
                    choices = [k for k in choices if k in selected]
                if unique_recipes:
                    skipped_repeats += sum(
                        k in completed_kinds for k in choices
                    )
                    choices = [k for k in choices if k not in completed_kinds]
                if budget_exhausted:
                    continue

                def stem_for(kind):
                    stem = "figures/" + label + "/" + step + "/" + kind
                    safe_member(stem)
                    return stem

                def identity_for(kind):
                    return task_identity(label, report, step, kind, software)

                def lookup(kind):
                    if source is None and cache_dir is None:
                        return None
                    tid = identity_for(kind)
                    hit = checkpoint.get(tid, stem_for(kind))
                    if hit is not None:
                        return "resumed", hit
                    import sqlite3

                    try:
                        hit = cache.get(tid)
                    except sqlite3.Error as e:
                        cache_warnings.append(str(e))
                        hit = None
                    return ("cached", hit) if hit is not None else None

                with closing(
                    ordered_jobs(
                        executor,
                        workers,
                        report,
                        evidence,
                        step,
                        choices,
                        lookup,
                        render,
                        scheduling,
                    )
                ) as jobs:
                    for kind, outcome, job_error in jobs:
                        attempted.add(kind)
                        try:
                            if job_error is not None:
                                render_attempts += 1
                                raise job_error
                            origin, (files, receipts) = outcome
                            r = receipts[0]
                            if origin == "rendered":
                                render_attempts += 1
                                worker_results += 1
                            elif origin == "cached":
                                cache_hits += 1
                            else:
                                resumed_figures += 1
                            data = r["data"]
                            # Do not collapse distinct methods merely because their
                            # source DEM is the same. Only field-level products with
                            # identical output/grid hashes can be deduplicated.
                            key = None
                            if "derived_digest" in data and "grid" in data:
                                key = canonical_hash(
                                    {
                                        "kind": kind,
                                        "grid": data["grid"],
                                        "digest": data["derived_digest"],
                                        "unit": data.get("unit"),
                                        "panels": data.get("panel_digests"),
                                    }
                                )
                            if key and key in seen:
                                omitted.append(
                                    {
                                        "label": label,
                                        "tool": tool,
                                        "step": step,
                                        "kind": kind,
                                        "category": "duplicate_verified_spatial_product",
                                        "reason": "identical spatial product",
                                    }
                                )
                                continue
                            blobs = {
                                ext: files[r[ext]] for ext in ("png", "svg")
                            }
                            required = sum(map(len, blobs.values()))
                            if total + required > max_output_bytes:
                                budget_exhausted = True
                                errors.append(
                                    {
                                        "label": label,
                                        "tool": tool,
                                        "step": step,
                                        "kind": kind,
                                        "error": "Atlas output byte budget reached; remaining rendering stopped",
                                        "required_bytes": required,
                                        "remaining_bytes": max_output_bytes
                                        - total,
                                    }
                                )
                                print(
                                    "ATLAS OUTPUT BUDGET REACHED:",
                                    total,
                                    "/",
                                    max_output_bytes,
                                    flush=True,
                                )
                                break
                            stem = stem_for(kind)
                            for ext, blob in blobs.items():
                                name = stem + "." + ext
                                safe_member(name)
                                path = output / name
                                path.parent.mkdir(parents=True, exist_ok=True)
                                if origin != "resumed":
                                    atomic(path, blob)
                                manifest[name] = sha256(blob).hexdigest()
                            if source is not None or cache_dir is not None:
                                tid = identity_for(kind)
                                if origin != "resumed":
                                    checkpoint.put(
                                        tid, stem, r, blobs["png"], blobs["svg"]
                                    )
                                if origin == "rendered":
                                    import sqlite3

                                    try:
                                        if cache.put(
                                            tid, r, blobs["png"], blobs["svg"]
                                        ):
                                            cache_writes += 1
                                    except sqlite3.Error as e:
                                        cache_warnings.append(str(e))
                            total += required
                            if key:
                                seen.add(key)
                            completed_kinds.add(kind)
                            rows.append(
                                {
                                    **r,
                                    "png": stem + ".png",
                                    "svg": stem + ".svg",
                                    "source_report_sha256": report[
                                        "report_sha256"
                                    ],
                                    "source_plan_sha256": report["plan_sha256"],
                                    "source_run_id": report["run_id"],
                                    "source_label": label,
                                }
                            )
                        except (CheckpointError, OSError):
                            raise
                        except SpatialSupportError as error:
                            omitted.append(
                                {
                                    "label": label,
                                    "tool": tool,
                                    "step": step,
                                    "kind": kind,
                                    "category": "unsupported_spatial_evidence",
                                    "reason": str(error),
                                }
                            )
                        except Exception as error:
                            errors.append(
                                {
                                    "label": label,
                                    "tool": tool,
                                    "step": step,
                                    "kind": kind,
                                    "error": str(error),
                                }
                            )
            print(
                label,
                "atlas figures:",
                len(rows),
                "cache hits:",
                cache_hits,
                "resumed:",
                resumed_figures,
                flush=True,
            )
    seen_kinds = {r["kind"] for r in rows}
    summary = {
        "profile": profile,
        "unique_recipes": unique_recipes,
        "render_attempts": render_attempts,
        "skipped_repeated_recipes": skipped_repeats,
        "output_byte_budget": max_output_bytes,
        "figure_output_bytes": total,
        "budget_exhausted": budget_exhausted,
        "workers": workers,
        "numeric_backend": backend,
        "cache_hits": cache_hits,
        "cache_writes": cache_writes,
        "resumed_figures": resumed_figures,
        "new_rendered_figures": worker_results,
        "renderer_identity": software,
        "submitted_render_jobs": scheduling.get("submitted", 0),
        "abandoned_prefetch_jobs": scheduling.get("abandoned_prefetch", 0),
        "cancelled_prefetch_jobs": scheduling.get("cancelled_prefetch", 0),
        "cache_warnings": cache_warnings,
        "registered_atlas_recipes": len(ATLAS),
        "registered_native_recipes": len(NATIVE),
        "rendered": len(rows),
        "unique_rendered": len(seen_kinds),
        "native_rendered": len(seen_kinds & set(NATIVE)),
        "unique_missing": sorted((selected or set(SUPPLEMENTAL)) - seen_kinds),
        "complete_registry_coverage": (selected or set(SUPPLEMENTAL))
        <= seen_kinds,
        "missing_without_source_tool": [
            k
            for k, v in SUPPLEMENTAL.items()
            if k not in seen_kinds
            and v[0] not in source_tools
            and (not selected or k in selected)
        ],
        "missing_with_source_tool": [
            k
            for k, v in SUPPLEMENTAL.items()
            if k not in seen_kinds
            and v[0] in source_tools
            and (not selected or k in selected)
        ],
        "unattempted_with_source_tool": [
            k
            for k, v in SUPPLEMENTAL.items()
            if k not in attempted
            and k not in seen_kinds
            and v[0] in source_tools
            and (not selected or k in selected)
        ],
        "omission_counts": {
            k: sum(r["category"] == k for r in omitted)
            for k in (
                "duplicate_verified_spatial_product",
                "unsupported_spatial_evidence",
            )
        },
        "native_coverage_by_tool": {
            t: {
                "rendered": [k for k in ks if k in seen_kinds],
                "not_rendered": [k for k in ks if k not in seen_kinds],
            }
            for t, ks in BY_TOOL.items()
        },
        "unsupported_or_duplicate": omitted,
        "failed": errors,
        "qualification": "Supplemental maps derived from original verified result evidence; no new source acquisition or independent field accuracy.",
    }
    if composition and not selected:
        if budget_exhausted:
            summary["composition"] = {
                "rendered": 0,
                "blocked": True,
                "reason": "Supplemental output budget exhausted",
            }
        else:
            from tooling.research_collection_atlas import export as compose
            from tempfile import TemporaryDirectory

            try:
                # Keep composition isolated until the complete package fits.
                previous = checkpoint.composition_get()
                if previous is not None:
                    if total + previous["size"] > max_output_bytes:
                        raise RuntimeError(
                            "Composition exceeds remaining atlas byte budget"
                        )
                    manifest.update(previous["manifest"])
                    total += previous["size"]
                    summary["composition"] = previous["summary"]
                elif (output / "composition").exists():
                    raise ValueError(
                        "Uncommitted composition exists; inspect it before resuming"
                    )
                else:
                    with TemporaryDirectory(
                        prefix=".composition-",
                        dir=checkpoint.root if checkpoint.enabled else output,
                    ) as scratch:
                        temp = Path(scratch) / "products"
                        comp = compose(
                            load_collection(source),
                            temp,
                            vertices_wgs84=vertices_wgs84,
                        )
                        paths = [p for p in temp.rglob("*") if p.is_file()]
                        size = sum(p.stat().st_size for p in paths)
                        if total + size > max_output_bytes:
                            raise RuntimeError(
                                "Composition exceeds remaining atlas byte budget"
                            )
                        digests = {
                            "composition/"
                            + p.relative_to(temp)
                            .as_posix(): sha256(p.read_bytes())
                            .hexdigest()
                            for p in paths
                        }
                        checkpoint.composition_put(comp, digests, size)
                        os.replace(temp, output / "composition")
                        manifest.update(digests)
                        total += size
                        summary["composition"] = comp
            except (CheckpointError, OSError):
                raise
            except Exception as error:
                summary["composition"] = {
                    "rendered": 0,
                    "failed": [{"error": str(error)}],
                }
    # An interrupted pair without a journal is overwritten on replay. Never
    # finalize a manifest that excludes stray or uncommitted output files.
    existing = {
        p.relative_to(output).as_posix()
        for p in output.rglob("*")
        if p.is_file()
    }
    extra = (
        existing
        - set(manifest)
        - {"summary.json", "report.md", "receipts.json", "manifest.json"}
    )
    if extra:
        raise CheckpointError(
            "Uncommitted output members: " + ", ".join(sorted(extra)[:10])
        )
    summary["output_bytes_before_metadata"] = total
    summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
    lines = [
        "# Supplemental scientific atlas",
        "",
        summary["qualification"],
        "",
    ]
    if (output / "composition" / "report.md").is_file():
        lines.extend(
            ["[Cross-task scientific composition](composition/report.md)", ""]
        )
    for r in rows:
        lines.extend(
            [
                "## " + r["title"],
                "",
                r["caption"],
                "",
                "![](" + r["png"] + ")",
                "",
                "[SVG](" + r["svg"] + ")",
                "",
            ]
        )
    for name, data in (
        ("report.md", "\n".join(lines).encode()),
        ("receipts.json", json.dumps(rows, indent=2, allow_nan=False).encode()),
        (
            "summary.json",
            json.dumps(summary, indent=2, allow_nan=False).encode(),
        ),
    ):
        atomic(output / name, data)
        manifest[name] = sha256(data).hexdigest()
    atomic(
        output / "manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True).encode(),
    )
    print(
        "Atlas figures:",
        len(rows),
        "failed:",
        len(errors),
        "omitted:",
        len(omitted),
        flush=True,
    )
    return (
        0
        if (rows or summary.get("composition", {}).get("rendered"))
        and not errors
        and not summary.get("composition", {}).get("failed")
        else 2
    )


def export(source, output, *args, backend="cpu", **kwargs):
    # Restore the caller environment even after an interrupted serial run.
    key = "GEOFATHOM_ATLAS_NUMERIC_BACKEND"
    previous = os.environ.get(key)
    os.environ[key] = backend
    try:
        with output_lease(output):
            return _export(source, output, *args, backend=backend, **kwargs)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--profile", choices=("curated", "all"), default="curated")
    p.add_argument("--kind", action="append")
    p.add_argument("--no-composition", action="store_true")
    p.add_argument(
        "--unique-recipes",
        action="store_true",
        help="Render each recipe once on the first verified supporting run; retry on later runs when unsupported",
    )
    p.add_argument(
        "--max-output-gib",
        type=float,
        default=1.0,
        help="Bound supplemental output to 0.25–8 GiB",
    )
    p.add_argument(
        "--transect", type=Path, help="WGS84 GeoJSON LineString, optional"
    )
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="0 = host-aware admission, 1–8 requested CPU workers",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        help="Optional persistent verified figure cache",
    )
    p.add_argument(
        "--cache-gib",
        type=int,
        default=8,
        help="Maximum logical cache payload GiB (1–64)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume the exact verified source and export configuration",
    )
    p.add_argument(
        "--numeric-backend",
        choices=("cpu", "cuda", "cpp", "cpp-cuda"),
        default="cpu",
    )
    a = p.parse_args()
    vertices = None
    if a.transect:
        if a.transect.stat().st_size > 64_000:
            p.error("Transect file exceeds byte budget")
        geom = json.loads(a.transect.read_text(encoding="utf-8"))
        if geom.get("type") != "LineString":
            p.error("Transect must be a WGS84 GeoJSON LineString")
        vertices = geom["coordinates"]
    if not 0.25 <= a.max_output_gib <= 8:
        p.error("Atlas output budget must be 0.25–8 GiB")
    return export(
        a.input,
        a.output,
        a.profile,
        a.kind,
        composition=not a.no_composition,
        vertices_wgs84=vertices,
        unique_recipes=a.unique_recipes,
        max_output_bytes=int(a.max_output_gib * MAX_COLLECTION_BYTES),
        workers=a.workers,
        cache_dir=a.cache_dir,
        cache_budget=a.cache_gib * MAX_COLLECTION_BYTES,
        resume=a.resume,
        backend=a.numeric_backend,
    )


if __name__ == "__main__":
    sys.exit(main())
