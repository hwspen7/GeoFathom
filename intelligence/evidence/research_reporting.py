"""Deterministic scientific report views generated only from verified evidence."""

import csv
import io


def _text(value):
    text = str(value).replace("\r", " ").replace("\n", " ")
    return "".join(
        "\\" + c if c in "\\*_{}[]()<>#!|~" + chr(96) else c for c in text
    )


def _spatial_block_lines(selection):
    block = selection.get("spatial_block_recall")
    if not block:
        return []
    lines = [
        "",
        "#### Spatial block recall sensitivity",
        "",
        _text(block["qualification"]),
        "",
        "| Candidate pair | Scale (m) | Occupied blocks | Informative blocks | Exact p | Holm p | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in block["comparisons"]:
        lines.append(
            "| "
            + _text(row["a"] + " vs " + row["b"])
            + " | "
            + str(row["scale_m"])
            + " | "
            + str(row["blocks"])
            + " | "
            + str(row["informative_blocks"])
            + " | "
            + str(row.get("p_block_exact", "unavailable"))
            + " | "
            + str(row.get("p_block_holm", "unavailable"))
            + " | "
            + _text(row.get("reason", row["status"]))
            + " |"
        )
    return lines + [""]


def markdown_report(document):
    lines = [
        "# " + _text(document["title"]),
        "",
        "Status: "
        + document["status"]
        + " · Complete: "
        + str(document["complete"]).lower(),
        "",
        "Question: " + _text(document["context"].get("question", "")),
        "",
        "Project: " + document["project_id"],
        "Run: " + document["run_id"],
        "Plan SHA-256: " + document["plan_sha256"],
        "Report SHA-256: " + document["report_sha256"],
        "",
        _text(document["qualification"]),
        "",
    ]
    for section in document["sections"]:
        lines.extend(
            [
                "## " + section["step"] + " · " + section["tool"],
                "",
                "Status: " + section["status"],
                "",
            ]
        )
        if section["status"] == "completed":
            evidence = section["evidence"]
            lines.extend(
                [
                    "Evidence job: " + evidence["job_id"],
                    "Output SHA-256: " + section["output_sha256"],
                    "",
                    "| Metric | Value |",
                    "|---|---:|",
                ]
            )
            for key, value in sorted(section["metrics"].items()):
                display = (
                    f"{value:.8g}" if isinstance(value, float) else str(value)
                )
                lines.append("| " + _text(key) + " | " + display + " |")
            lines.append("")
            for warning in section["limitations"]:
                lines.append("- " + _text(warning))
            if section["artifacts"]:
                lines.append(
                    "- Recorded artifacts (bytes verified by the existing download endpoints): "
                    + ", ".join(_text(name) for name in section["artifacts"])
                )
        elif section.get("error"):
            lines.append(_text(section["error"]))
        elif section.get("reason"):
            lines.append(_text(section["reason"]))
        if section.get("condition"):
            gate = section["condition"]
            lines.append(
                "Condition: "
                + _text(gate["metric"])
                + " = "
                + str(gate["observed"])
                + "; decision: "
                + str(gate["decision"]).lower()
            )
        lines.append("")
    if document.get("decisions"):
        lines.extend(
            [
                "## Preregistered research decisions",
                "",
                _text(document["decisions"]["qualification"]),
                "",
            ]
        )
        for h in document["decisions"]["hypotheses"]:
            lines.extend(
                [
                    "### " + _text(h["id"]),
                    "",
                    _text(h["statement"]),
                    "",
                    "Decision: " + h["status"],
                    "",
                ]
            )
            for c in h["criteria"]:
                lines.append(
                    "- "
                    + _text(c["step"] + "." + c["metric"])
                    + " "
                    + c["operator"]
                    + " "
                    + str(c["threshold"])
                    + ": "
                    + c["status"]
                    + "; observed "
                    + str(c.get("observed"))
                )
            lines.append("")
        selection = document["decisions"].get("model_selection")
        if selection:
            lines.extend(
                [
                    "### Reference-based candidate comparison",
                    "",
                    "Decision: " + selection["status"],
                    "",
                    "Preferred candidates: "
                    + ", ".join(selection["preferred_steps"]),
                    "",
                ]
            )
            for candidate in selection["candidates"]:
                lines.append(
                    "- "
                    + _text(candidate["step"])
                    + ": "
                    + candidate["status"]
                    + "; F1 "
                    + str(candidate.get("f1"))
                )
            if selection.get("rule", {}).get("protocol"):
                lines.extend(["", _text(selection["scope"]), ""])
                for reason in selection.get("reasons", []):
                    lines.append("- " + _text(reason))
                for candidate in selection["candidates"]:
                    lines.extend(["", "#### " + _text(candidate["step"]), ""])
                    for key in (
                        "references",
                        "predictions",
                        "valid_fraction",
                        "precision_interval",
                        "recall_interval",
                        "rank_score",
                        "reason",
                    ):
                        if key in candidate:
                            lines.append(
                                "- " + _text(key) + ": " + _text(candidate[key])
                            )
                    for group in candidate.get("size_strata", []):
                        lines.append(
                            "- "
                            + _text(group["size"])
                            + ": "
                            + str(group["matched"])
                            + "/"
                            + str(group["references"])
                        )
                for pair in selection.get("paired_recall", []):
                    lines.extend(
                        [
                            "",
                            "- "
                            + _text(pair["a"] + " vs " + pair["b"])
                            + ": recall difference "
                            + str(pair["recall_difference_b_minus_a"])
                            + ", exact p "
                            + str(pair["p_exact"])
                            + ", Holm p "
                            + str(pair["p_holm"]),
                        ]
                    )
            lines.extend(_spatial_block_lines(selection))
            lines.append("")
    if document.get("optimization"):
        opt = document["optimization"]
        lines.extend(
            [
                "## Adaptive calibration",
                "",
                _text(opt["qualification"]),
                "",
                "Stop reason: " + str(opt["stop_reason"]),
                "Reserved trials: "
                + str(opt["reserved_trials"])
                + "/"
                + str(opt["trial_budget"]),
                "Incumbent: " + str(opt["incumbent"]),
                _text(opt.get("diagnosis")),
                "",
            ]
        )
        lines.append(
            "Reserved model passes: "
            + str(opt["reserved_model_passes"])
            + "/"
            + str(opt["model_pass_budget"])
        )
        lines.append(
            "Observed job latency (queue to terminal, seconds): "
            + str(opt["observed_job_latency_seconds"])
        )
        lines.append(
            "Non-dominated candidates: " + ", ".join(opt["pareto_steps"])
        )
        for row in opt["trials"]:
            lines.append(
                "- Round "
                + str(row["round"])
                + ": "
                + _text(row["validation"])
                + " — "
                + _text(row["reason"])
            )
        for row in opt["objective_history"]:
            lines.append(
                "- "
                + _text(row["step"])
                + ": maximum objective deficit "
                + str(row["maximum_deficit"])
                + ", total deficit "
                + str(row["total_deficit"])
                + ", meaningful gain "
                + str(row["meaningful_gain"])
            )
        for row in (opt.get("comparison") or {}).get("candidates", []):
            lines.append(
                "- "
                + _text(row["step"])
                + ": F1 "
                + str(row.get("f1"))
                + "; precision "
                + str(row.get("precision"))
                + "; recall "
                + str(row.get("recall"))
            )
        lines.extend(_spatial_block_lines(opt.get("comparison") or {}))
        lines.append("")
    if document.get("holdout_validation"):
        h = document["holdout_validation"]
        lines.extend(
            [
                "## Locked geographic holdout",
                "",
                "Decision: " + h["status"],
                _text(h["qualification"]),
                "",
                "Parent report SHA-256: " + h["parent_report_sha256"],
                "",
            ]
        )
        if h.get("reason"):
            lines.append(_text(h["reason"]))
        lines.extend(
            [
                "| Metric | Calibration | Holdout | Difference |",
                "|---|---:|---:|---:|",
            ]
        )
        for key, value in h["calibration_metrics"].items():
            lines.append(
                "| "
                + _text(key)
                + " | "
                + str(value)
                + " | "
                + str(h["candidate"].get(key, "unavailable"))
                + " | "
                + str(h["holdout_minus_calibration"].get(key, "unavailable"))
                + " |"
            )
        lines.append("")
    if document.get("revision"):
        rev = document["revision"]
        lines.extend(
            [
                "## Dynamic DAG revision",
                "",
                "Parent report SHA-256: " + rev["parent_report_sha256"],
                "Revision round: " + str(rev["round"]),
                "Reused checkpoints: " + ", ".join(rev["reused_steps"]),
                "Additional jobs: "
                + str(rev["new_jobs"])
                + "; model passes: "
                + str(rev["model_passes"]),
                "Cumulative new jobs: " + str(rev["cumulative_new_jobs"]),
                "Proposed rationale (not a finding): "
                + _text(rev["patch"]["reason"]),
                _text(rev["qualification"]),
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def csv_report(document):
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(
        (
            "run_id",
            "step",
            "tool",
            "status",
            "metric",
            "value",
            "job_id",
            "output_sha256",
        )
    )
    for section in document["sections"]:
        if section["status"] != "completed":
            writer.writerow(
                (
                    document["run_id"],
                    section["step"],
                    section["tool"],
                    section["status"],
                    "",
                    "",
                    "",
                    "",
                )
            )
            continue
        for key, value in sorted(section["metrics"].items()):
            writer.writerow(
                (
                    document["run_id"],
                    section["step"],
                    section["tool"],
                    section["status"],
                    key,
                    value,
                    section["evidence"]["job_id"],
                    section["output_sha256"],
                )
            )
    return out.getvalue()


def evidence_bundle(document, evidence):
    """Portable, deterministic archive; no mutable filesystem paths or secrets."""
    import json
    import zipfile
    import hashlib

    out = io.BytesIO()
    files = {
        "report.json": json.dumps(
            document,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ).encode("utf-8"),
        "report.md": markdown_report(document).encode("utf-8"),
        "metrics.csv": csv_report(document).encode("utf-8"),
    }
    for step, result in evidence.items():
        files["evidence/" + step + ".json"] = json.dumps(
            result, ensure_ascii=False, sort_keys=True, allow_nan=False
        ).encode("utf-8")
    if sum(map(len, files.values())) > 32_000_000:
        raise ValueError(
            "Research evidence bundle exceeds 32 MB; download individual evidence."
        )
    from .research_figure_catalog import resolved_specs

    if resolved_specs(document["plan"]) and document["complete"]:
        from .research_figures import render

        figures, receipts = render(document, evidence)
        files.update(figures)
        files["figures/receipts.json"] = json.dumps(
            receipts,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ).encode("utf-8")
        files["report.md"] = illustrated_markdown(document, receipts).encode(
            "utf-8"
        )
    if sum(map(len, files.values())) > 48_000_000:
        raise ValueError("Illustrated research package exceeds 48 MB.")
    manifest = {
        path: hashlib.sha256(data).hexdigest()
        for path, data in sorted(files.items())
    }
    files["manifest.json"] = json.dumps(
        manifest, sort_keys=True, indent=2
    ).encode("utf-8")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return out.getvalue()


def illustrated_markdown(document, receipts):
    """Scientific structure is deterministic; measured facts are not LLM prose."""
    title = _text(document["title"])
    lines = [
        "# " + title,
        "",
        "## Abstract",
        "",
        "This approved research run completed "
        + str(sum(s["status"] == "completed" for s in document["sections"]))
        + " scientific steps and produced "
        + str(sum(r.get("status") == "rendered" for r in receipts))
        + " evidence-bound figures. Numerical results and scientific scope are documented below.",
        "",
        "## Methodology",
        "",
        "Question: " + _text(document["context"].get("question", "")),
        "",
        "Study area, inputs, methods and dependencies were frozen at approval. "
        "Visualizations preserve source data support and coordinate references; sampled or aggregated displays are explicitly labelled.",
        "",
    ]
    summary = []
    for section in document["sections"]:
        if section["status"] == "completed":
            from .research_plan import GATE_METRICS
            from .research_figure_style import human_label

            metrics = section["metrics"]
            selected = [
                f"{human_label(k)}: {v:.6g}"
                for k, v in sorted(metrics.items())
                if k in GATE_METRICS.get(section["tool"], set())
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
            ]
            if selected:
                summary.append(
                    "- "
                    + _text(section["tool"].replace("_", " ").capitalize())
                    + ": "
                    + _text("; ".join(selected))
                )
    lines[6:6] = ["", *summary, ""]
    for role, asset in document["context"].get("assets", {}).items():
        lines.append(
            "- Input "
            + _text(role)
            + ": "
            + _text(asset.get("id", ""))
            + "; SHA-256: "
            + _text(asset.get("sha256", ""))
        )
    for step in document["plan"]["steps"]:
        lines.append(
            "- "
            + _text(step["id"])
            + ": "
            + _text(step["tool"])
            + "; parameters: "
            + _text(step["params"])
        )
    lines.extend(["", "## Results", ""])
    # Keep the existing report intact as the auditable metric record.
    detailed = markdown_report(document).splitlines()[2:]
    lines.extend(
        ("### " + line[3:] if line.startswith("## ") else line)
        for line in detailed
    )
    lines.extend(["", "## Scientific figures", ""])
    if document["plan"].get("figure_policy") == "professional":
        from .research_figure_catalog import figure_inventory

        inventory = figure_inventory(receipts)
        lines.extend(
            [
                "Professional spatial-first publication inventory: "
                + str(inventory["thematic_map"])
                + " thematic maps; "
                + str(inventory["spatial_composite"])
                + " spatial composites; "
                + str(inventory["scientific_statistic"])
                + " scientific statistical figures. "
                + "Only verified source fields are plotted; scalar-only tools retain non-spatial evidence.",
                "",
            ]
        )
    for i, receipt in enumerate(receipts, 1):
        if receipt.get("status") == "not_applicable":
            lines.extend(
                [
                    f"### Figure {i}. " + receipt["title"],
                    "",
                    "Not generated: " + _text(receipt["reason"]),
                    "",
                ]
            )
            continue
        lines.extend(
            [
                f"### Figure {i}. " + receipt["title"],
                "",
                f"![{receipt['title']}]({receipt['png']})",
                "",
                receipt["caption"],
                "",
                "Source step: "
                + _text(receipt["source_step"])
                + "; output SHA-256: "
                + receipt["source_output_sha256"],
                "",
                f"[Vector SVG]({receipt['svg']})",
                "",
            ]
        )
        data = receipt.get("data", {})
        cartography = data.get("cartography")
        if cartography:
            lines.extend(
                [
                    "- Coordinate reference: " + _text(cartography["crs"]),
                    "- Native cell size: "
                    + _text(
                        cartography.get("native_cell_size") or "not applicable"
                    ),
                    "- Map orientation: "
                    + _text(cartography.get("north") or "coordinate axes only"),
                    "",
                ]
            )
        summary = data.get("summary")
        if summary:
            q = summary["quantiles"]
            lines.extend(
                [
                    "| Population statistic | Value |",
                    "|---|---:|",
                    "| Count | " + str(summary["count"]) + " |",
                    "| Mean | " + f"{summary['mean']:.6g}" + " |",
                    "| Population SD | "
                    + f"{summary['population_sd']:.6g}"
                    + " |",
                    *[
                        "| " + key.upper() + " | " + f"{value:.6g}" + " |"
                        for key, value in q.items()
                    ],
                    "",
                ]
            )
        classes = data.get("slope_classes")
        if classes and receipt["kind"] == "slope_map":
            edges = classes["edges_deg"]
            area = classes.get("projected_area_m2", [])
            lines.extend(
                [
                    "Descriptive slope intervals (finite slope cells only):",
                    "",
                    "| Slope (°) | Cells | Share (%) | Projected cell area (m²) |",
                    "|---|---:|---:|---:|",
                    *[
                        f"| {a:g}–{b:g} | {n} | {percent:.3f} | {m2:,.2f} |"
                        for a, b, n, percent, m2 in zip(
                            edges[:-1],
                            edges[1:],
                            classes["counts"],
                            classes["percent"],
                            area,
                        )
                    ],
                    _text(classes.get("area_semantics", "")),
                    "",
                ]
            )
        quality = receipt.get("render_quality")
        if quality:
            lines.extend(
                [
                    "Rendering profile: "
                    + _text(quality["profile"])
                    + "; "
                    + " × ".join(map(str, quality["png_pixels"]))
                    + " px; "
                    + str(quality["dpi"])
                    + " dpi. Full-precision evidence is retained in JSON/CSV.",
                    "",
                ]
            )
    lines.extend(["## Discussion", ""])
    for section in document["sections"]:
        if section["status"] != "completed":
            continue
        m = section["metrics"]
        if section["tool"] == "terrain_summary" and all(
            k in m
            for k in (
                "elevation_min_m",
                "elevation_max_m",
                "elevation_mean_m",
                "mean_slope_deg",
                "maximum_slope_deg",
                "valid_pixels",
            )
        ):
            lines.extend(
                [
                    f"The recorded elevation population comprises {m['valid_pixels']:,} valid cells. "
                    f"Elevation ranges from {m['elevation_min_m']:.2f} to {m['elevation_max_m']:.2f} m "
                    f"(range {m['elevation_max_m']-m['elevation_min_m']:.2f} m; mean {m['elevation_mean_m']:.2f} m). "
                    f"Mean slope is {m['mean_slope_deg']:.2f}° and maximum slope is {m['maximum_slope_deg']:.2f}°. "
                    "The maximum describes a single recorded extremum, not the typical condition.",
                    "",
                ]
            )
        if section["tool"] == "terrain_morphology" and all(
            k in m
            for k in (
                "valid_pixels",
                "gradient_pixels",
                "directional_pixels",
                "aspect_resultant",
            )
        ):
            coverage = (
                100 * m["gradient_pixels"] / m["valid_pixels"]
                if m["valid_pixels"]
                else 0
            )
            lines.extend(
                [
                    f"Complete gradient neighborhoods cover {m['gradient_pixels']:,} of {m['valid_pixels']:,} valid elevation cells "
                    f"({coverage:.2f}%). Aspect describes {m['directional_pixels']:,} directional cells; "
                    f"the circular resultant length is {m['aspect_resultant']:.4f} (0 indicates dispersed directions; 1 indicates common direction). "
                    "These are descriptive statistics, not independent field accuracy estimates.",
                    "",
                ]
            )
    lines.extend(
        [
            "Interpret each figure with associated verified metrics, input support and tool-specific qualifications. "
            "Comparisons describe the approved data and methods; sensitivity or within-scene validation is not independent accuracy.",
            "",
            "## Limitations",
            "",
            _text(document["qualification"]),
            "Source semantics, coverage, sampling, calibration and resolution constrain interpretation. "
            "No independent field reference or causal conclusion is established by engineering validation alone.",
            "",
            "## Conclusion",
            "",
            "Applicable approved scientific steps completed. Rendered figures use verified source evidence; unexecuted branches are explicitly listed.",
            "",
            "## Reproducibility",
            "",
            "See report.json, metrics.csv, figures/receipts.json, evidence/ and manifest.json for the data identities, "
            "figure data receipts and per-file SHA-256 checksums.",
            "",
        ]
    )
    return "\n".join(lines)
