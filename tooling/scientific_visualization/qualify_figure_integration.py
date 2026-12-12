"""Gate the union of the three independently rendered figure families."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
import re
from pathlib import Path

from intelligence.research_figure_catalog import REGISTRY, LEGACY_REGISTRY, ATLAS, NATIVE
from intelligence.research_figure_selection import ranked
from intelligence.research_figure_catalog import public_registry


def read_one(root, name):
    paths = list(root.rglob(name))
    if len(paths) != 1:
        raise ValueError("Exactly one qualification artifact required: " + name)
    return json.loads(paths[0].read_text(encoding="utf-8"))


def verify(root):
    families = (
        ("legacy", LEGACY_REGISTRY, "research-figure-qualification.json"),
        ("native", NATIVE, "native-figure-qualification.json"),
        ("atlas", ATLAS, "scientific-atlas-qualification.json"),
    )
    rows = []
    errors = []
    qualified = set()
    for label, registry, name in families:
        try:
            report = read_one(root, name)
            evidence = report["evidence"]
            ids = [r["kind"] for r in evidence]
            if (
                report.get("passed") is not True
                or len(ids) != len(set(ids))
                or set(ids) != set(registry)
            ):
                raise ValueError(
                    "Incomplete or duplicate "
                    + label
                    + " rendered figure evidence"
                )
            for row in evidence:
                from intelligence.research_figure_layout import PROFILE as LAYOUT_PROFILE, _contained, _overlap

                kind = row["kind"]
                layout = row.get("render_quality", {}).get("external_layout")
                if not layout or layout.get("profile") != LAYOUT_PROFILE:
                    raise ValueError("Missing external layout proof: " + kind)
                w, h = layout["canvas_inches"]
                if any(
                    not _contained(e["bounds_inches"], w, h)
                    or any(
                        _overlap(e["bounds_inches"], frame)
                        for frame in layout["map_frames_inches"]
                    )
                    for e in layout["auxiliary_elements"]
                ):
                    raise ValueError(
                        "Overlapping or clipped map furniture: " + kind
                    )
                if (
                    row.get("source_tool", REGISTRY[kind][0])
                    != REGISTRY[kind][0]
                ):
                    raise ValueError("Figure source mismatch: " + kind)
                transparency = row.get("render_quality", {}).get(
                    "transparency", {}
                )
                if (
                    transparency.get("profile") != "transparent-publication-1"
                    or not transparency.get("png_clear_pixels")
                    or not transparency.get("png_visible_pixels")
                ):
                    raise ValueError(
                        "Missing transparent publication proof: " + kind
                    )
                for key in (
                    "source_output_sha256",
                    "png_sha256",
                    "svg_sha256",
                    "transparent_png_sha256",
                    "transparent_svg_sha256",
                ):
                    if not re.fullmatch(r"[0-9a-f]{64}", row.get(key, "")):
                        raise ValueError(
                            "Invalid figure digest: " + kind + "/" + key
                        )
            qualified.update(ids)
            rows.extend(evidence)
        except (ValueError, KeyError, TypeError, OSError) as error:
            errors.append({"family": label, "detail": str(error)})
    eligible = set(
        k
        for k, row in public_registry().items()
        if row["eligible_in_professional_selection"]
    )
    indexed = {k for k, _ in ranked("")}
    if eligible != set(REGISTRY) or indexed != set(REGISTRY):
        errors.append(
            {
                "family": "selection",
                "detail": "Full professional eligibility or retrieval differs from registry",
            }
        )
    missing = sorted(set(REGISTRY) - qualified)
    return {
        "schema": "geofathom-figure-integration-1",
        "passed": not errors and not missing,
        "registered": len(REGISTRY),
        "professional_eligible": len(eligible),
        "indexed": len(indexed),
        "rendered_and_verified": len(qualified),
        "missing": missing,
        "errors": errors,
        "evidence": rows,
        "scope": "Production rendering on numerical/kernel qualification fixtures plus exact catalog coverage. Not independent real-world accuracy.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = verify(a.artifacts)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        "FULL FIGURE INTEGRATION:",
        result["rendered_and_verified"],
        "/",
        result["registered"],
        "PASS" if result["passed"] else "FAIL",
    )
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
