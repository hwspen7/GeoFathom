"""Qualify every atlas recipe using independently defined numerical spatial fixtures.

This is renderer/numerical fixture qualification, not a claim that each
physical source tool was executed at an independent real geographic site.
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
from collections import defaultdict
from hashlib import sha256
import json
import io
import xml.etree.ElementTree as ET
from PIL import Image
from pathlib import Path
import sys

import numpy as np
from orchestration.reproducibility import canonical_hash
from intelligence.research_atlas_catalog import ATLAS, FIELDS
from intelligence.research_figures import capture_morphology, render
from intelligence.research_preview import make_preview
from intelligence.research_figure_renderers import capture_cloud


def fixtures():
    from pyproj import Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform
    from terrain.professional import derivatives

    h, w = 33, 37
    y, x = np.indices((h, w), dtype=float)
    z = (
        120.0
        + 0.7 * x
        + 0.4 * y
        + 12 * np.sin(x / 5) * np.cos(y / 7)
        + 0.025 * (x - 15) ** 2
    )
    valid = np.ones(z.shape, bool)
    valid[14, 16] = False
    z[~valid] = np.nan
    grid = {
        "shape": [h, w],
        "affine": [10.0, 0.0, 500000.0, 0.0, -10.0, 2700000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }
    reverse = Transformer.from_crs(
        grid["crs"], "EPSG:4326", always_xy=True
    ).transform
    area = mapping(
        transform(
            reverse, box(500000, 2700000 - h * 10, 500000 + w * 10, 2700000)
        )
    )
    result = {}
    d = derivatives(z, valid, 10.0, 10.0, "horn")
    slope = d["slope_map"]
    aspect = d["aspect_map"]
    metrics = {
        "gradient_pixels": int(np.isfinite(slope).sum()),
        "directional_pixels": int(np.isfinite(aspect).sum()),
        "mean_slope_deg": float(np.nanmean(slope)),
        "maximum_slope_deg": float(np.nanmax(slope)),
        "valid_pixels": int(valid.sum()),
        "mean_tri_m": float(np.nanmean(d["tri"])),
        "mean_tpi_m": float(np.nanmean(d["tpi"])),
        "mean_laplacian_per_m": float(np.nanmean(d["curvature"])),
    }
    morphology = {
        "valid_pixels": int(valid.sum()),
        "support_sha256": canonical_hash(
            {**grid, "mask": np.packbits(valid).tobytes().hex()}
        ),
        "figure_data": capture_morphology(z, valid, slope, aspect, grid),
    }
    result["terrain_morphology"] = (morphology, metrics)
    for i, (field, (tool, quantity, selector, unit)) in enumerate(
        FIELDS.items()
    ):
        if selector.startswith("terrain:"):
            continue
        a = (np.sin(x / 5) + np.cos(y / 6) + 0.03 * x + 0.01 * y) * (1 + i / 20)
        if field in (
            "contributing_area",
            "hand",
            "water_depth",
            "fusion_uncertainty",
            "kriging_uncertainty",
            "forecast_uncertainty",
            "runoff_depth",
        ):
            a = np.abs(a) + 0.01
        if field in ("sar_coherence", "absorption"):
            a = (a - a.min()) / (a.max() - a.min())
        a[~valid] = np.nan
        p = make_preview(
            a,
            grid,
            quantity,
            unit or ("m²" if field == "contributing_area" else "unitless"),
        )
        if tool not in result:
            result[tool] = ({}, {"valid_pixels": int(valid.sum())})
        r, _ = result[tool]
        if selector == "preview":
            r["preview"] = p
        else:
            r.setdefault("figure_fields", {})[selector.split(":", 1)[1]] = p
    from intelligence.research_atlas_evidence import capture_frames
    from intelligence.research_preview import native_preview_values

    r, m = result["optical_change"]
    delta = native_preview_values(r["preview"], m["valid_pixels"])
    before = np.where(valid, 0.2 + 0.001 * x, np.nan)
    # Rebind exact change to the independently declared pair.
    after = before + delta
    r["preview"] = make_preview(
        after - before, grid, "Optical index change", "index"
    )
    r["atlas_frames"] = capture_frames(
        [before, after], grid, ["Before", "After"], unit="index"
    )
    r, m = result["raster_forecast"]
    pred = native_preview_values(r["preview"], m["valid_pixels"])
    r["atlas_frames"] = capture_frames(
        [pred - 3, pred - 2, pred - 1, pred],
        grid,
        [
            "Observed day 0",
            "Observed day 10",
            "Observed day 20",
            "Forecast day 30",
        ],
        times=[0, 10, 20, 30],
        unit=r["preview"]["unit"],
    )
    basin = np.where(valid, (x > 18).astype(float), np.nan)
    result["hydrology_network"] = (
        {
            "preview": make_preview(
                basin, grid, "Dominant basin membership", "fraction"
            ),
            "figure_fields": {
                "stream_order": make_preview(
                    np.where(valid, np.where(x > 18, 1.0, 0.0), np.nan),
                    grid,
                    "Strahler order",
                    "order",
                )
            },
        },
        {"valid_pixels": int(valid.sum())},
    )
    # Actual numerical kernels produce these evidence fields; assumptions
    # are explicitly synthetic, not measured geographic accuracy.
    from intelligence.research_nature_experiments import uncertainty, sensitivity
    from intelligence.research_hazards import execute as hazard

    n = int(valid.sum())
    result["terrain_uncertainty"] = (
        uncertainty(
            z,
            valid,
            10.0,
            10.0,
            {
                "sigma_m": 0.5,
                "samples": 20,
                "seed": 42,
                "error_model": "independent",
                "correlation_length_m": 10.0,
            },
            lambda: None,
            grid=grid,
        ),
        {"valid_pixels": n},
    )
    result["hydrology_sensitivity"] = (
        sensitivity(
            z,
            valid,
            10.0,
            10.0,
            {"conditioning": "fill", "mfd_exponent": 1.1, "stream_cells": 10},
            lambda: None,
            grid=grid,
        ),
        {"valid_pixels": n},
    )
    result["hydrology_runoff_scenario"] = (
        hazard(
            "hydrology_runoff_scenario",
            z,
            valid,
            10.0,
            10.0,
            {"conditioning": "fill", "rainfall_mm": 50.0, "curve_number": 75.0},
            lambda: None,
            grid=grid,
        ),
        {"valid_pixels": n},
    )
    features = []
    for i in range(1, 8):
        geom = mapping(
            transform(
                reverse,
                box(
                    500000 + i * 35,
                    2699710 + i * 20,
                    500010 + i * 35,
                    2699720 + i * 20,
                ),
            )
        )
        features.append({"type": "Feature", "geometry": geom, "properties": {}})
    result["building_extraction"] = ({"features": features}, {})
    result["spatial_select"] = ({"results": features}, {})
    points = np.column_stack(
        (500000 + x[valid] * 10, 2700000 - y[valid] * 10, z[valid])
    )
    result["lidar_quality"] = (
        {"cloud_figure_data": {"point_map": capture_cloud(points, 32650)}},
        {"input_points": len(points)},
    )
    from intelligence.research_spatial_extensions import surface, horizon, variogram, persistence

    result["terrain_surface_geometry"] = (
        surface(z, valid, 10.0, 10.0, grid, lambda: None),
        {"valid_pixels": n},
    )
    result["terrain_horizon"] = (
        horizon(z, valid, 10.0, 10.0, grid, 2, lambda: None),
        {"valid_pixels": n},
    )
    result["raster_variogram"] = (
        variogram(z, valid, 10.0, 10.0, grid, "m", 4, lambda: None),
        {"valid_pixels": n},
    )
    stack = np.stack([z - 130, z - 135, z - 125, z - 145])
    result["raster_temporal_persistence"] = (
        persistence(
            stack,
            valid,
            grid,
            [0.0, 10.0, 20.0, 40.0],
            0.0,
            "at_or_above",
            lambda: None,
        ),
        {"valid_pixels": n},
    )
    return area, result


def fixture_document(tool, area, result, metrics, kinds):
    return {
        "plan": {
            "figure_policy": "selected",
            "steps": [
                {
                    "id": "atlas",
                    "tool": tool,
                    "params": {"gradient_method": "horn"}
                    if tool == "terrain_morphology"
                    else {},
                }
            ],
            "figures": [
                {"kind": kind, "source_step": "atlas"} for kind in kinds
            ],
        },
        "complete": True,
        "status": "completed",
        "context": {"area": area},
        "sections": [
            {
                "step": "atlas",
                "tool": tool,
                "status": "completed",
                "verification": "contract_and_input_identity_checked",
                "output_sha256": canonical_hash(result),
                "metrics": metrics,
            }
        ],
    }


def qualify(output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    area, fixtures_by_tool = fixtures()
    by_tool = defaultdict(list)
    for kind, (tool, *_) in ATLAS.items():
        by_tool[tool].append(kind)
    rows = []
    errors = []
    for tool, kinds in by_tool.items():
        result, metrics = fixtures_by_tool[tool]
        for i in range(0, len(kinds), 5):
            batch = kinds[i : i + 5]

            # Bounded production renderer; if one fails, isolate it so the
            # failure report identifies every affected recipe.
            def one(items):
                doc = fixture_document(tool, area, result, metrics, items)
                before = canonical_hash(result)
                files, receipts = render(
                    doc, {"atlas": result}, transparent_variants=True
                )
                if canonical_hash(result) != before:
                    raise ValueError("Renderer mutated scientific evidence")
                if len(receipts) != len(items) or {
                    r["kind"] for r in receipts
                } != set(items):
                    raise ValueError("Missing or duplicate renderer receipts")
                batch_rows = []
                for r in receipts:
                    if (
                        r["status"] != "rendered"
                        or r["source_output_sha256"] != before
                    ):
                        raise ValueError(
                            "Figure is not rendered from verified source evidence"
                        )
                    json.dumps(r, allow_nan=False)
                    with Image.open(io.BytesIO(files[r["png"]])) as image:
                        if image.format != "PNG" or min(image.size) <= 0:
                            raise ValueError("Invalid PNG")
                        image.load()
                    if (
                        ET.fromstring(files[r["svg"]]).tag
                        != "{http://www.w3.org/2000/svg}svg"
                    ):
                        raise ValueError("Invalid SVG root")
                    batch_rows.append(
                        {
                            "kind": r["kind"],
                            "source_tool": tool,
                            "fixture": "deterministic_spatial_numeric_fixture",
                            "source_output_sha256": before,
                            "render_quality": r["render_quality"],
                            "png_sha256": sha256(files[r["png"]]).hexdigest(),
                            "svg_sha256": sha256(files[r["svg"]]).hexdigest(),
                            "transparent_png_sha256": sha256(
                                files[r["transparent_png"]]
                            ).hexdigest(),
                            "transparent_svg_sha256": sha256(
                                files[r["transparent_svg"]]
                            ).hexdigest(),
                        }
                    )
                rows.extend(batch_rows)

            try:
                one(batch)
            except Exception:
                for kind in batch:
                    try:
                        one([kind])
                    except Exception as error:
                        errors.append({"kind": kind, "error": str(error)})
        print(tool, len(kinds), "recipes checked", flush=True)
    seen = {r["kind"] for r in rows}
    missing = sorted(set(ATLAS) - seen)
    passed = not errors and not missing and len(rows) == len(ATLAS)
    report = {
        "passed": passed,
        "registered_recipes": len(ATLAS),
        "qualified_recipes": len(seen),
        "missing": missing,
        "errors": errors,
        "evidence": rows,
        "scope": "Every atlas recipe rendered by the production figure renderer on deterministic spatial fixtures. Not independent source-tool accuracy or real geographic validation.",
    }
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        "SCIENTIFIC ATLAS:",
        len(seen),
        "/",
        len(ATLAS),
        "PASS" if passed else "FAIL",
        flush=True,
    )
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="build/scientific-atlas-qualification.json"
    )
    args = parser.parse_args()
    return qualify(args.output)


if __name__ == "__main__":
    sys.exit(main())
