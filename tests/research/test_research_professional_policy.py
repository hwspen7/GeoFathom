"""Professional spatial-first publication contract and actual kernel rendering."""

import pytest
from intelligence.research_figure_catalog import (
    DEFAULTS,
    PROFESSIONAL_DEFAULTS,
    REGISTRY,
    figure_category,
    figure_inventory,
    planning_registry,
    resolved_specs,
)
from intelligence.research_plan import Plan, TOOLS
from intelligence.research_publication import requested


def test_professional_exact_tool_coverage_and_nonredundancy():
    assert set(PROFESSIONAL_DEFAULTS) == set(DEFAULTS) == set(TOOLS)
    assert all(
        1 <= len(kinds) <= 3 and len(set(kinds)) == len(kinds)
        for kinds in PROFESSIONAL_DEFAULTS.values()
    )
    for tool, kinds in PROFESSIONAL_DEFAULTS.items():
        assert all(REGISTRY[k][0] == tool for k in kinds)
    spatial = {
        tool
        for tool, kinds in PROFESSIONAL_DEFAULTS.items()
        if any(figure_category(k) != "scientific_statistic" for k in kinds)
    }
    assert len(spatial) >= 30
    for tool in (
        "terrain_morphology",
        "hydrology_network",
        "landcover_transition",
        "raster_trend",
        "raster_forecast",
        "raster_temporal_inference",
        "raster_temporal_persistence",
        "lidar_quality",
        "sar_coherence",
    ):
        assert tool in spatial


def test_policy_preserves_legacy_and_explicit_figure_identity():
    base = {
        "title": "Terrain science",
        "steps": [{"id": "m", "tool": "terrain_morphology"}],
    }
    old = Plan.model_validate({**base, "figure_policy": "all_steps"})
    new = Plan.model_validate(
        {
            **base,
            "figure_policy": "professional",
            "figures": [
                {"kind": "atlas_terrain_surface_mesh", "source_step": "m"}
            ],
        }
    )
    assert [
        x["kind"] for x in resolved_specs(old.model_dump(mode="json"))
    ] == DEFAULTS["terrain_morphology"]
    kinds = [x["kind"] for x in resolved_specs(new.model_dump(mode="json"))]
    assert len(kinds) == len(set(kinds)) == 3
    assert set(kinds) == set(PROFESSIONAL_DEFAULTS["terrain_morphology"])
    assert requested(new.model_dump(mode="json"))
    assert "atlas_terrain_surface_mesh" in planning_registry(
        "terrain report", {"terrain_morphology"}
    )


def test_figure_inventory_distinguishes_maps_from_statistical_matrices():
    receipts = [
        {"kind": "elevation_map", "status": "rendered"},
        {"kind": "atlas_terrain_surface_mesh", "status": "rendered"},
        {"kind": "native_terrain_elevation_range", "status": "rendered"},
        {"kind": "native_trend_sen_map", "status": "not_applicable"},
    ]
    assert figure_inventory(receipts) == {
        "rendered": 3,
        "thematic_map": 1,
        "spatial_composite": 1,
        "scientific_statistic": 1,
        "not_applicable": 1,
    }
    assert (
        figure_category("landcover_transition_matrix") == "scientific_statistic"
    )


@pytest.mark.parametrize(
    "tool",
    [
        "terrain_morphology",
        "hydrology_flow",
        "hydrology_network",
        "optical_profile",
        "sar_coherence",
        "sensor_fusion",
        "raster_kriging",
        "lidar_quality",
    ],
)
def test_professional_real_kernel_fixture_render(tool, tmp_path):
    from tooling.qualify_scientific_atlas import fixtures, fixture_document
    from intelligence.research_figures import render
    from orchestration.reproducibility import canonical_hash

    area, source = fixtures()
    result, metrics = source[tool]
    if tool == "hydrology_network":
        # The atlas fixture's basin illustration has no actual D8 receiver
        # graph. Execute the real DEM network kernel instead of inventing one.
        import numpy as np
        import rasterio
        from rasterio.transform import Affine
        from intelligence.research_nature import execute

        morphology, _ = source["terrain_morphology"]
        packed = morphology["figure_data"]
        grid = packed["grid"]
        # Use a deterministic numerical DEM, not fabricated network edges.
        y, x = np.indices(grid["shape"], dtype=float)
        z = (
            120.0
            + 0.7 * x
            + 0.4 * y
            + 12 * np.sin(x / 5) * np.cos(y / 7)
            + 0.025 * (x - 15) ** 2
        )
        path = tmp_path / "network-dem.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=z.shape[1],
            height=z.shape[0],
            count=1,
            dtype="float64",
            crs=grid["crs"],
            transform=Affine(*grid["affine"][:6]),
        ) as ds:
            ds.write(z, 1)
        result = execute(
            path,
            {
                "operation": tool,
                "geometry": area,
                "max_pixels": 10000,
                "memory_mb": 128,
                "options": {
                    "conditioning": "fill",
                    "stream_cells": 10,
                    "order_scheme": "strahler",
                },
            },
            lambda: None,
        )
        metrics = {
            k: v for k, v in result.items() if isinstance(v, (float, int))
        }
    doc = fixture_document(tool, area, result, metrics, [])
    doc["plan"]["figure_policy"] = "professional"
    before = canonical_hash(result)
    files, receipts = render(doc, {"atlas": result})
    assert canonical_hash(result) == before
    assert len(files) == 2 * len(PROFESSIONAL_DEFAULTS[tool])
    assert all(
        r["status"] == "rendered" and r["source_output_sha256"] == before
        for r in receipts
    )
    assert (
        figure_inventory(receipts)["thematic_map"]
        + figure_inventory(receipts)["spatial_composite"]
        >= 1
    )
