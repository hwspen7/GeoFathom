"""Exact spatial numerical invariants and integration of the scientific atlas."""

import numpy as np
import pytest

from intelligence.research_atlas import analyze, SpatialSupportError
from intelligence.research_atlas_catalog import ATLAS, FIELDS, OPERATORS, CURATED
from intelligence.research_figure_catalog import LEGACY_REGISTRY, REGISTRY, DEFAULTS, resolved_specs, planning_registry
from tooling.qualify_scientific_atlas import fixtures, fixture_document


def grid(a):
    return {
        "shape": list(a.shape),
        "affine": [2.0, 0.0, 500000.0, 0.0, -3.0, 2700000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }


def test_atlas_catalog_unique_semantic_recipes_and_legacy_contracts():
    from intelligence.research_atlas_catalog import PUBLICATION

    assert len(PUBLICATION) == 274 and len(ATLAS) == 774
    assert len(REGISTRY) == 968
    assert len(FIELDS) == 24 and len(OPERATORS) == 20
    assert (
        len(ATLAS)
        == len(set(ATLAS))
        == len(set((v[2], v[3], v[0]) for v in ATLAS.values()))
    )
    assert not set(ATLAS) & set(LEGACY_REGISTRY)
    from intelligence.research_native_catalog import NATIVE

    assert set(REGISTRY) == set(ATLAS) | set(LEGACY_REGISTRY) | set(NATIVE)
    from intelligence.research_native_catalog import NEW_DEFAULTS

    assert {k for v in DEFAULTS.values() for k in v} == set(
        LEGACY_REGISTRY
    ) | set(NEW_DEFAULTS.values())
    assert all(
        ATLAS[k][0] == tool for tool, kinds in CURATED.items() for k in kinds
    )
    assert resolved_specs(
        {
            "steps": [{"id": "a", "tool": "measure"}],
            "figure_policy": "all_steps",
        }
    ) == [{"kind": "study_area_map", "source_step": "a"}]
    explicit = "atlas_elevation_local_mad"
    assert explicit in planning_registry(
        "Render " + explicit, {"terrain_morphology"}
    )
    from intelligence.research_plan import Plan
    from intelligence.research_protocol import typed_schema

    plan = Plan.model_validate(
        {
            "title": "Atlas",
            "steps": [{"id": "a", "tool": "terrain_morphology"}],
            "figures": [{"kind": explicit, "source_step": "a"}],
        }
    )
    assert plan.figures[0].kind == explicit
    small = planning_registry("Render " + explicit, {"terrain_morphology"})
    schema = typed_schema(
        Plan, allowed_tools={"terrain_morphology"}, figure_kinds=small
    )
    assert set(
        schema["$defs"]["FigureRequest"]["properties"]["kind"]["enum"]
    ) == set(small)
    with pytest.raises(ValueError, match="registered scientific source"):
        Plan.model_validate(
            {
                "title": "Wrong source",
                "steps": [{"id": "a", "tool": "measure"}],
                "figures": [{"kind": explicit, "source_step": "a"}],
            }
        )


@pytest.mark.parametrize("op", list(OPERATORS))
def test_spatial_operators_support_and_exact_plane(op):
    y, x = np.indices((25, 29), dtype=float)
    a = 10 + 2 * x + 3 * y
    a[12, 13] = np.nan
    out, meta = analyze(a, grid(a), op)
    assert (
        out.shape == a.shape and meta["valid_pixels"] == np.isfinite(out).sum()
    )
    assert np.isnan(out[12, 13])
    if op in (
        "gradient",
        "east_derivative",
        "north_derivative",
        "laplace",
        "mean_residual",
        "median_residual",
        "multiscale",
    ):
        expected = {
            "gradient": np.sqrt(2),
            "east_derivative": 1.0,
            "north_derivative": -1.0,
            "laplace": 0.0,
            "mean_residual": 0.0,
            "median_residual": 0.0,
            "multiscale": 0.0,
        }[op]
        np.testing.assert_allclose(out[np.isfinite(out)], expected, atol=1e-12)
    if op == "local_sd":
        expected = np.std(
            (
                2 * np.arange(-2, 3)[None, :] + 3 * np.arange(-2, 3)[:, None]
            ).ravel()
        )
        np.testing.assert_allclose(out[np.isfinite(out)], expected, atol=1e-12)


def test_percentile_ties_and_connected_tail_areas():
    a = np.ones((9, 9))
    a[0, 0] = 0
    a[-1, -1] = 2
    out, _ = analyze(a, grid(a), "percentile")
    assert out[4, 4] == 50 and out[0, 0] < 50 < out[-1, -1]
    b = np.arange(100.0, dtype=float).reshape(10, 10)
    result, meta = analyze(b, grid(b), "tail_patches")
    assert meta["low_patches"] == meta["high_patches"] == 1
    assert (result[0] == -60).all() and (result[-1] == 60).all()
    with pytest.raises(SpatialSupportError):
        analyze(np.ones((3, 3)), grid(np.ones((3, 3))), "local_moran")


def test_multiscale_masks_and_window_seam():
    rng = np.random.default_rng(19)
    a = rng.normal(size=(150, 151))
    a[126, 127] = np.nan
    out, meta = analyze(a, grid(a), "local_iqr")
    for y, x in ((125, 123), (129, 130), (130, 129), (127, 130), (60, 70)):
        v = a[y - 2 : y + 3, x - 2 : x + 3]
        if np.isfinite(v).all():
            assert out[y, x] == pytest.approx(
                np.quantile(v, 0.75) - np.quantile(v, 0.25)
            )
        else:
            assert np.isnan(out[y, x])


@pytest.mark.parametrize(
    "tool,kinds",
    [
        (
            "terrain_morphology",
            [
                "atlas_terrain_geomorphology_plate",
                "atlas_terrain_relief_contours",
                "atlas_terrain_aspect_sectors",
                "atlas_terrain_3d",
                "atlas_elevation_multiscale",
            ],
        ),
        (
            "hydrology_flow",
            [
                "atlas_contributing_area_tail_patches",
                "atlas_contributing_area_profiles",
            ],
        ),
        ("sensor_fusion", ["atlas_fusion_uncertainty_local_mad"]),
        (
            "building_extraction",
            [
                "atlas_building_centroid_density",
                "atlas_building_footprint_area",
            ],
        ),
        ("lidar_quality", ["atlas_lidar_3d", "atlas_lidar_east_section"]),
    ],
)
def test_real_renderer_atlas_png_svg_and_evidence_binding(tool, kinds):
    from intelligence.research_figures import render
    from orchestration.reproducibility import canonical_hash

    area, all_results = fixtures()
    result, metrics = all_results[tool]
    doc = fixture_document(tool, area, result, metrics, kinds)
    before = canonical_hash(result)
    files, receipts = render(doc, {"atlas": result})
    assert canonical_hash(result) == before and len(receipts) == len(kinds)
    for r in receipts:
        assert r["source_output_sha256"] == before and r["status"] == "rendered"
        assert (
            files[r["png"]].startswith(b"\x89PNG\r\n\x1a\n")
            and b"<svg" in files[r["svg"]]
        )
    doc["sections"][0]["output_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from verified evidence"):
        render(doc, {"atlas": result})


def test_actual_ensemble_and_routing_spatial_evidence():
    from intelligence.research_preview import native_preview_values

    area, results = fixtures()
    for tool, keys in (
        ("terrain_uncertainty", ("slope_error_mean", "slope_error_sd")),
        (
            "hydrology_sensitivity",
            ("routing_d8_dinf", "routing_d8_mfd", "routing_dinf_mfd"),
        ),
        ("hydrology_runoff_scenario", ("contributing_volume",)),
    ):
        result, metrics = results[tool]
        for key in keys:
            a = native_preview_values(
                result["figure_fields"][key], metrics["valid_pixels"]
            )
            assert np.isfinite(a).any()
            if key in ("slope_error_sd", "contributing_volume"):
                assert np.nanmin(a) >= 0
        if tool == "hydrology_sensitivity":
            f = result["figure_fields"]
            a, b, c = (
                native_preview_values(f[key], metrics["valid_pixels"])
                for key in keys
            )
            np.testing.assert_allclose(a + c, b, atol=1e-12, equal_nan=True)


def test_composite_mesh_never_bridges_invalid_cells():
    from intelligence.research_atlas_composition import mesh_faces, bivariate_classes

    a = np.arange(100.0, dtype=float).reshape(10, 10)
    a[4, 4] = np.nan
    faces, stride = mesh_faces(a, grid(a), max_faces=16)
    assert len(faces) <= 16 and stride >= 2
    for face in faces:
        x = np.rint((face[:, 0] - 500000) / 2 - 0.5).astype(int)
        y = np.rint((2700000 - face[:, 1]) / 3 - 0.5).astype(int)
        assert np.isfinite(
            a[y.min() : y.max() + 1, x.min() : x.max() + 1]
        ).all()
    classes, meta = bivariate_classes(a, a[::-1])
    assert sum(meta["class_counts"]) == np.isfinite(classes).sum() == 98
    flat = np.ones((3, 3))
    classes, meta = bivariate_classes(flat, flat)
    assert np.all(classes == 4) and meta["class_counts"][4] == 9


@pytest.mark.parametrize(
    "tool",
    [
        "terrain_morphology",
        "hydrology_network",
        "sensor_fusion",
        "raster_kriging",
        "raster_forecast",
        "optical_change",
    ],
)
def test_composite_recipes_render_verified_spatial_fields(tool):
    from intelligence.research_atlas_catalog import COMPOSITE
    from intelligence.research_figures import render
    from orchestration.reproducibility import canonical_hash

    area, all_results = fixtures()
    result, metrics = all_results[tool]
    kinds = [k for k, v in COMPOSITE.items() if v[0] == tool]
    doc = fixture_document(tool, area, result, metrics, kinds)
    before = canonical_hash(result)
    files, receipts = render(doc, {"atlas": result})
    assert canonical_hash(result) == before
    assert len(receipts) == len(kinds)
    for r in receipts:
        assert r["status"] == "rendered" and r["source_output_sha256"] == before
        assert files[r["png"]].startswith(b"\x89PNG\r\n\x1a\n")
        assert b"<svg" in files[r["svg"]]


def test_temporal_atlas_evidence_common_support_and_invalid_dates():
    from intelligence.research_atlas_evidence import capture_frames, read_frames

    a = np.arange(64.0, dtype=float).reshape(8, 8)
    b = a.copy() + 1
    b[2, 3] = np.nan
    receipt = capture_frames(
        [a, b], grid(a), ["Observed", "Forecast"], times=[10, 20], unit="m"
    )
    fields, g = read_frames(receipt, 64)
    assert np.isfinite(fields[0]).sum() == 63 and np.isnan(fields[0][2, 3])
    assert np.all((fields[1] - fields[0])[np.isfinite(fields[0])] == 1)
    with pytest.raises(ValueError, match="times"):
        capture_frames([a, b], grid(a), ["A", "B"], times=[20, 10], unit="m")
    receipt["common_pixels"] = 64
    with pytest.raises(ValueError, match="support"):
        read_frames(receipt, 64)


@pytest.mark.parametrize(
    "width,height",
    [(370.0, 330.0), (17000.0, 12000.0), (100000.0, 0.01), (1.0, 1.0)],
)
def test_density_grid_uses_bounded_standard_scale(width, height):
    from intelligence.research_atlas import density_grid

    size, nx, ny = density_grid(width, height)
    assert nx * ny <= 100000 and nx <= 40 and ny <= 40
    assert nx * size >= width and ny * size >= height
    assert size >= 1


def test_receipt_metadata_is_strict_json():
    import json
    from intelligence.research_figures import json_plot_data

    raw = {
        "window": [np.int64(1), np.int64(2)],
        "value": np.float64(0.5),
        "flag": np.bool_(True),
    }
    assert json.loads(json.dumps(json_plot_data(raw), allow_nan=False)) == {
        "window": [1, 2],
        "value": 0.5,
        "flag": True,
    }
    with pytest.raises(ValueError):
        json_plot_data({"bad": np.float64(np.nan)})
    with pytest.raises(TypeError):
        json_plot_data({"bad": np.ones(2)})


def test_terrain_permutation_budget_is_explicit_and_cancellable():
    from analysis.science_raster import permutation_stat

    a = np.arange(100.0, dtype=float).reshape(10, 10)
    calls = []
    r = permutation_stat(
        a,
        "global_moran",
        9,
        42,
        work_budget=125_000_000,
        check=lambda: calls.append(1),
    )
    assert (
        len(calls) == 9 and r["valid_cells"] == 100 and r["permutations"] == 9
    )
    assert r == permutation_stat(a, "global_moran", 9, 42)
    with pytest.raises(ValueError, match="budget"):
        permutation_stat(a, "global_moran", 9, 42, work_budget=1)
