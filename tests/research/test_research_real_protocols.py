"""Contract and provenance tests for the reviewed real-data campaign."""

import json
from hashlib import sha256
import pytest
from intelligence.research_real_protocols import PROFILES, catalog, plan_for
from intelligence.research_plan import TOOLS, ResearchContext
from intelligence.research_intelligence import capabilities, input_requirements
from tooling.research_real_campaign import ROLES, aggregate, copy_stream, load_manifest

AREA = {
    "type": "Polygon",
    "coordinates": [
        [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01], [0.0, 0.0]]
    ],
}
PARAMS = {
    "lidar_covariance_change": {
        "horizontal_sigma_m": 0.1,
        "vertical_sigma_m": 0.1,
        "registration_sigma_m": 0.1,
    },
    "raster_kriging": {"range_m": 100.0, "sill": 1.0},
    "sensor_fusion": {"correlation": 0.2},
    "raster_seasonal_break": {"period": 365.25},
    "raster_temporal_persistence": {"threshold": 0.3},
}


def context(profile):
    ctx = {
        "area": AREA,
        "dem_meters_confirmed": True,
        "reference_complete_confirmed": True,
        "network_topology_confirmed": True,
        "model_ids": ["reviewed-model"],
        "spectral_bands": {"index": "ndvi", "first_band": 2, "second_band": 1},
        "full_image_spectral_confirmed": True,
        "optical_config": {
            "bands": {"red": 1, "nir": 2},
            "reflectance_confirmed": True,
            "clear_attested": True,
        },
    }
    for i, role in enumerate(ROLES[profile]):
        if role != "vector":
            ctx[role + "_id"] = "00000000-0000-4000-8000-" + str(i + 1).zfill(
                12
            )
    mode = (
        "categorical"
        if profile
        in (
            "categorical",
            "categorical_pair",
            "categorical_reference",
            "landcover_training",
        )
        else "continuous"
    )
    bands = [1]
    extra = {}
    if profile == "continuous_pair":
        bands = [1, 2]
    if profile in ("temporal", "seasonal"):
        mode = "timeseries"
        bands = list(range(1, 17))
        extra = {"times_days": [30.0 * i for i in range(16)]}
    if profile in (
        "rainfall_cn",
        "sar_complex",
        "hyperspectral",
        "fusion_uncertainty",
        "kriging_observations",
        "spatial_regression",
    ):
        mode = "multiband"
        bands = (
            [1, 2, 3, 4]
            if profile in ("sar_complex", "fusion_uncertainty")
            else [1, 2]
        )
        if profile == "hyperspectral":
            bands = list(range(1, 7))
            extra = {"wavelengths_nm": [400.0 + i * 50 for i in range(6)]}
    ctx["raster_config"] = {
        "mode": mode,
        "bands": bands,
        "unit": "reviewed units",
        "semantics_confirmed": True,
        **extra,
    }
    return ctx


def test_catalog_exact_56_tools_and_asset_profiles():
    rows = catalog()
    assert set(ROLES) == set(PROFILES)
    assert sum(len(r["tools"]) for r in rows) == len(TOOLS) == 56


@pytest.mark.parametrize(
    "profile,tool", [(p, t) for p, ts in PROFILES.items() for t in ts]
)
def test_every_reviewed_tool_plan_is_valid(profile, tool):
    plan = plan_for(tool, context(profile), PARAMS.get(tool))
    assert plan.steps[-1].tool == tool and plan.figure_policy == "professional"
    if tool == "building_sensitivity":
        assert len(plan.steps) == 3 and len(plan.steps[-1].depends_on) == 2


def test_new_capabilities_cannot_be_omitted():
    req = input_requirements(capabilities(ResearchContext(area=AREA)))
    assert req["raster_variogram"] == ["image", "raster_continuous"]
    assert req["raster_temporal_persistence"] == ["image", "raster_timeseries"]


def test_require_explicit_uncertainty_and_temporal_parameters():
    for profile, tool in (
        ("cloud_pair", "lidar_covariance_change"),
        ("temporal", "raster_temporal_persistence"),
    ):
        with pytest.raises(ValueError, match="Missing reviewed parameters"):
            plan_for(tool, context(profile))


def test_real_asset_integrity(tmp_path):
    data = b"source fixture"
    assert (
        copy_stream(
            [data], tmp_path / "source", sha256(data).hexdigest(), 100
        ).read_bytes()
        == data
    )
    with pytest.raises(ValueError, match="SHA-256"):
        copy_stream([data], tmp_path / "bad", "0" * 64, 100)
    with pytest.raises(ValueError, match="byte budget"):
        copy_stream([data], tmp_path / "large", sha256(data).hexdigest(), 1)


def test_manifest_rejects_substitution_and_wrong_profile(tmp_path):
    case = {
        "name": "reviewed",
        "profile": "dem",
        "area": AREA,
        "sources": {
            "dem": {
                "kind": "raster",
                "path": "dem.tif",
                "sha256": "a" * 64,
                "provenance": "Reviewed source fixture",
            }
        },
        "context": {"dem_meters_confirmed": True},
        "tools": ["terrain_surface_geometry"],
    }
    path = tmp_path / "manifest.json"

    def write():
        path.write_text(
            json.dumps({"schema": "geofathom-real-campaign-1", "cases": [case]})
        )

    write()
    assert len(load_manifest(path)) == 1
    case["context"]["dem_id"] = "unapproved"
    write()
    with pytest.raises(ValueError, match="replace"):
        load_manifest(path)


def test_aggregate_requires_all_attempts_and_all_tools():
    def result(tool, status):
        return {
            "coverage": [
                {"tool": t, "status": status if t == tool else "NOT_EXECUTED"}
                for t in TOOLS
            ]
        }

    a = aggregate(
        [
            ("one", result("measure", "PASS")),
            ("two", result("measure", "FAILED_OR_BLOCKED")),
        ]
    )
    assert not a["complete"] and a["verified_tools"] == 0
    assert (
        next(r for r in a["coverage"] if r["tool"] == "measure")["status"]
        == "PARTIAL"
    )


def test_alignment_requires_reviewed_registered_sources():
    from tooling.research_real_campaign import validate_source

    a = {
        "kind": "raster",
        "asset_id": "00000000-0000-4000-8000-000000000001",
        "sha256": "a" * 64,
        "provenance": "Reviewed elevation source",
    }
    b = {
        **a,
        "asset_id": "00000000-0000-4000-8000-000000000002",
        "sha256": "b" * 64,
    }
    spec = {
        "kind": "raster",
        "alignment": {
            "source": a,
            "template": b,
            "kind": "continuous",
            "method": "bilinear",
            "minimum_valid_fraction": 0.85,
        },
        "provenance": "Reviewed derived alignment",
    }
    validate_source("dem", spec)
    spec["alignment"]["kind"] = "categorical"
    with pytest.raises(ValueError, match="Incompatible"):
        validate_source("dem", spec)
