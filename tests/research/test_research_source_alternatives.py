import json
import pytest
from tooling.review_research_source_alternatives import proposals, revised
from orchestration.reproducibility import canonical_hash


def test_alternative_date_review_preserves_original_campaign(tmp_path):
    case = {
        "family": "urban",
        "place": "Example",
        "question": "Use aerial imagery acquired in 2024.",
        "source_options": {
            "aerial_start": "2024-01-01",
            "aerial_end": "2024-12-31",
            "minimum_valid_fraction": 0.95,
        },
        "expected_tools": ["building_extraction"],
    }
    manifest = {"cases": [case], "seed": 1}
    preview = {
        "identity": {
            "question": case["question"],
            "aerial_start": "2024-01-01",
            "aerial_end": "2024-12-31",
            "area_sha256": "a" * 64,
        },
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "actions": [
            {
                "mode": "naip_rgb",
                "status": "no_verified_candidate",
                "alternative_dates": [
                    {
                        "id": "old",
                        "acquisition_day_utc": "2023-10-07",
                        "catalog_covers_aoi": True,
                        "requires_new_date_approval": True,
                    },
                    {
                        "id": "partial",
                        "acquisition_day_utc": "2023-10-07",
                        "catalog_covers_aoi": False,
                        "requires_new_date_approval": True,
                    },
                ],
            }
        ],
    }
    preview["preview_sha256"] = canonical_hash(preview)
    folder = tmp_path / "case-001"
    folder.mkdir()
    (folder / "source-preview.json").write_text(json.dumps(preview))
    ledger = proposals(manifest, tmp_path)
    assert len(ledger["proposals"]) == 1 and not ledger["execution_authorized"]
    fixed = revised(manifest, ledger, [ledger["proposals"][0]["proposal_id"]])
    assert (
        fixed["cases"][0]["question"]
        == "Use aerial imagery acquired on 2023-10-07."
    )
    assert fixed["cases"][0]["source_options"]["aerial_start"] == "2023-10-07"
    assert fixed["cases"][0]["source_options"]["minimum_valid_fraction"] == 0.95
    assert (
        manifest["cases"][0]["source_options"]["aerial_start"] == "2024-01-01"
    )
    assert fixed["date_revision"]["original_results_unchanged"]
    with pytest.raises(ValueError):
        revised(manifest, ledger, ["unknown"])


def test_alternative_proposal_rejects_changed_receipt(tmp_path):
    case = {
        "family": "lidar",
        "place": "X",
        "question": "LiDAR acquired in 2020.",
        "source_options": {
            "lidar_start": "2020-01-01",
            "lidar_end": "2020-12-31",
        },
    }
    folder = tmp_path / "case-001"
    folder.mkdir()
    (folder / "source-preview.json").write_text(
        json.dumps({"preview_sha256": "a" * 64, "actions": []})
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        proposals({"cases": [case]}, tmp_path)


def test_survey_inventory_proposes_search_windows_not_native_assets(tmp_path):
    case = {
        "family": "lidar",
        "place": "Example",
        "question": "Use LiDAR acquired in 2020.",
        "source_options": {
            "lidar_start": "2020-01-01",
            "lidar_end": "2020-12-31",
        },
    }
    manifest = {"cases": [case]}
    common = {
        "catalog_covers_aoi_bbox": True,
        "requires_native_tile_verification": True,
        "execution_authorized": False,
    }
    work = {
        **common,
        "workunit": "survey-unit",
        "start": "2021-12-12",
        "end": "2022-04-30",
        "record_sha256": "a" * 64,
    }
    survey = {
        **common,
        "title": "Regional survey",
        "reported_collection_year": 2013,
        "status": "Complete",
        "restrictions": "Public",
        "record_sha256": "b" * 64,
    }
    preview = {
        "identity": {
            "question": case["question"],
            "lidar_start": "2020-01-01",
            "lidar_end": "2020-12-31",
            "area_sha256": "c" * 64,
        },
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "actions": [
            {
                "mode": "native_lidar",
                "status": "no_verified_candidate",
                "alternative_dates": [],
                "provider_diagnostics": [
                    {
                        "provider": "usgs_3dep_work_units",
                        "status": "project_metadata_found",
                        "projects": [
                            work,
                            {**work, "catalog_covers_aoi_bbox": False},
                        ],
                    },
                    {
                        "provider": "noaa_interagency_elevation_inventory",
                        "status": "project_metadata_found",
                        "projects": [
                            survey,
                            {
                                **survey,
                                "title": "Unfinished",
                                "status": "In Progress",
                            },
                        ],
                    },
                ],
            }
        ],
    }
    preview["preview_sha256"] = canonical_hash(preview)
    folder = tmp_path / "case-001"
    folder.mkdir()
    (folder / "source-preview.json").write_text(json.dumps(preview))
    ledger = proposals(manifest, tmp_path)
    assert len(ledger["proposals"]) == 2 and not ledger["execution_authorized"]
    rows = {r["provider"]: r for r in ledger["proposals"]}
    assert rows["usgs_3dep_work_units"]["proposed_start"] == "2021-12-12"
    assert rows["usgs_3dep_work_units"]["proposed_end"] == "2022-04-30"
    noaa = rows["noaa_interagency_elevation_inventory"]
    assert noaa["date_precision"] == "inventory_year_search_window"
    assert (
        noaa["proposed_start"] == "2013-01-01"
        and noaa["proposed_end"] == "2013-12-31"
    )
    result = revised(manifest, ledger, [noaa["proposal_id"]])
    assert result["cases"][0]["source_date_revision"][
        "native_verification_required"
    ]
    assert not result["date_revision"]["execution_authorized"]
    assert manifest["cases"][0]["source_options"]["lidar_start"] == "2020-01-01"
