"""Ensure the unified gate cannot promote partial scientific evidence."""

import pytest
from tooling.qualify_cartography import validate_registry, validate_reports, validate_geographic
from intelligence.research_figure_catalog import LEGACY_REGISTRY
from intelligence.research_atlas_catalog import ATLAS
from intelligence.research_native_catalog import NATIVE


def test_complete_registry():
    assert validate_registry()["figures"] == 968


def test_registry_evidence_exact_membership():
    def report(registry, key):
        return {
            "passed": True,
            key: len(registry),
            "evidence": [{"kind": k} for k in registry],
        }

    legacy = report(LEGACY_REGISTRY, "qualified_figures")
    native = report(NATIVE, "qualified_figures")
    atlas = report(ATLAS, "qualified_recipes")
    assert validate_reports(legacy, native, atlas) == 968
    atlas["evidence"][0]["kind"] = "unknown"
    with pytest.raises(ValueError):
        validate_reports(legacy, native, atlas)


def test_geographic_gate_distinguishes_incomplete_registry_from_failure():
    r = dict(
        failed=[],
        budget_exhausted=False,
        unique_rendered=1,
        composition={"rendered": 1, "failed": []},
        missing_with_source_tool=[],
        missing_without_source_tool=["other"],
        complete_registry_coverage=False,
        elapsed_seconds=1.0,
    )
    assert not validate_geographic(r)["complete_registry_coverage"]
    r["failed"] = [{"error": "test"}]
    with pytest.raises(ValueError):
        validate_geographic(r)
