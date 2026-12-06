import json
import numpy as np
import pytest
from intelligence.research_native_catalog import NATIVE,BY_TOOL
from intelligence.research_plan import TOOLS,Plan
from intelligence.research_figure_catalog import REGISTRY
from intelligence.research_figures import render
from scripts.qualify_scientific_atlas import fixtures,fixture_document


def test_every_tool_has_native_contract():
    assert set(BY_TOOL)==set(TOOLS)
    assert len(NATIVE)==63
    assert all(REGISTRY[k][0]==t for t,ks in BY_TOOL.items() for k in ks)
    assert len({v[2] for v in NATIVE.values()})>=20


@pytest.mark.parametrize("kind",["native_terrain_hypsometry","native_terrain_slope_support","native_flow_log_map",
    "native_hand_zones","native_optical_index_zones","native_optical_change_sign","native_fusion_estimate_uncertainty",
    "native_kriging_prediction_uncertainty","native_lidar_sample_hexgrid","native_lidar_sample_height_sections",
    "native_routing_pair_plate","native_aoi_geometry","native_building_footprint_sizes"])
def test_native_production_render(kind):
    from jobs.reproducibility import canonical_hash
    area,source=fixtures();tool=NATIVE[kind][0]
    result,metrics=source.get(tool,({"area":area},{}))
    before=canonical_hash(result)
    files,receipts=render(fixture_document(tool,area,result,metrics,[kind]),{"atlas":result})
    assert len(files)==2 and receipts[0]["status"]=="rendered"
    assert receipts[0]["source_output_sha256"]==before==canonical_hash(result)
    json.dumps(receipts,allow_nan=False)
