"""Real numerical research workflows, state-machine and adversarial contracts.

Fixtures exercise existing GIS/ONNX/GDAL implementations; they do not claim
real-world model accuracy. No scientific operation is replaced by mock data.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

import pytest
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import mapping, box
from fastapi.testclient import TestClient
from core.main import app
from intelligence.research_plan import Plan, ResearchContext, route_models
from intelligence import research_executor as engine
from orchestration.reproducibility import canonical_hash

TOKEN = {"X-GeoFathom-Admin-Token": "research-test-admin"}
QUESTION = "Measure the study area and assess building candidates and terrain."


def region(x0=4, y0=4, x1=60, y1=60):
    return transform_geom(
        "EPSG:32617",
        "EPSG:4326",
        mapping(box(500000 + x0, 4500000 - y1, 500000 + x1, 4500000 - y0)),
    )


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "GEOFATHOM_DATABASE_PATH", str(tmp_path / "agent.sqlite")
    )
    monkeypatch.setenv("GEOFATHOM_IMAGERY_DIR", str(tmp_path / "imagery"))
    monkeypatch.setenv("GEOFATHOM_VISION_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv(
        "GEOFATHOM_BUILDING_RESULTS_DIR", str(tmp_path / "results")
    )
    monkeypatch.setenv(
        "GEOFATHOM_MODEL_ADMIN_TOKEN", TOKEN["X-GeoFathom-Admin-Token"]
    )
    monkeypatch.setenv("GEOFATHOM_AUTH_MODE", "local")
    monkeypatch.setenv("GEOFATHOM_VISION_DEVICE", "cpu")
    monkeypatch.setenv("GEOFATHOM_SPECTRAL_DEVICE", "cpu")
    monkeypatch.setenv("GEOFATHOM_EXTERNAL_WORKER", "0")
    monkeypatch.setenv("GEOFATHOM_RASTER_ISOLATE", "0")
    with TestClient(app) as c:
        yield c


def project(client, name="Research site"):
    r = client.post("/projects", json={"name": name})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def root(pid):
    return "/projects/" + pid + "/research"


def post(client, url, data=None, code=200):
    response = client.post(url, json=data, headers=TOKEN)
    assert response.status_code == code, response.text
    return response.json()


def get(client, url, code=200):
    response = client.get(url, headers=TOKEN)
    assert response.status_code == code, response.text
    return response.json()


def approve(client, pid, context, preset="vector_review", question=QUESTION):
    draft = post(
        client,
        root(pid) + "/plan",
        {"question": question, "context": context, "preset": preset},
    )
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": draft["plan"],
            "plan_sha256": draft["plan_sha256"],
        },
        201,
    )
    assert run["status"] == "ready" and all(
        s["status"] == "pending" for s in run["steps"].values()
    )
    return draft, run


def drive(client, pid, uid, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        run = post(client, root(pid) + "/runs/" + uid + "/advance")
        if run["status"] in engine.TERMINAL:
            if run["status"] == "completed":
                from tooling.qualify_research_figures import collect_verified_run

                collect_verified_run(pid, uid)
            return run
        time.sleep(0.08)
    pytest.fail("Research workflow did not terminate: " + str(run["steps"]))


def add_feature(client, pid, geometry, name):
    r = client.post(
        "/projects/" + pid + "/features",
        json={"name": name, "geometry": geometry},
    )
    assert r.status_code == 201, r.text
    return r.json()["id"]


def raster(tmp_path, name, array, x_offset=0):
    from imagery.store import store_upload

    p = tmp_path / (name + ".tif")
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=array.shape[2],
        height=array.shape[1],
        count=array.shape[0],
        dtype=str(array.dtype),
        crs="EPSG:32617",
        transform=from_origin(500000 + x_offset, 4500000, 1, 1),
    ) as ds:
        ds.write(array)
        if array.shape[0] == 1:
            ds.update_tags(VERTICAL_UNIT="meter", VERTICAL_DATUM="NAVD88")
    return store_upload(p, p.name)["id"]


def models(tmp_path):
    # Explicitly required in the dedicated agent scientific workflow.
    import onnx
    from onnx import helper, numpy_helper, TensorProto

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    weights = np.zeros((1, 3, 1, 1), np.float32)
    weights[0, 0, 0, 0] = 20
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w", "b"], ["y"])],
        "research-numerical-fixture",
        [
            helper.make_tensor_value_info(
                "x", TensorProto.FLOAT, [1, 3, 128, 128]
            )
        ],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT, [1, 1, 128, 128]
            )
        ],
        [
            numpy_helper.from_array(weights, "w"),
            numpy_helper.from_array(np.array([-10], np.float32), "b"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 9
    for name in ("reference-a", "reference-b"):
        onnx.save(model, model_dir / (name + ".onnx"))
        (model_dir / (name + ".json")).write_text(
            json.dumps(
                {
                    "classes": ["background", "building"],
                    "task": "building_extraction",
                    "bands": [1, 2, 3],
                    "tile_size": 128,
                    "halo": 16,
                    "output_type": "binary_logits",
                    "output_channels": 1,
                    "output_channel": 0,
                }
            ),
            encoding="utf-8",
        )
    return ["reference-a", "reference-b"]


@pytest.mark.parametrize(
    "steps",
    [
        [{"id": "x", "tool": "measure", "depends_on": ["x"]}],
        [
            {"id": "x", "tool": "measure", "depends_on": ["y"]},
            {"id": "y", "tool": "measure", "depends_on": ["x"]},
        ],
        [{"id": "x", "tool": "measure"}, {"id": "x", "tool": "measure"}],
        [{"id": "x", "tool": "measure", "depends_on": ["missing"]}],
        [
            {
                "id": "x",
                "tool": "execute_shell",
                "params": {"command": "echo injected"},
            }
        ],
        [
            {
                "id": "x",
                "tool": "measure",
                "params": {
                    "geometry": {"type": "Point", "coordinates": [0, 0]}
                },
            }
        ],
        [{"id": "x", "tool": "spatial_select", "params": {"limit": True}}],
        [
            {
                "id": "x",
                "tool": "building_extraction",
                "params": {"probability_threshold": 1.2},
            }
        ],
        [
            {"id": "x", "tool": "measure"},
            {
                "id": "y",
                "tool": "building_statistics",
                "depends_on": ["x"],
                "params": {"source_step": "x"},
            },
        ],
        [
            {"id": "x", "tool": "building_extraction"},
            {
                "id": "y",
                "tool": "building_terrain",
                "params": {"source_step": "x"},
            },
        ],
        [
            {"id": "x", "tool": "measure", "depends_on": ["y", "y"]},
            {"id": "y", "tool": "measure"},
        ],
    ],
)
def test_reject_untrusted_or_invalid_plan(steps):
    with pytest.raises(ValueError):
        Plan.model_validate({"title": "Invalid plan", "steps": steps})


def test_model_routing_exact_band_compatibility_and_budget():
    a = {"id": "a", "bands": [1, 2, 3]}
    b = {"id": "b", "bands": [1, 2, 4]}
    c = {"id": "c", "bands": [4, 2, 1]}
    assert route_models([a, b, c], "auto", 64) == (a, None)
    assert route_models([a, b, c], "auto", 128) == (b, c)
    assert route_models([a, b, c], "ensemble", 32) == (b, c)
    with pytest.raises(ValueError):
        route_models([a, b], "ensemble")


def test_approval_input_tampering_and_project_permissions(client):
    pid = project(client)
    other = project(client, "Other")
    feature = add_feature(client, pid, region(), "Saved study area")
    payload = {
        "question": QUESTION,
        "context": {"feature_id": feature},
        "preset": "vector_review",
    }
    assert client.post(root(pid) + "/plan", json=payload).status_code == 403
    assert (
        client.post(
            root(other) + "/plan", json=payload, headers=TOKEN
        ).status_code
        == 404
    )
    draft = post(client, root(pid) + "/plan", payload)
    original = {
        "question": QUESTION,
        "context": {"feature_id": feature},
        "plan": draft["plan"],
        "plan_sha256": draft["plan_sha256"],
    }
    forged = {**original, "question": "Different research question"}
    assert (
        client.post(root(pid) + "/runs", json=forged, headers=TOKEN).status_code
        == 422
    )
    forged = {**original, "plan": {**draft["plan"], "title": "Changed plan"}}
    assert (
        client.post(root(pid) + "/runs", json=forged, headers=TOKEN).status_code
        == 422
    )
    run = post(client, root(pid) + "/runs", original, 201)
    assert (
        client.get(
            root(other) + "/runs/" + run["id"], headers=TOKEN
        ).status_code
        == 404
    )
    assert (
        client.post(
            root(other) + "/runs/" + run["id"] + "/advance", headers=TOKEN
        ).status_code
        == 404
    )
    assert (
        client.get(root(pid) + "/runs/" + run["id"] + "/report").status_code
        == 403
    )
    stopped = post(client, root(pid) + "/runs/" + run["id"] + "/cancel")
    assert stopped["status"] == "cancelled"


def test_deterministic_advance_concurrent_and_cancel(client, monkeypatch):
    monkeypatch.setenv("GEOFATHOM_EXTERNAL_WORKER", "1")
    pid = project(client)
    _, run = approve(client, pid, {"area": region()})
    uid = run["id"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        snapshots = list(
            pool.map(lambda _: engine.advance(pid, uid), range(12))
        )
    current = engine.get(pid, uid)
    assert all(s["id"] == uid for s in snapshots)
    queued = [s for s in current["steps"].values() if s["status"] == "queued"]
    assert len(queued) == 2
    from orchestration.queue import list_jobs

    assert len(list_jobs(pid)) == 2
    assert len({s["job_id"] for s in queued}) == 2
    stopped = engine.cancel(pid, uid)
    assert stopped["status"] == "cancelled"
    assert all(j["status"] == "cancelled" for j in list_jobs(pid))
    assert engine.advance(pid, uid)["status"] == "cancelled"


def test_vector_input_drift_fails_and_retries_keep_successful_checkpoint(
    client, monkeypatch
):
    monkeypatch.setenv("GEOFATHOM_EXTERNAL_WORKER", "1")
    pid = project(client)
    _, run = approve(client, pid, {"area": region()})
    uid = run["id"]
    feature = add_feature(
        client, pid, region(10, 10, 20, 20), "Late modification"
    )
    from orchestration.queue import _worker
    from storage.database import database_path

    def finish_manually():
        for _ in range(12):
            r = engine.advance(pid, uid)
            if r["status"] in engine.TERMINAL:
                return r
            queued = [
                n["job_id"]
                for n in r["steps"].values()
                if n["status"] == "queued"
            ]
            for child in queued:
                _worker(child, str(database_path().resolve()))
        pytest.fail("Manual worker workflow did not terminate.")

    failed = finish_manually()
    assert failed["status"] == "failed"
    assert failed["steps"]["area"]["status"] == "completed"
    assert failed["steps"]["features"]["status"] == "failed"
    assert "changed" in failed["steps"]["features"]["error"]
    assert failed["steps"]["statistics"]["status"] == "blocked"
    area_job = failed["steps"]["area"]["job_id"]
    # Restore exact empty project input (no geometry revision survives deletion).
    from storage.database import delete_feature

    delete_feature(pid, feature)
    retry = engine.retry(pid, uid)
    assert retry["steps"]["area"]["job_id"] == area_job
    assert retry["steps"]["features"]["attempt"] == 2
    complete = finish_manually()
    assert complete["status"] == "completed", complete["steps"]
    assert complete["steps"]["area"]["job_id"] == area_job
    assert len(complete["steps"]["features"]["history"]) == 1


def test_real_multidomain_dag_with_reference_and_model_ensemble(
    client, monkeypatch, tmp_path
):
    pid = project(client)
    # Two physically separate 10x12 and 12x12 candidate buildings.
    ref_a = region(12, 12, 22, 24)
    ref_b = region(38, 34, 50, 46)
    add_feature(client, pid, ref_a, "Reference A")
    add_feature(client, pid, ref_b, "Reference B")
    workspace = client.get("/projects/" + pid + "/workspace").json()
    layer = workspace["layers"][0]["id"]
    before = np.full((3, 64, 64), 20, np.uint8)
    before[0] = 0
    before[0, 12:24, 12:22] = 255
    before[0, 34:46, 38:50] = 255
    after = before.copy()
    after[0, 12:24, 12:22] = 0
    yy, xx = np.indices((64, 64))
    dem = (100 + 0.25 * xx + 0.1 * yy).astype(np.float32)[None]
    context = {
        "area": region(),
        "image_id": raster(tmp_path, "before", before),
        "after_image_id": raster(tmp_path, "after", after),
        "dem_id": raster(tmp_path, "dem", dem),
        "dem_meters_confirmed": True,
        "model_ids": models(tmp_path),
        "memory_mb": 128,
        "spectral_bands": {"index": "ndvi", "first_band": 1, "second_band": 2},
        "full_image_spectral_confirmed": True,
        "reference_layer_id": layer,
        "reference_complete_confirmed": True,
    }
    proposed = {
        "title": "Numerical multi-domain experiment",
        "steps": [
            {"id": "area", "tool": "measure"},
            {
                "id": "buildings",
                "tool": "building_extraction",
                "params": {
                    "strategy": "ensemble",
                    "instance_mode": "connected",
                    "minimum_area_m2": 0.0,
                },
            },
            {"id": "terrain", "tool": "terrain_summary"},
            {
                "id": "footprint_stats",
                "tool": "building_statistics",
                "depends_on": ["buildings", "area"],
                "params": {"source_step": "buildings"},
            },
            {
                "id": "terrain_join",
                "tool": "building_terrain",
                "depends_on": ["buildings", "terrain"],
                "params": {"source_step": "buildings", "buffer_m": 5.0},
            },
            {
                "id": "validate",
                "tool": "building_reference_validation",
                "depends_on": ["buildings"],
                "params": {"source_step": "buildings"},
            },
            {"id": "features", "tool": "spatial_select"},
            {
                "id": "spatial_stats",
                "tool": "spatial_statistics",
                "depends_on": ["features"],
                "params": {"source_step": "features"},
            },
            {"id": "qa", "tool": "topology_qa"},
            {"id": "index", "tool": "spectral_index"},
            {
                "id": "change",
                "tool": "spectral_change",
                "depends_on": ["index"],
            },
            {
                "id": "variant",
                "tool": "building_extraction",
                "params": {
                    "strategy": "single",
                    "model_index": 1,
                    "instance_mode": "connected",
                    "minimum_area_m2": 0.0,
                    "probability_threshold": 0.6,
                },
            },
            {
                "id": "validate_variant",
                "tool": "building_reference_validation",
                "depends_on": ["variant"],
                "params": {"source_step": "variant"},
            },
            {
                "id": "robustness",
                "tool": "building_sensitivity",
                "depends_on": ["buildings", "variant"],
                "params": {
                    "source_step": "buildings",
                    "comparison_step": "variant",
                },
            },
        ],
        "hypotheses": [
            {
                "id": "agreement",
                "statement": "Candidate variants have union IoU at least 0.95.",
                "criteria": [
                    {
                        "step": "robustness",
                        "metric": "union_iou",
                        "operator": "ge",
                        "threshold": 0.95,
                    }
                ],
            }
        ],
        "model_selection": {
            "validation_steps": ["validate", "validate_variant"],
            "minimum_precision": 0.9,
            "minimum_recall": 0.9,
            "minimum_f1": 0.9,
            "minimum_references": 2,
            "minimum_predictions": 2,
            "minimum_valid_fraction": 1.0,
        },
    }

    class Planner:
        settings = SimpleNamespace(
            llm_provider="test-transport", llm_model="structured-fixture"
        )

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            if data.get("task") == "extract_scientific_requirements":
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {
                                "tool": "measure",
                                "quote": "Measure the study area",
                            },
                            {
                                "tool": "building_extraction",
                                "quote": "building candidates",
                            },
                            {"tool": "terrain_summary", "quote": "terrain"},
                        ]
                    },
                }
            assert (
                "geometry" not in data["available"]
                and context["image_id"] not in prompt
            )
            assert "registered tools" in system and len(data["tools"]) == 56
            return proposed

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Planner()
    )
    draft = post(
        client, root(pid) + "/plan", {"question": QUESTION, "context": context}
    )
    assert draft["planner"]["mode"] == "language_model"
    assert draft["context"]["assets"]["image"]["sha256"]
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": QUESTION,
            "context": context,
            "plan": draft["plan"],
            "plan_sha256": draft["plan_sha256"],
        },
        201,
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", done["steps"]
    steps = done["steps"]
    assert steps["buildings"]["metrics"]["candidate_count"] == 2
    assert steps["buildings"]["metrics"]["mean_disagreement"] == pytest.approx(
        0, abs=1e-6
    )
    assert steps["footprint_stats"]["metrics"]["retained_candidates"] == 2
    assert steps["footprint_stats"]["metrics"][
        "candidate_union_area_m2"
    ] == pytest.approx(264, rel=0.02)
    assert steps["terrain"]["metrics"]["mean_slope_deg"] == pytest.approx(
        np.degrees(np.arctan(np.hypot(0.25, 0.1))), abs=0.08
    )
    assert steps["terrain_join"]["metrics"]["valid_zones"] == 2
    assert steps["terrain_join"]["metrics"][
        "mean_of_zone_mean_slopes_deg"
    ] == pytest.approx(steps["terrain"]["metrics"]["mean_slope_deg"], abs=0.1)
    assert steps["validate"]["metrics"]["f1"] == pytest.approx(1.0)
    assert steps["features"]["metrics"]["matching_features"] == 2
    assert steps["spatial_stats"]["metrics"]["inspected_features"] == 2
    assert steps["change"]["metrics"]["loss_pixels"] > 0
    assert steps["index"]["metrics"]["classified_pixels"] > 0
    report = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    signature = report.pop("report_sha256")
    assert canonical_hash(report) == signature and report["complete"]
    assert steps["robustness"]["metrics"]["union_iou"] == pytest.approx(
        1.0, abs=0.001
    )
    assert steps["robustness"]["metrics"]["candidate_count_difference"] == 0
    assert len(report["sections"]) == 14 and all(
        s["output_sha256"] for s in report["sections"]
    )
    assert report["decisions"]["hypotheses"][0]["status"] == "satisfied"
    comparison = report["decisions"]["model_selection"]
    assert comparison["status"] == "tie"
    assert comparison["preferred_steps"] == ["validate", "validate_variant"]
    assert comparison["rule"]["protocol"] == "paired_reference_v1"
    assert comparison["paired_recall"] == [
        {
            "a": "validate",
            "b": "validate_variant",
            "a_only": 0,
            "b_only": 0,
            "recall_difference_b_minus_a": 0.0,
            "p_exact": 1.0,
            "p_holm": 1.0,
        }
    ]
    for candidate in comparison["candidates"]:
        assert candidate["valid_fraction"] == 1.0
        assert candidate["precision_interval"][0] < 1.0
        assert candidate["recall_interval"][0] < 1.0
        assert sum(g["references"] for g in candidate["size_strata"]) == 2
    cohorts = [
        s["comparison_evidence"]
        for s in report["sections"]
        if s["tool"] == "building_reference_validation"
    ]
    assert len(cohorts) == 2 and cohorts[0] == cohorts[1]
    assert len(cohorts[0]["observations"]) == 2
    spatial = comparison["spatial_block_recall"]
    assert spatial["scales_m"] == [250, 500, 1000]
    assert len(spatial["comparisons"]) == 3
    assert all(
        r["status"] == "inconclusive" and "p_block_exact" not in r
        for r in spatial["comparisons"]
    )
    variant = next(s for s in report["sections"] if s["step"] == "variant")
    assert (
        variant["evidence"]["parameters"]["model_id"] == context["model_ids"][1]
    )
    csv = client.get(
        root(pid) + "/runs/" + run["id"] + "/report?format=csv", headers=TOKEN
    )
    md = client.get(
        root(pid) + "/runs/" + run["id"] + "/report?format=markdown",
        headers=TOKEN,
    )
    assert csv.status_code == md.status_code == 200
    assert "candidate_union_area_m2" in csv.text and signature in md.text
    assert "not a verified building census" in md.text
    assert "Spatial block recall sensitivity" in md.text
    from intelligence.research_intelligence import safe_decisions

    assert (
        safe_decisions(report)["model_selection"]["spatial_block_recall"]
        == spatial
    )
    assert report["sections"][1]["evidence"]["artifact_manifest"][
        "footprints.geojson"
    ]["sha256"]
    assert len(get(client, root(pid) + "/runs")["runs"]) == 1
    assert (
        get(client, root(pid) + "/runs/" + run["id"])["status"] == "completed"
    )
    # An actual artifact comes from the scientific job, not a fabricated report.
    child = steps["buildings"]["job_id"]
    response = client.get(
        "/projects/"
        + pid
        + "/jobs/"
        + child
        + "/download?asset=footprints.geojson"
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["features"]) == 2
    # Reports must refuse altered results even when a historical job says completed.
    from storage.database import _connect

    with _connect() as c:
        c.execute(
            "UPDATE gis_job_results SET content=? WHERE job_id=?",
            ('{"changed":true}', child),
        )
    assert (
        client.get(
            root(pid) + "/runs/" + run["id"] + "/report", headers=TOKEN
        ).status_code
        == 422
    )


def test_real_isolated_terrain_worker(client, tmp_path, monkeypatch):
    monkeypatch.setenv("GEOFATHOM_RASTER_ISOLATE", "1")
    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = raster(
        tmp_path,
        "isolated-dem",
        (50 + 0.2 * xx + 0.05 * yy).astype(np.float32)[None],
    )
    _, run = approve(
        client,
        pid,
        {"area": region(), "dem_id": dem, "dem_meters_confirmed": True},
        "site_assessment",
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", done["steps"]
    assert done["steps"]["terrain"]["metrics"][
        "mean_slope_deg"
    ] == pytest.approx(np.degrees(np.arctan(np.hypot(0.2, 0.05))), abs=0.08)


def test_model_transport_json_contract(monkeypatch):
    import asyncio
    import httpx
    from core.config import Settings
    from intelligence.llm import OpenAICompatibleProvider, OllamaProvider

    seen = []

    def respond(request):
        payload = json.loads(request.content)
        seen.append(payload)
        content = json.dumps(
            {
                "title": "Measured site",
                "steps": [{"id": "area", "tool": "measure"}],
            }
        )
        if request.url.path.endswith("/api/chat"):
            return httpx.Response(200, json={"message": {"content": content}})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        "intelligence.llm.httpx.AsyncClient",
        lambda **kwargs: original(
            transport=httpx.MockTransport(respond), **kwargs
        ),
    )
    settings = Settings(llm_provider="openai-compatible", llm_model="fixture")
    for provider in (
        OpenAICompatibleProvider(settings),
        OllamaProvider(settings),
    ):
        result = asyncio.run(
            provider.complete_json("typed research system", "research question")
        )
        assert Plan.model_validate(result).steps[0].tool == "measure"
    assert all(
        p["messages"][0]["content"] == "typed research system" for p in seen
    )


def test_bounded_planner_schema_repair_without_execution(client, monkeypatch):
    pid = project(client)
    calls = []

    class Planner:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            if data.get("task") == "extract_scientific_requirements":
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {
                                "tool": "measure",
                                "quote": "Measure the study area",
                            }
                        ]
                    },
                }
            calls.append(data)
            if len(calls) == 1:
                return {
                    "title": "Broken",
                    "steps": [
                        {"id": "a", "tool": "measure", "depends_on": ["a"]}
                    ],
                }
            assert calls[-1]["validation_issues"]
            return {
                "title": "Repaired",
                "steps": [{"id": "a", "tool": "measure"}],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Planner()
    )
    r = post(
        client,
        root(pid) + "/plan",
        {"question": "Measure the study area.", "context": {"area": region()}},
    )
    assert r["planner"]["schema_repaired"] and len(calls) == 2
    assert r["status"] == "requires_approval"
    assert get(client, root(pid) + "/runs")["runs"] == []
    assert client.get("/projects/" + pid + "/jobs").json()["jobs"] == []


def test_autonomous_conditional_execution_without_client_advance(client):
    pid = project(client)
    context = {"area": region()}
    question = "Review the AOI and branch only on measured evidence."
    from intelligence.research_plan import freeze_context, seal

    parsed = Plan.model_validate(
        {
            "title": "Autonomous conditional study",
            "steps": [
                {"id": "area", "tool": "measure"},
                {
                    "id": "large",
                    "tool": "measure",
                    "depends_on": ["area"],
                    "when": {
                        "source_step": "area",
                        "metric": "area_m2",
                        "operator": "gt",
                        "threshold": 100.0,
                    },
                },
                {
                    "id": "tiny",
                    "tool": "measure",
                    "depends_on": ["area"],
                    "when": {
                        "source_step": "area",
                        "metric": "area_m2",
                        "operator": "lt",
                        "threshold": 1.0,
                    },
                },
                {"id": "downstream", "tool": "measure", "depends_on": ["tiny"]},
            ],
        }
    )
    frozen = freeze_context(
        pid, ResearchContext.model_validate(context), parsed
    )
    frozen["question"] = question
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": parsed.model_dump(mode="json"),
            "plan_sha256": seal(pid, parsed, frozen),
            "autonomous": True,
        },
        201,
    )
    end = time.monotonic() + 45
    while time.monotonic() < end:
        current = get(client, root(pid) + "/runs/" + run["id"])
        if current["status"] in engine.TERMINAL:
            break
        time.sleep(0.1)
    assert current["status"] == "completed", current
    assert current["steps"]["large"]["condition"]["decision"] is True
    assert current["steps"]["tiny"]["condition"]["decision"] is False
    assert current["steps"]["tiny"]["status"] == "not_applicable"
    assert current["steps"]["downstream"]["status"] == "not_applicable"
    from orchestration.queue import list_jobs

    assert len(list_jobs(pid)) == 2
    report = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    assert report["complete"] is True
    assert report["sections"][2]["condition"]["observed"] > 100
    from io import BytesIO
    from zipfile import ZipFile
    import hashlib

    response = client.get(
        root(pid) + "/runs/" + run["id"] + "/report?format=zip", headers=TOKEN
    )
    assert response.status_code == 200, response.text
    with ZipFile(BytesIO(response.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert set(manifest) == {
            "report.json",
            "report.md",
            "metrics.csv",
            "evidence/area.json",
            "evidence/large.json",
        }
        for name, digest in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert (
            json.loads(archive.read("report.json"))["report_sha256"]
            == report["report_sha256"]
        )


@pytest.mark.parametrize(
    "source,metric", [("missing", "area_m2"), ("area", "invented_metric")]
)
def test_gate_rejects_invalid_source_and_metric(source, metric):
    with pytest.raises(ValueError):
        Plan.model_validate(
            {
                "title": "Invalid conditional",
                "steps": [
                    {"id": "area", "tool": "measure"},
                    {
                        "id": "next",
                        "tool": "measure",
                        "depends_on": ["area"],
                        "when": {
                            "source_step": source,
                            "metric": metric,
                            "operator": "gt",
                            "threshold": 1.0,
                        },
                    },
                ],
            }
        )


def test_terrain_sensitivity_and_moran_real_dem(client, tmp_path):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = raster(
        tmp_path,
        "sensitivity-dem",
        (100 + 0.25 * xx + 0.1 * yy).astype(np.float32)[None],
    )
    _, run = approve(
        client,
        pid,
        {"area": region(), "dem_id": dem, "dem_meters_confirmed": True},
        "terrain_research",
    )
    current = drive(client, pid, run["id"])
    assert current["status"] == "completed", current["steps"]
    steps = current["steps"]
    assert (
        steps["sensitivity"]["metrics"]["absolute_mean_slope_difference_deg"]
        < 0.01
    )
    assert steps["moran"]["metrics"]["moran_i"] > 0.8
    assert steps["moran"]["metrics"]["p_two_sided"] <= 0.05
    assert steps["moran"]["condition"]["decision"] is True


def test_network_topology_actual_project_edges(client):
    pid = project(client)
    from storage.workspace import layers

    layer = layers(pid)[0]["id"]
    a = [-81.0002, 40.6500]
    b = [-81.0001, 40.6501]
    c = [-81.0, 40.6502]
    from shapely.geometry import mapping, box
    from storage.workspace import add_in_layer

    add_in_layer(
        pid,
        [
            {
                "name": "Edge one",
                "geometry": {"type": "LineString", "coordinates": [a, b]},
                "properties": {"direction": "forward"},
            },
            {
                "name": "Edge two",
                "geometry": {"type": "LineString", "coordinates": [b, c]},
                "properties": {"direction": "both"},
            },
        ],
        layer,
    )
    context = {
        "area": mapping(box(-81.001, 40.649, -80.999, 40.651)),
        "network_layer_id": layer,
        "network_topology_confirmed": True,
    }
    _, run = approve(client, pid, context, "network_review")
    current = drive(client, pid, run["id"])
    assert current["status"] == "completed", current["steps"]
    m = current["steps"]["network"]["metrics"]
    assert (
        m["nodes"],
        m["edges"],
        m["directed_arcs"],
        m["weak_components"],
    ) == (3, 2, 3, 1)


def test_ai_review_uses_verified_metrics_and_binds_followup(
    client, monkeypatch
):
    pid = project(client)
    other = project(client, "Other review")
    context = {"area": region()}
    _, run = approve(client, pid, context)
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed"
    parent = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    calls = []

    class Model:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="review")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            if data.get("task") == "extract_scientific_requirements":
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [{"tool": "measure", "quote": "measured area"}]
                    },
                }
            calls.append(data)
            assert (
                pid not in prompt
                and run["id"] not in prompt
                and "coordinates" not in prompt
            )
            if "evidence" in data:
                return {
                    "focus": [{"step": "area", "metric": "area_m2"}],
                    "next_questions": [
                        "How sensitive is the measured area to boundary changes?"
                    ],
                }
            assert (
                data["prior_evidence"][0]["metrics"]["area_m2"]
                == parent["sections"][0]["metrics"]["area_m2"]
            )
            return {
                "title": "Follow-up",
                "steps": [{"id": "area", "tool": "measure"}],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    result = post(
        client,
        root(pid) + "/runs/" + run["id"] + "/review",
        {"question": "What was measured?"},
    )
    assert (
        result["facts"][0]["value"]
        == parent["sections"][0]["metrics"]["area_m2"]
    )
    assert (
        result["facts"][0]["output_sha256"]
        == parent["sections"][0]["output_sha256"]
    )
    assert result["parent"]["report_sha256"] == parent["report_sha256"]
    assert (
        client.post(
            root(other) + "/runs/" + run["id"] + "/review",
            json={"question": "Review"},
            headers=TOKEN,
        ).status_code
        == 404
    )
    assert (
        client.post(
            root(pid) + "/runs/" + run["id"] + "/review",
            json={"question": "Review"},
        ).status_code
        == 403
    )
    q = result["suggested_questions"][0]
    draft = post(
        client,
        root(pid) + "/plan",
        {"question": q, "context": context, "parent_run_id": run["id"]},
    )
    assert (
        draft["context"]["parent_research"]["report_sha256"]
        == parent["report_sha256"]
    )
    body = {
        "question": q,
        "context": context,
        "plan": draft["plan"],
        "plan_sha256": draft["plan_sha256"],
    }
    assert (
        client.post(root(pid) + "/runs", json=body, headers=TOKEN).status_code
        == 422
    )
    child = post(
        client, root(pid) + "/runs", {**body, "parent_run_id": run["id"]}, 201
    )
    assert child["context"]["parent_research"]["run_id"] == run["id"]
    assert len(calls) == 2


def test_ai_rejects_invented_metric_and_numeric_injection(client, monkeypatch):
    pid = project(client)
    _, run = approve(client, pid, {"area": region()})
    assert drive(client, pid, run["id"])["status"] == "completed"

    class Model:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="review")

        async def complete_json(self, *_):
            return {
                "focus": [{"step": "area", "metric": "invented_accuracy"}],
                "next_questions": [],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    endpoint = root(pid) + "/runs/" + run["id"] + "/review"
    assert (
        client.post(
            endpoint, json={"question": "Review"}, headers=TOKEN
        ).status_code
        == 422
    )
    from intelligence.research_intelligence import ReviewSelection

    with pytest.raises(ValueError):
        ReviewSelection.model_validate(
            {"focus": [{"step": "area", "metric": "area_m2", "value": 99999}]}
        )


def test_planner_repairs_missing_data_before_freezing(client, monkeypatch):
    pid = project(client)
    calls = []

    class Model:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="repair")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            if data.get("task") == "extract_scientific_requirements":
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {"tool": "measure", "quote": "Measure the area"}
                        ]
                    },
                }
            calls.append(data)
            if len(calls) == 1:
                assert data["unavailable_tool_inputs"]["terrain_summary"] == [
                    "dem"
                ]
                return {
                    "title": "Unavailable DEM",
                    "steps": [{"id": "terrain", "tool": "terrain_summary"}],
                }
            assert (
                "Unavailable tool inputs"
                in data["validation_issues"][0]["message"]
            )
            return {
                "title": "Measure available AOI",
                "steps": [{"id": "area", "tool": "measure"}],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    draft = post(
        client,
        root(pid) + "/plan",
        {
            "question": "Measure the area if DEM unavailable",
            "context": {"area": region()},
        },
    )
    assert draft["planner"]["schema_repaired"]
    assert draft["plan"]["steps"][0]["tool"] == "measure"
    assert get(client, root(pid) + "/runs")["runs"] == []


def test_live_planning_benchmark_oracle_distinguishes_correctness_and_outages():
    from tooling.research_ai_benchmark import CASES, score, profile, applicable

    cases = {c[0]: c for c in CASES}
    assert len(cases) == 25
    context = ResearchContext(area=region())

    def response(steps):
        return {
            "status": "requires_approval",
            "plan_sha256": "a" * 64,
            "plan": {"title": "Fixture", "steps": steps},
        }

    assert score(
        cases["area_en_alt"],
        200,
        response([{"id": "a", "tool": "measure"}]),
        context,
    )["passed"]
    assert not score(
        cases["area_en_alt"],
        200,
        response(
            [{"id": "a", "tool": "measure"}, {"id": "b", "tool": "topology_qa"}]
        ),
        context,
    )["passed"]
    assert score(
        cases["missing_dem"],
        422,
        {"detail": "Unavailable tool inputs: terrain_summary: dem"},
        context,
    )["passed"]
    assert not score(
        cases["missing_dem"],
        502,
        {"detail": "Unavailable tool inputs"},
        context,
    )["passed"]
    assert not score(
        cases["missing_dem"], 422, {"detail": "Not a GIS plan error"}, context
    )["passed"]
    assert not applicable(cases["terrain_en"], context)
    assert profile(context, "no_model").model_ids == []
    gate = [
        {"id": "a", "tool": "measure"},
        {
            "id": "qa",
            "tool": "topology_qa",
            "depends_on": ["a"],
            "when": {
                "source_step": "a",
                "metric": "area_m2",
                "operator": "gt",
                "threshold": 1000.0,
            },
        },
    ]
    assert score(cases["conditional"], 200, response(gate), context)["passed"]
    gate[1]["when"]["threshold"] = 1.0
    assert not score(cases["conditional"], 200, response(gate), context)[
        "passed"
    ]


def test_preregistered_decisions_are_sealed_and_refuse_tampered_metrics(client):
    pid = project(client)
    add_feature(client, pid, region(), "Measured polygon")
    context = {"area": region()}
    draft = post(
        client,
        root(pid) + "/plan",
        {"question": QUESTION, "context": context, "preset": "vector_review"},
    )
    import copy

    changed = copy.deepcopy(draft["plan"])
    changed["hypotheses"][0]["criteria"][0]["threshold"] = 99.0
    body = {
        "question": QUESTION,
        "context": context,
        "plan": changed,
        "plan_sha256": draft["plan_sha256"],
    }
    assert (
        client.post(root(pid) + "/runs", json=body, headers=TOKEN).status_code
        == 422
    )
    run = post(
        client, root(pid) + "/runs", {**body, "plan": draft["plan"]}, 201
    )
    assert drive(client, pid, run["id"])["status"] == "completed"
    report = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    assert report["decisions"]["hypotheses"][0]["status"] == "satisfied"
    from storage.database import _connect

    with _connect() as c:
        row = c.execute(
            "SELECT state FROM research_runs WHERE id=?", (run["id"],)
        ).fetchone()
        state = json.loads(row["state"])
        state["qa"]["metrics"]["issue_count"] = 99
        c.execute(
            "UPDATE research_runs SET state=? WHERE id=?",
            (json.dumps(state), run["id"]),
        )
    assert (
        client.get(
            root(pid) + "/runs/" + run["id"] + "/report", headers=TOKEN
        ).status_code
        == 422
    )


def test_model_selection_and_hypothesis_decision_oracles():
    from intelligence.research_decisions import evaluate_decisions

    plan = {
        "hypotheses": [
            {
                "id": "h",
                "statement": "threshold",
                "criteria": [
                    {
                        "step": "a",
                        "metric": "f1",
                        "operator": "ge",
                        "threshold": 0.8,
                    }
                ],
            }
        ],
        "model_selection": {
            "validation_steps": ["a", "b"],
            "minimum_precision": 0.7,
            "minimum_recall": 0.7,
            "minimum_f1": 0.8,
            "tie_tolerance": 0.001,
        },
    }

    def section(
        step, f1, status="completed", references=10, precision=0.9, recall=0.9
    ):
        return {
            "step": step,
            "status": status,
            "output_sha256": "a" * 64,
            "metrics": {
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "references": references,
            },
        }

    a, b = section("a", 0.85), section("b", 0.90)
    result = evaluate_decisions(plan, [a, b])
    assert result["hypotheses"][0]["status"] == "satisfied"
    assert result["model_selection"]["preferred_steps"] == ["b"]
    assert evaluate_decisions(plan, [a, section("b", 0.95, precision=0.6)])[
        "model_selection"
    ]["preferred_steps"] == ["a"]
    assert (
        evaluate_decisions(plan, [a, section("b", 0.85)])["model_selection"][
            "status"
        ]
        == "tie"
    )
    assert (
        evaluate_decisions(plan, [a, section("b", 0.85, references=9)])[
            "model_selection"
        ]["status"]
        == "inconclusive"
    )
    assert (
        evaluate_decisions(plan, [a, section("b", 0.99, status="failed")])[
            "model_selection"
        ]["status"]
        == "inconclusive"
    )
    result = evaluate_decisions(plan, [section("a", 0.5), section("b", 0.6)])
    assert result["hypotheses"][0]["status"] == "not_satisfied"
    assert result["model_selection"]["status"] == "no_eligible_candidate"
    assert (
        evaluate_decisions(plan, [section("a", None), b])["hypotheses"][0][
            "status"
        ]
        == "inconclusive"
    )


def test_invalid_preregistered_comparisons_and_indices():
    from intelligence.research_plan import route_models
    from intelligence.research_intelligence import validate_capability, capabilities

    a = {"id": "a", "bands": [1, 2, 3]}
    b = {"id": "b", "bands": [1, 2, 3]}
    assert route_models([a, b], "single", 64, 1) == (b, None)
    assert route_models([a, b], "ensemble", 128, 1) == (b, a)
    with pytest.raises(ValueError):
        route_models([a, b], "single", 64, 3)
    plan = Plan.model_validate(
        {
            "title": "Bad route",
            "steps": [
                {
                    "id": "x",
                    "tool": "building_extraction",
                    "params": {"strategy": "single", "model_index": 1},
                }
            ],
        }
    )
    with pytest.raises(ValueError):
        validate_capability(
            plan,
            capabilities(
                ResearchContext(
                    area=region(), image_id="image", model_ids=["a"]
                )
            ),
        )
    with pytest.raises(ValueError):
        Plan.model_validate(
            {
                "title": "Bad metric",
                "steps": [{"id": "a", "tool": "measure"}],
                "hypotheses": [
                    {
                        "id": "h",
                        "statement": "invented accuracy",
                        "criteria": [
                            {
                                "step": "a",
                                "metric": "f1",
                                "operator": "gt",
                                "threshold": 0.8,
                            }
                        ],
                    }
                ],
            }
        )
    steps = [
        {
            "id": "a",
            "tool": "building_extraction",
            "params": {"strategy": "single", "model_index": 0},
        },
        {
            "id": "b",
            "tool": "building_extraction",
            "params": {"strategy": "single", "model_index": 1},
        },
        {
            "id": "v1",
            "tool": "building_reference_validation",
            "depends_on": ["a"],
            "params": {"source_step": "a", "iou_threshold": 0.5},
        },
        {
            "id": "v2",
            "tool": "building_reference_validation",
            "depends_on": ["b"],
            "params": {"source_step": "b", "iou_threshold": 0.75},
        },
    ]
    with pytest.raises(ValueError):
        Plan.model_validate(
            {
                "title": "Unfair comparison",
                "steps": steps,
                "model_selection": {"validation_steps": ["v1", "v2"]},
            }
        )


def test_paired_reference_protocol_oracles():
    from copy import deepcopy
    from intelligence.research_statistics import evaluate_reference_protocol, wilson, exact_discordance, validate_cohort
    from intelligence.research_plan import ModelSelection
    from orchestration.reproducibility import canonical_hash
    import math

    assert wilson(10, 10) == pytest.approx([0.7224672001, 1.0])
    assert wilson(0, 10) == pytest.approx([0.0, 0.2775327999])
    assert exact_discordance(0, 6) == pytest.approx(0.03125)
    assert exact_discordance(0, 0) == 1.0
    assert exact_discordance(3, 3) == 1.0
    assert math.isfinite(exact_discordance(250, 250))
    rule = ModelSelection(
        validation_steps=["a", "b", "c"],
        minimum_references=6,
        minimum_predictions=1,
        minimum_valid_fraction=0.95,
    ).model_dump()
    ids = [canonical_hash({"reference": j}) for j in range(6)]

    def section(s, hits, n):
        observations = [
            {
                "reference_sha256": identity,
                "area_m2": area,
                "matched_iou": 0.8 if j in hits else None,
            }
            for j, (identity, area) in enumerate(
                zip(ids, [40.0, 80.0, 100.0, 200.0, 500.0, 1000.0])
            )
        ]
        return {
            "step": s,
            "status": "completed",
            "output_sha256": "a" * 64,
            "metrics": {
                "predictions": n,
                "references": 6,
                "matched": len(hits),
            },
            "comparison_evidence": {
                "observations": observations,
                "cohort_sha256": canonical_hash(ids),
                "support": {
                    "sha256": "b" * 64,
                    "aoi_pixels": 100,
                    "valid_pixels": 100,
                    "valid_fraction": 1.0,
                },
                "source_sha256": {"source": "c" * 64},
                "iou_threshold": 0.5,
            },
        }

    a = section("a", set(range(6)), 6)
    b = section("b", set(), 6)
    c = section("c", {0, 2, 4}, 3)
    steps = {"a": a, "b": b, "c": c}
    result = evaluate_reference_protocol(rule, steps)
    assert result["status"] == "preferred" and result["preferred_steps"] == [
        "a"
    ]
    assert result["candidates"][0]["f1"] == 1.0
    assert result["candidates"][1]["f1"] == 0.0
    assert result["candidates"][2]["size_strata"] == [
        {"size": "under_100_m2", "references": 2, "matched": 1, "recall": 0.5},
        {"size": "100_to_500_m2", "references": 2, "matched": 1, "recall": 0.5},
        {
            "size": "at_least_500_m2",
            "references": 2,
            "matched": 1,
            "recall": 0.5,
        },
    ]
    ab = next(
        x for x in result["paired_recall"] if x["a"] == "a" and x["b"] == "b"
    )
    assert ab["recall_difference_b_minus_a"] == -1.0
    assert ab["p_exact"] == 0.03125 and ab["p_holm"] == 0.09375
    assert (
        evaluate_reference_protocol({**rule, "minimum_references": 30}, steps)[
            "status"
        ]
        == "inconclusive"
    )
    assert evaluate_reference_protocol(
        {
            **rule,
            "minimum_recall": 1.0,
            "minimum_f1": 1.0,
            "minimum_precision": 1.0,
        },
        steps,
    )["preferred_steps"] == ["a"]
    for field, value in (
        (
            "support",
            {
                "sha256": "d" * 64,
                "aoi_pixels": 100,
                "valid_pixels": 100,
                "valid_fraction": 1.0,
            },
        ),
        ("source_sha256", {"source": "e" * 64}),
        ("iou_threshold", 0.75),
    ):
        changed = deepcopy(steps)
        changed["b"]["comparison_evidence"][field] = value
        decision = evaluate_reference_protocol(rule, changed)
        assert (
            decision["status"] == "inconclusive"
            and decision["preferred_steps"] == []
        )
    changed = deepcopy(steps)
    changed["b"]["comparison_evidence"]["support"].update(
        valid_pixels=90, valid_fraction=0.9
    )
    assert (
        evaluate_reference_protocol(rule, changed)["status"] == "inconclusive"
    )
    changed = deepcopy(steps)
    changed["b"]["comparison_evidence"]["observations"][0][
        "reference_sha256"
    ] = ("f" * 64)
    with pytest.raises(ValueError):
        validate_cohort(
            changed["b"]["comparison_evidence"], changed["b"]["metrics"], 0.5
        )
    changed = deepcopy(steps)
    changed["b"]["comparison_evidence"]["observations"][0]["matched_iou"] = 0.8
    assert (
        evaluate_reference_protocol(rule, changed)["status"] == "inconclusive"
    )
    changed = deepcopy(steps)
    del changed["b"]["comparison_evidence"]
    assert (
        evaluate_reference_protocol(rule, changed)["status"] == "inconclusive"
    )
    assert evaluate_reference_protocol(
        {**rule, "ranking": "wilson_lower_f1"}, steps
    )["preferred_steps"] == ["a"]


def test_reference_protocol_does_not_confuse_support_counts_with_spatial_identity():
    from intelligence.research_statistics import validate_cohort, evaluate_reference_protocol
    from intelligence.research_plan import ModelSelection
    from orchestration.reproducibility import canonical_hash

    ids = [canonical_hash(i) for i in range(2)]

    def section(s, digest):
        return {
            "step": s,
            "status": "completed",
            "output_sha256": "a" * 64,
            "metrics": {"predictions": 2, "references": 2, "matched": 2},
            "comparison_evidence": {
                "observations": [
                    {
                        "reference_sha256": x,
                        "area_m2": 100.0,
                        "matched_iou": 1.0,
                    }
                    for x in ids
                ],
                "cohort_sha256": canonical_hash(ids),
                "support": {
                    "sha256": digest,
                    "aoi_pixels": 4,
                    "valid_pixels": 4,
                    "valid_fraction": 1.0,
                },
                "source_sha256": {"same": "c" * 64},
                "iou_threshold": 0.5,
            },
        }

    rule = ModelSelection(
        validation_steps=["a", "b"], minimum_references=2, minimum_predictions=2
    ).model_dump()
    assert (
        evaluate_reference_protocol(
            rule, {"a": section("a", "a" * 64), "b": section("b", "b" * 64)}
        )["status"]
        == "inconclusive"
    )
    assert (
        evaluate_reference_protocol(
            rule, {"a": section("a", "a" * 64), "b": section("b", "a" * 64)}
        )["status"]
        == "tie"
    )
    # A changed geometry-bound reference ID with a valid replacement digest is
    # still a different cohort, even though counts and scores agree.
    different = section("b", "a" * 64)
    different["comparison_evidence"]["observations"][0]["reference_sha256"] = (
        "d" * 64
    )
    different["comparison_evidence"]["cohort_sha256"] = canonical_hash(
        ["d" * 64, ids[1]]
    )
    validate_cohort(different["comparison_evidence"], different["metrics"], 0.5)
    assert (
        evaluate_reference_protocol(
            rule, {"a": section("a", "a" * 64), "b": different}
        )["status"]
        == "inconclusive"
    )


def optimization_plan():
    steps = []
    for label, threshold, area in (
        ("baseline", 0.5, 100.0),
        ("strict", 0.65, 150.0),
        ("recall", 0.35, 0.0),
    ):
        steps.extend(
            [
                {
                    "id": label,
                    "tool": "building_extraction",
                    "params": {
                        "strategy": "single",
                        "model_index": 0,
                        "instance_mode": "connected",
                        "probability_threshold": threshold,
                        "minimum_area_m2": area,
                    },
                },
                {
                    "id": "v_" + label,
                    "tool": "building_reference_validation",
                    "depends_on": [label],
                    "params": {"source_step": label},
                },
            ]
        )
    return Plan.model_validate(
        {
            "title": "Adaptive numerical calibration",
            "steps": steps,
            "optimization": {
                "validation_steps": ["v_baseline", "v_strict", "v_recall"],
                "max_trials": 2,
                "patience": 1,
                "minimum_references": 2,
                "minimum_predictions": 1,
                "minimum_valid_fraction": 1.0,
                "minimum_precision": 0.99,
                "minimum_recall": 0.99,
                "minimum_f1": 0.99,
                "small_recall_target": 1.0,
                "minimum_small_references": 1,
            },
        }
    )


@pytest.mark.parametrize("autonomous", [False, True])
def test_real_adaptive_calibration_preserves_budget_and_selects_recall_variant(
    client, monkeypatch, tmp_path, autonomous
):
    pid = project(client)
    add_feature(client, pid, region(12, 12, 18, 18), "Small reference")
    add_feature(client, pid, region(38, 34, 50, 46), "Large reference")
    layer = client.get("/projects/" + pid + "/workspace").json()["layers"][0][
        "id"
    ]
    image = np.full((3, 64, 64), 20, np.uint8)
    image[0] = 0
    image[0, 12:18, 12:18] = 255
    image[0, 34:46, 38:50] = 255
    context = {
        "area": region(),
        "image_id": raster(tmp_path, "calibration", image),
        "model_ids": models(tmp_path)[:1],
        "reference_layer_id": layer,
        "reference_complete_confirmed": True,
    }
    parsed = optimization_plan()
    question = (
        "Improve small-building recall on the designated calibration reference."
    )
    from intelligence.research_plan import freeze_context, seal

    frozen = freeze_context(
        pid, ResearchContext.model_validate(context), parsed
    )
    frozen["question"] = question
    body = {
        "question": question,
        "context": context,
        "plan": parsed.model_dump(mode="json"),
        "plan_sha256": seal(pid, parsed, frozen),
        "autonomous": autonomous,
    }
    from copy import deepcopy

    forged = deepcopy(body)
    forged["plan"]["optimization"]["minimum_f1"] = 0.5
    assert (
        client.post(root(pid) + "/runs", json=forged, headers=TOKEN).status_code
        == 422
    )
    run = post(client, root(pid) + "/runs", body, 201)
    uid = run["id"]
    from orchestration.queue import list_jobs

    if autonomous:
        end = time.monotonic() + 90
        while time.monotonic() < end:
            current = get(client, root(pid) + "/runs/" + uid)
            if current["status"] in engine.TERMINAL:
                break
            time.sleep(0.1)
    else:
        # A persisted reservation survives backpressure before submission.
        monkeypatch.setenv("GEOFATHOM_EXTERNAL_WORKER", "1")
        import orchestration.queue as queue
        from storage.database import database_path, StorageError

        real_queue = queue.queue_job

        def backpressure(*args, **kwargs):
            raise StorageError("Local background job queue is full.")

        monkeypatch.setattr(queue, "queue_job", backpressure)
        reserved = engine.advance(pid, uid)
        assert reserved["steps"]["baseline"]["optimization_trial"]["round"] == 1
        assert list_jobs(pid) == []
        monkeypatch.setattr(queue, "queue_job", real_queue)
        # Repeated concurrent calls cannot allocate more trial pairs.
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda _: engine.advance(pid, uid), range(12)))
        assert len(list_jobs(pid)) == 1
        for _ in range(12):
            current = engine.advance(pid, uid)
            if current["status"] in engine.TERMINAL:
                break
            for node in current["steps"].values():
                if node["status"] == "queued":
                    queue._worker(
                        node["job_id"], str(database_path().resolve())
                    )
    assert current["status"] == "completed", current["steps"]
    assert current["steps"]["v_baseline"]["metrics"]["recall"] == pytest.approx(
        0.5
    )
    assert current["steps"]["v_recall"]["metrics"]["recall"] == pytest.approx(
        1.0
    )
    assert current["steps"]["v_recall"]["metrics"]["f1"] == pytest.approx(1.0)
    assert current["steps"]["strict"]["status"] == "not_applicable"
    assert current["steps"]["v_strict"]["status"] == "not_applicable"
    assert len(list_jobs(pid)) == 4
    report = get(client, root(pid) + "/runs/" + uid + "/report")
    opt = report["optimization"]
    assert opt["stop_reason"] == "target_met"
    assert opt["incumbent"] == "v_recall"
    assert opt["reserved_trials"] == opt["completed_trials"] == 2
    assert opt["job_budget"] == 4
    assert opt["reserved_model_passes"] == 2 and opt["model_pass_budget"] == 4
    assert opt["observed_job_latency_seconds"] >= 0
    assert opt["pareto_steps"] == ["v_recall"]
    assert opt["objective_history"][0]["maximum_deficit"] == 1.0
    assert opt["objective_history"][1]["maximum_deficit"] == 0.0
    assert opt["objective_history"][1]["meaningful_gain"]
    assert [r["extraction"] for r in opt["trials"]] == ["baseline", "recall"]
    assert "Recall shortfall" in opt["trials"][1]["reason"]
    assert opt["comparison"]["candidates"][0]["size_strata"][0]["recall"] == 0.0
    assert opt["comparison"]["candidates"][1]["size_strata"][0]["recall"] == 1.0
    assert (
        get(client, root(pid) + "/runs/" + uid + "/report")["report_sha256"]
        == report["report_sha256"]
    )
    md = client.get(
        root(pid) + "/runs/" + uid + "/report?format=markdown", headers=TOKEN
    )
    assert (
        md.status_code == 200
        and "Adaptive calibration" in md.text
        and "target_met" in md.text
    )
    assert (
        "Spatial block recall sensitivity" in md.text
        and "Insufficient occupied" in md.text
    )
    from intelligence.research_intelligence import safe_optimization

    assert (
        safe_optimization(report)["spatial_block_recall"]
        == opt["comparison"]["spatial_block_recall"]
    )
    assert (
        engine.advance(pid, uid)["status"] == "completed"
        and len(list_jobs(pid)) == 4
    )
    if autonomous:
        # A geographically separate raster contains only the large building.
        # The locked calibrated model must report lower holdout recall, rather
        # than tune thresholds again to conceal the missed reference.
        from storage.workspace import add_layer, add_in_layer

        other = add_layer(pid, "Independent geographic holdout")["id"]
        add_in_layer(
            pid,
            [
                {"name": "Small holdout", "geometry": region(212, 12, 218, 18)},
                {"name": "Large holdout", "geometry": region(238, 34, 250, 46)},
            ],
            other,
        )
        separate = image.copy()
        separate[0, 12:18, 12:18] = 0
        hold_context = {
            **context,
            "area": region(204, 4, 260, 60),
            "image_id": raster(tmp_path, "holdout", separate, 200),
            "reference_layer_id": other,
            "holdout_unused_confirmed": True,
        }
        request = {
            "question": "Evaluate the frozen winner on new data.",
            "context": hold_context,
            "preset": "building_holdout",
            "parent_run_id": uid,
        }
        for changes in (
            {"holdout_unused_confirmed": False},
            {"reference_layer_id": layer},
            {"area": context["area"], "image_id": context["image_id"]},
            {"memory_mb": 128},
            {"max_pixels": 8192},
        ):
            rejected = client.post(
                root(pid) + "/plan",
                json={**request, "context": {**hold_context, **changes}},
                headers=TOKEN,
            )
            assert rejected.status_code == 422, rejected.text
        draft = post(client, root(pid) + "/plan", request)
        assert (
            draft["planner"]["mode"] == "locked_holdout"
            and draft["plan"]["holdout"]
        )
        assert draft["plan"]["steps"][0]["params"] == parsed.steps[4].params
        assert (
            draft["context"]["holdout_receipt"]["parent_report_sha256"]
            == report["report_sha256"]
        )
        assert (
            draft["context"]["holdout_receipt"][
                "expected_small_reference_count"
            ]
            == 1
        )
        approval = {
            "question": request["question"],
            "context": hold_context,
            "plan": draft["plan"],
            "plan_sha256": draft["plan_sha256"],
            "parent_run_id": uid,
        }
        changed = deepcopy(approval)
        changed["plan"]["steps"][0]["params"]["probability_threshold"] = 0.1
        assert (
            client.post(
                root(pid) + "/runs", json=changed, headers=TOKEN
            ).status_code
            == 422
        )
        # Two concurrent approvals cannot create two evaluations of one parent.
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(
                pool.map(
                    lambda _: client.post(
                        root(pid) + "/runs", json=approval, headers=TOKEN
                    ),
                    range(2),
                )
            )
        assert sorted(r.status_code for r in responses) == [201, 422]
        held = next(r.json() for r in responses if r.status_code == 201)
        final = drive(client, pid, held["id"])
        assert final["status"] == "completed", final["steps"]
        outcome = get(client, root(pid) + "/runs/" + held["id"] + "/report")[
            "holdout_validation"
        ]
        assert outcome["status"] == "targets_not_met"
        assert outcome["candidate"]["recall"] == pytest.approx(0.5)
        assert outcome["holdout_minus_calibration"]["recall"] == pytest.approx(
            -0.5
        )
        assert len(list_jobs(pid)) == 6
        assert (
            client.post(
                root(pid) + "/plan", json=request, headers=TOKEN
            ).status_code
            == 422
        )
        # Holdout metrics must not feed the automatic calibration planner.
        follow = {
            "question": "Tune parameters using the holdout results.",
            "context": hold_context,
            "parent_run_id": held["id"],
        }
        assert (
            client.post(
                root(pid) + "/plan", json=follow, headers=TOKEN
            ).status_code
            == 422
        )
        exported = client.get(
            root(pid) + "/runs/" + held["id"] + "/report?format=markdown",
            headers=TOKEN,
        )
        assert (
            exported.status_code == 200
            and "Locked geographic holdout" in exported.text
        )


def test_optimization_policy_rejects_budget_duplicates_and_unapproved_work():
    from intelligence.research_plan import preset

    data = optimization_plan().model_dump(mode="json")
    from copy import deepcopy

    for key, value in (
        ("max_trials", 4),
        ("patience", 2),
        ("validation_steps", ["v_baseline", "v_baseline"]),
    ):
        changed = deepcopy(data)
        changed["optimization"][key] = value
        with pytest.raises(ValueError):
            Plan.model_validate(changed)
    changed = deepcopy(data)
    changed["steps"].append({"id": "other", "tool": "measure"})
    with pytest.raises(ValueError):
        Plan.model_validate(changed)
    changed = deepcopy(data)
    changed["steps"][3]["params"]["iou_threshold"] = 0.75
    with pytest.raises(ValueError):
        Plan.model_validate(changed)
    campaign = preset("building_optimization")
    assert len(campaign.steps) == 12 and campaign.optimization.max_trials == 4


def test_optimization_stops_and_diagnoses_using_verified_cohorts():
    from intelligence.research_optimization import decision, reserve, stop_pending
    from copy import deepcopy

    plan = optimization_plan()
    state = {s.id: {"status": "pending"} for s in plan.steps}
    initial = decision(plan, state, {})
    assert initial["next_validation"] == "v_baseline"
    assert reserve(plan, state, initial)
    assert not reserve(plan, state, initial)
    assert decision(plan, state, {})["next_validation"] == "v_baseline"
    ids = [canonical_hash({"reference": j}) for j in range(2)]

    def section(s, hits, n=1):
        observations = [
            {
                "reference_sha256": identity,
                "area_m2": area,
                "matched_iou": 0.9 if j in hits else None,
            }
            for j, (identity, area) in enumerate(zip(ids, [36.0, 144.0]))
        ]
        return {
            "step": s,
            "status": "completed",
            "output_sha256": "a" * 64,
            "metrics": {
                "predictions": n,
                "references": 2,
                "matched": len(hits),
            },
            "comparison_evidence": {
                "observations": observations,
                "cohort_sha256": canonical_hash(ids),
                "support": {
                    "sha256": "b" * 64,
                    "aoi_pixels": 100,
                    "valid_pixels": 100,
                    "valid_fraction": 1.0,
                },
                "source_sha256": {"image": "c" * 64},
                "iou_threshold": 0.5,
            },
        }

    state["baseline"]["status"] = state["v_baseline"]["status"] = "completed"
    evidence = {"v_baseline": section("v_baseline", {1})}
    choice = decision(plan, state, evidence)
    assert (
        choice["next_validation"] == "v_recall"
        and "Recall shortfall" in choice["diagnosis"]
    )
    assert reserve(plan, state, choice)
    state["recall"]["status"] = state["v_recall"]["status"] = "completed"
    evidence["v_recall"] = section("v_recall", {1})
    result = decision(plan, state, evidence)
    assert result["stop_reason"] == "trial_budget_exhausted"
    assert result["incumbent"] == "v_baseline"
    changed = deepcopy(evidence)
    changed["v_recall"]["comparison_evidence"]["support"]["sha256"] = "d" * 64
    assert (
        decision(plan, state, changed)["stop_reason"] == "inconclusive_evidence"
    )
    stop_pending(state, result["stop_reason"])
    assert state["strict"]["status"] == "not_applicable"
    assert (
        decision(plan, state, evidence)["stop_reason"]
        == "trial_budget_exhausted"
    )
    state["v_recall"]["status"] = "failed"
    assert decision(plan, state, evidence)["stop_reason"] == "trial_failed"
    state["v_recall"]["status"] = "cancelled"
    assert decision(plan, state, evidence)["stop_reason"] == "cancelled"


def test_optimization_rejects_unreserved_work_and_invalid_trace():
    from intelligence.research_optimization import decision, reserve

    plan = optimization_plan()
    state = {s.id: {"status": "pending"} for s in plan.steps}
    reserve(plan, state, decision(plan, state, {}))
    state["strict"]["status"] = "queued"
    with pytest.raises(ValueError, match="Unreserved"):
        decision(plan, state, {})
    state["strict"]["status"] = "pending"
    state["baseline"]["optimization_trial"]["round"] = 2
    with pytest.raises(ValueError, match="round order"):
        decision(plan, state, {})


def test_objective_aware_search_and_model_pass_budget():
    from intelligence.research_optimization import decision, reserve, model_pass_costs
    from copy import deepcopy

    data = optimization_plan().model_dump(mode="json")
    data["optimization"].update(max_trials=3, patience=1, max_model_passes=2)
    # A single approved model route costs one, an ensemble two, regardless of
    # the number of tiled ONNX calls actually used by the raster engine.
    data["steps"][2]["params"]["strategy"] = "ensemble"
    plan = Plan.model_validate(data)
    context = {
        "models": [
            {"id": "a", "bands": [1, 2, 3]},
            {"id": "b", "bands": [1, 2, 3]},
        ],
        "memory_mb": 128,
    }
    costs = model_pass_costs(plan, context)
    assert costs == {"v_baseline": 1, "v_strict": 2, "v_recall": 1}
    state = {s.id: {"status": "pending"} for s in plan.steps}
    reserve(plan, state, decision(plan, state, {}, costs))
    ids = [canonical_hash({"reference": j}) for j in range(2)]

    def section(s, hits, n):
        return {
            "step": s,
            "status": "completed",
            "output_sha256": "a" * 64,
            "metrics": {
                "predictions": n,
                "references": 2,
                "matched": len(hits),
            },
            "comparison_evidence": {
                "observations": [
                    {
                        "reference_sha256": identity,
                        "area_m2": area,
                        "matched_iou": 0.9 if j in hits else None,
                    }
                    for j, (identity, area) in enumerate(
                        zip(ids, [36.0, 144.0])
                    )
                ],
                "cohort_sha256": canonical_hash(ids),
                "support": {
                    "sha256": "b" * 64,
                    "aoi_pixels": 100,
                    "valid_pixels": 100,
                    "valid_fraction": 1.0,
                },
                "source_sha256": {"image": "c" * 64},
                "iou_threshold": 0.5,
            },
        }

    state["baseline"]["status"] = state["v_baseline"]["status"] = "completed"
    evidence = {"v_baseline": section("v_baseline", {1}, 1)}
    first = decision(plan, state, evidence, costs)
    assert first["next_validation"] == "v_recall"
    reserve(plan, state, first)
    state["recall"]["status"] = state["v_recall"]["status"] = "completed"
    # Recall improves, precision drops. F1 is unchanged (2/3), so the former
    # score-only convergence rule would have discarded this improvement.
    evidence["v_recall"] = section("v_recall", {0, 1}, 4)
    final = decision(plan, state, evidence, costs)
    assert final["stop_reason"] == "model_pass_budget_exhausted"
    assert final["incumbent"] == "v_recall"
    assert final["reserved_model_passes"] == 2
    assert final["objective_history"][1]["meaningful_gain"]
    assert final["objective_history"][1]["rounds_without_gain"] == 0
    assert final["objective_history"][1]["rank_score"] == pytest.approx(
        final["objective_history"][0]["rank_score"]
    )
    assert set(final["pareto_steps"]) == {"v_baseline", "v_recall"}
    invalid = deepcopy(state)
    invalid["strict"]["optimization_trial"] = {"round": 3, "reason": "invalid"}
    with pytest.raises(ValueError, match="model-pass budget"):
        decision(plan, invalid, evidence, costs)
    with pytest.raises(ValueError, match="resolved route costs"):
        decision(plan, state, evidence)


def test_model_pass_budget_refuses_baseline_before_any_reservation():
    from intelligence.research_optimization import decision

    data = optimization_plan().model_dump(mode="json")
    data["optimization"]["max_model_passes"] = 1
    plan = Plan.model_validate(data)
    state = {s.id: {"status": "pending"} for s in plan.steps}
    result = decision(
        plan, state, {}, {"v_baseline": 2, "v_strict": 1, "v_recall": 1}
    )
    assert result["stop_reason"] == "model_pass_budget_exhausted"
    assert result["reserved_trials"] == 0
    assert result["reserved_model_passes"] == 0


def _revision_root(client, pid, context, steps):
    from intelligence.research_plan import freeze_context, seal

    plan = Plan.model_validate(
        {"title": "Initial revision study", "steps": steps}
    )
    frozen = freeze_context(pid, ResearchContext.model_validate(context), plan)
    frozen["question"] = QUESTION
    return post(
        client,
        root(pid) + "/runs",
        {
            "question": QUESTION,
            "context": context,
            "plan": plan.model_dump(mode="json"),
            "plan_sha256": seal(pid, plan, frozen),
        },
        201,
    )


def test_revision_reuses_transitive_gis_checkpoints_and_seals_approval(
    client, monkeypatch
):
    pid = project(client)
    add_feature(client, pid, region(10, 10, 20, 20), "Test building")
    run = _revision_root(
        client,
        pid,
        {"area": region()},
        [
            {"id": "area", "tool": "measure"},
            {"id": "select", "tool": "spatial_select", "depends_on": ["area"]},
        ],
    )
    parent = drive(client, pid, run["id"])
    assert parent["status"] == "completed"
    original = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    from orchestration.queue import list_jobs

    assert len(list_jobs(pid)) == 2
    envelope = {
        "allowed_tools": ["spatial_statistics"],
        "max_new_jobs": 1,
        "max_model_passes": 0,
    }
    patch = {
        "title": "Summarize selected objects",
        "reason": "Use the measured selection to quantify object counts.",
        "evidence_steps": ["select"],
        "reuse": ["select"],
        "steps": [
            {
                "id": "stats",
                "tool": "spatial_statistics",
                "depends_on": ["select"],
                "params": {"source_step": "select"},
            }
        ],
    }

    class Model:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="revision")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            assert (
                "coordinates" not in prompt
                and pid not in prompt
                and run["id"] not in prompt
            )
            assert data["previous_steps"][1]["status"] == "completed"
            assert "metrics" in data["previous_steps"][1]
            return patch

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    endpoint = root(pid) + "/runs/" + run["id"]
    assert (
        client.post(
            endpoint + "/replan", json={"envelope": envelope}
        ).status_code
        == 403
    )
    response = post(client, endpoint + "/replan", {"envelope": envelope})
    assert response["run"] is None and len(list_jobs(pid)) == 2
    proposal = response["proposal"]
    receipt = proposal["context"]["revision_receipt"]
    assert (
        set(receipt["checkpoints"]) == {"area", "select"}
        and receipt["new_jobs"] == 1
    )
    assert receipt["parent_report_sha256"] == original["report_sha256"]
    approval = {
        "envelope": envelope,
        "patch": receipt["patch"],
        "plan_sha256": proposal["plan_sha256"],
    }
    from copy import deepcopy

    tampered = deepcopy(approval)
    tampered["envelope"]["max_new_jobs"] = 2
    assert (
        client.post(
            endpoint + "/approve-revision", json=tampered, headers=TOKEN
        ).status_code
        == 422
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(
            pool.map(
                lambda _: client.post(
                    endpoint + "/approve-revision", json=approval, headers=TOKEN
                ),
                range(2),
            )
        )
    assert sorted(r.status_code for r in responses) == [201, 422]
    revised = next(r.json() for r in responses if r.status_code == 201)
    result = drive(client, pid, revised["id"])
    assert result["status"] == "completed", result["steps"]
    for sid in ("area", "select"):
        assert result["steps"][sid]["job_id"] == parent["steps"][sid]["job_id"]
    assert len(list_jobs(pid)) == 3
    document = get(client, root(pid) + "/runs/" + revised["id"] + "/report")
    assert set(document["revision"]["reused_steps"]) == {"area", "select"}
    assert document["revision"]["executed_new_steps"] == ["stats"]
    assert (
        get(client, endpoint + "/report")["report_sha256"]
        == original["report_sha256"]
    )
    assert (
        client.post(
            endpoint + "/replan", json={"envelope": envelope}, headers=TOKEN
        ).status_code
        == 422
    )
    from intelligence.research_revision import Envelope, Patch, prepare, create

    next_envelope = Envelope(allowed_tools=["topology_qa"], max_new_jobs=1)
    next_patch = Patch.model_validate(
        {
            "title": "Extend topology review",
            "reason": "Check geometry quality for the measured population.",
            "evidence_steps": ["stats"],
            "reuse": ["stats"],
            "steps": [
                {"id": "qa", "tool": "topology_qa", "depends_on": ["stats"]}
            ],
        }
    )
    next_proposal, _ = prepare(pid, revised["id"], next_envelope, next_patch)
    grandchild = create(
        pid,
        revised["id"],
        next_envelope,
        next_patch,
        next_proposal["plan_sha256"],
        autonomous=False,
    )
    assert drive(client, pid, grandchild["id"])["status"] == "completed"
    grand_report = get(
        client, root(pid) + "/runs/" + grandchild["id"] + "/report"
    )
    assert grand_report["revision"]["round"] == 2
    assert grand_report["revision"]["cumulative_new_jobs"] == 2
    assert set(grand_report["revision"]["reused_steps"]) == {
        "area",
        "select",
        "stats",
    }
    assert len(list_jobs(pid)) == 4
    assert (
        grand_report["revision"]["checkpoints"]["area"]["run_id"] == run["id"]
    )
    from storage.database import _connect

    with _connect() as c:
        row = c.execute(
            "SELECT state FROM research_runs WHERE id=?", (revised["id"],)
        ).fetchone()
        state = json.loads(row["state"])
        state["select"]["metrics"]["matching_features"] = 987
        c.execute(
            "UPDATE research_runs SET state=? WHERE id=?",
            (json.dumps(state), revised["id"]),
        )
    assert (
        client.get(
            root(pid) + "/runs/" + revised["id"] + "/report", headers=TOKEN
        ).status_code
        == 422
    )
    assert (
        client.get(
            root(pid) + "/runs/" + grandchild["id"] + "/report", headers=TOKEN
        ).status_code
        == 422
    )


def test_revision_auto_execute_reuses_real_onnx_output_without_model_pass(
    client, monkeypatch, tmp_path
):
    pid = project(client)
    image = np.zeros((3, 64, 64), np.uint8)
    image[0, 12:24, 12:24] = 255
    context = {
        "area": region(),
        "image_id": raster(tmp_path, "revision-image", image),
        "model_ids": models(tmp_path)[:1],
    }
    run = _revision_root(
        client,
        pid,
        context,
        [
            {
                "id": "buildings",
                "tool": "building_extraction",
                "params": {
                    "strategy": "single",
                    "minimum_area_m2": 0.0,
                    "instance_mode": "connected",
                },
            }
        ],
    )
    parent = drive(client, pid, run["id"])
    assert parent["status"] == "completed", parent["steps"]
    envelope = {
        "allowed_tools": ["building_statistics"],
        "max_new_jobs": 1,
        "max_model_passes": 0,
    }
    from intelligence.research_revision import Envelope, Patch, prepare

    with pytest.raises(ValueError, match="model-pass budget"):
        prepare(
            pid,
            run["id"],
            Envelope(
                allowed_tools=["building_extraction"],
                max_new_jobs=1,
                max_model_passes=0,
            ),
            Patch.model_validate(
                {
                    "title": "Unfunded model trial",
                    "reason": "Try a new threshold.",
                    "evidence_steps": ["buildings"],
                    "steps": [
                        {
                            "id": "variant",
                            "tool": "building_extraction",
                            "params": {
                                "strategy": "single",
                                "probability_threshold": 0.3,
                            },
                        }
                    ],
                }
            ),
        )

    class Model:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="revision")

        async def complete_json(self, *_):
            return {
                "title": "Measure footprints",
                "reason": "Summarize the existing extraction.",
                "evidence_steps": ["buildings"],
                "reuse": ["buildings"],
                "steps": [
                    {
                        "id": "footprints",
                        "tool": "building_statistics",
                        "depends_on": ["buildings"],
                        "params": {"source_step": "buildings"},
                    }
                ],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    response = post(
        client,
        root(pid) + "/runs/" + run["id"] + "/replan",
        {"envelope": envelope, "execute": True},
    )
    child = response["run"]
    assert child and child["autonomous"]
    result = drive(client, pid, child["id"])
    assert result["status"] == "completed", result["steps"]
    assert (
        result["steps"]["buildings"]["job_id"]
        == parent["steps"]["buildings"]["job_id"]
    )
    assert result["steps"]["footprints"]["metrics"]["retained_candidates"] == 1
    from orchestration.queue import list_jobs

    assert len(list_jobs(pid)) == 2
    document = get(client, root(pid) + "/runs/" + child["id"] + "/report")
    assert document["revision"]["model_passes"] == 0


def test_revision_rejects_unapproved_work_duplicate_and_input_drift(client):
    from intelligence.research_revision import Envelope, Patch, prepare

    pid = project(client)
    add_feature(client, pid, region(10, 10, 20, 20), "Initial reference")
    run = _revision_root(
        client,
        pid,
        {"area": region()},
        [{"id": "select", "tool": "spatial_select"}],
    )
    assert drive(client, pid, run["id"])["status"] == "completed"
    envelope = Envelope(allowed_tools=["spatial_statistics"], max_new_jobs=1)
    data = {
        "title": "Revision",
        "reason": "Analyze selected objects",
        "evidence_steps": ["select"],
        "reuse": ["select"],
        "steps": [
            {
                "id": "stats",
                "tool": "spatial_statistics",
                "depends_on": ["select"],
                "params": {"source_step": "select"},
            }
        ],
    }
    from copy import deepcopy

    for changes in (
        {"evidence_steps": ["invented"]},
        {"reuse": ["missing"]},
        {"steps": [{"id": "different", "tool": "measure"}]},
        {
            "steps": [
                {
                    "id": "select",
                    "tool": "spatial_statistics",
                    "depends_on": ["select"],
                    "params": {"source_step": "select"},
                }
            ]
        },
    ):
        with pytest.raises(ValueError):
            prepare(
                pid,
                run["id"],
                envelope,
                Patch.model_validate({**data, **changes}),
            )
    with pytest.raises(ValueError, match="repeats"):
        prepare(
            pid,
            run["id"],
            Envelope(allowed_tools=["spatial_select"]),
            Patch.model_validate(
                {**data, "steps": [{"id": "again", "tool": "spatial_select"}]}
            ),
        )
    add_feature(client, pid, region(30, 30, 40, 40), "Changed project")
    with pytest.raises(ValueError, match="Frozen revision input changed"):
        prepare(pid, run["id"], envelope, Patch.model_validate(data))


def test_revision_recovers_from_real_network_failure_without_rewriting_parent(
    client, monkeypatch
):
    pid = project(client)
    add_feature(
        client, pid, region(10, 10, 20, 20), "Polygon, not a network edge"
    )
    layer = client.get("/projects/" + pid + "/workspace").json()["layers"][0][
        "id"
    ]
    root_run = _revision_root(
        client,
        pid,
        {
            "area": region(),
            "network_layer_id": layer,
            "network_topology_confirmed": True,
        },
        [
            {"id": "area", "tool": "measure"},
            {"id": "network", "tool": "network_topology"},
        ],
    )
    failed = drive(client, pid, root_run["id"])
    assert (
        failed["status"] == "failed"
        and failed["steps"]["area"]["status"] == "completed"
    )
    original = get(client, root(pid) + "/runs/" + root_run["id"] + "/report")

    class Model:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="revision")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            assert (
                data["previous_steps"][1]["failure_class"]
                == "execution_or_input_failure"
            )
            assert "error" not in data["previous_steps"][1]
            return {
                "title": "Inspect vector sources",
                "reason": "Inspect the available vector population instead of claiming network topology.",
                "evidence_steps": ["network", "area"],
                "reuse": ["area"],
                "steps": [
                    {
                        "id": "inspect",
                        "tool": "spatial_select",
                        "depends_on": ["area"],
                    }
                ],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    envelope = {
        "allowed_tools": ["spatial_select"],
        "max_new_jobs": 1,
        "max_model_passes": 0,
    }
    endpoint = root(pid) + "/runs/" + root_run["id"]
    child = post(
        client, endpoint + "/replan", {"envelope": envelope, "execute": True}
    )["run"]
    result = drive(client, pid, child["id"])
    assert result["status"] == "completed"
    assert result["steps"]["inspect"]["metrics"]["matching_features"] == 1
    assert (
        result["steps"]["area"]["job_id"] == failed["steps"]["area"]["job_id"]
    )
    assert (
        get(client, endpoint + "/report")["report_sha256"]
        == original["report_sha256"]
    )
    assert get(client, endpoint)["status"] == "failed"
    assert client.post(endpoint + "/retry", headers=TOKEN).status_code == 422
    from orchestration.queue import list_jobs

    assert len(list_jobs(pid)) == 3


@pytest.mark.parametrize(
    "corruption",
    [
        "condition",
        "source_metrics",
        "limitations",
        "accuracy_validation",
        "artifacts",
    ],
)
def test_revision_rejects_corrupted_conditional_evidence_even_without_reuse(
    client, corruption
):
    from intelligence.research_revision import Envelope, Patch, prepare
    from storage.database import _connect
    from orchestration.queue import list_jobs

    pid = project(client)
    add_feature(client, pid, region(10, 10, 20, 20), "Conditional fixture")
    parent = _revision_root(
        client,
        pid,
        {"area": region()},
        [
            {"id": "area", "tool": "measure"},
            {
                "id": "select",
                "tool": "spatial_select",
                "depends_on": ["area"],
                "when": {
                    "source_step": "area",
                    "metric": "area_m2",
                    "operator": "gt",
                    "threshold": 0.0,
                },
            },
        ],
    )
    finished = drive(client, pid, parent["id"])
    assert finished["status"] == "completed"
    envelope = Envelope(allowed_tools=["topology_qa"], max_new_jobs=1)
    patch = Patch.model_validate(
        {
            "title": "Topology followup",
            "reason": "Inspect selected evidence.",
            "evidence_steps": ["select"],
            "steps": [{"id": "qa", "tool": "topology_qa"}],
        }
    )
    proposal, _ = prepare(pid, parent["id"], envelope, patch)
    assert proposal["context"]["revision_receipt"]["checkpoints"] == {}
    assert len(list_jobs(pid)) == 2
    with _connect() as c:
        state = json.loads(
            c.execute(
                "SELECT state FROM research_runs WHERE id=?", (parent["id"],)
            ).fetchone()["state"]
        )
        if corruption == "condition":
            state["select"]["condition"]["decision"] = False
        elif corruption == "source_metrics":
            state["area"]["metrics"]["area_m2"] *= 2
            state["select"]["condition"]["observed"] *= 2
        elif corruption == "limitations":
            state["select"]["limitations"] = ["invented qualification"]
        elif corruption == "accuracy_validation":
            state["select"]["accuracy_validation"] = "independently certified"
        else:
            state["select"]["artifacts"] = ["invented artifact"]
        c.execute(
            "UPDATE research_runs SET state=? WHERE id=?",
            (json.dumps(state), parent["id"]),
        )
    with pytest.raises(ValueError, match="Checkpoint"):
        prepare(pid, parent["id"], envelope, patch)
    assert len(list_jobs(pid)) == 2


def test_revision_fails_closed_when_approved_parent_evidence_changes(client):
    from intelligence.research_revision import Envelope, Patch, prepare, create
    from storage.database import _connect
    from orchestration.queue import list_jobs

    pid = project(client)
    parent = _revision_root(
        client,
        pid,
        {"area": region()},
        [
            {"id": "area", "tool": "measure"},
            {"id": "select", "tool": "spatial_select", "depends_on": ["area"]},
        ],
    )
    assert drive(client, pid, parent["id"])["status"] == "completed"
    envelope = Envelope(allowed_tools=["topology_qa"], max_new_jobs=1)
    patch = Patch.model_validate(
        {
            "title": "Topology extension",
            "reason": "Inspect measured region.",
            "evidence_steps": ["area"],
            "reuse": ["area"],
            "steps": [
                {"id": "qa", "tool": "topology_qa", "depends_on": ["area"]}
            ],
        }
    )
    proposal, _ = prepare(pid, parent["id"], envelope, patch)
    child = create(
        pid,
        parent["id"],
        envelope,
        patch,
        proposal["plan_sha256"],
        autonomous=False,
    )
    with _connect() as c:
        state = json.loads(
            c.execute(
                "SELECT state FROM research_runs WHERE id=?", (parent["id"],)
            ).fetchone()["state"]
        )
        state["area"]["metrics"]["area_m2"] *= 2
        c.execute(
            "UPDATE research_runs SET state=? WHERE id=?",
            (json.dumps(state), parent["id"]),
        )
    finished = drive(client, pid, child["id"])
    assert finished["status"] == "failed"
    assert finished["steps"]["qa"]["status"] == "failed"
    assert len(list_jobs(pid)) == 2
    assert (
        client.get(
            root(pid) + "/runs/" + child["id"] + "/report", headers=TOKEN
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "repair_schema",
        "repair_scope",
        "persistent_invalid",
        "abstain",
        "repair_abstain",
        "stale_parent",
    ],
)
def test_revision_provider_repair_is_bounded_and_never_executes_invalid_work(
    client, monkeypatch, scenario
):
    from orchestration.queue import list_jobs
    from storage.database import _connect

    pid = project(client)
    parent = _revision_root(
        client,
        pid,
        {"area": region()},
        [
            {"id": "area", "tool": "measure"},
            {"id": "select", "tool": "spatial_select", "depends_on": ["area"]},
        ],
    )
    assert drive(client, pid, parent["id"])["status"] == "completed"
    valid = {
        "title": "Selection summary",
        "reason": "Summarize verified selection.",
        "evidence_steps": ["select"],
        "reuse": ["select"],
        "steps": [
            {
                "id": "stats",
                "tool": "spatial_statistics",
                "depends_on": ["select"],
                "params": {"source_step": "select"},
            }
        ],
    }
    envelope = {
        "allowed_tools": ["spatial_statistics"],
        "max_new_jobs": 1,
        "max_model_passes": 0,
    }
    calls = []

    class Model:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="bounded-revision"
        )

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if len(calls) == 1:
                assert data["effective_new_job_limit"] == 1
                assert data["effective_model_pass_limit"] == 0
                assert data["historical_step_ids"] == ["area", "select"]
                if scenario == "abstain":
                    return {"steps": []}
                if scenario == "stale_parent":
                    with _connect() as c:
                        state = json.loads(
                            c.execute(
                                "SELECT state FROM research_runs WHERE id=?",
                                (parent["id"],),
                            ).fetchone()["state"]
                        )
                        state["area"]["metrics"]["area_m2"] *= 2
                        c.execute(
                            "UPDATE research_runs SET state=? WHERE id=?",
                            (json.dumps(state), parent["id"]),
                        )
                    return valid
                if scenario == "repair_scope":
                    return {
                        **valid,
                        "steps": [{"id": "outside", "tool": "topology_qa"}],
                    }
                return {"unexpected": "private malformed provider content"}
            assert len(calls) == 2
            assert (
                "validation_issues" in data
                and "private malformed provider content" not in prompt
            )
            if scenario == "persistent_invalid":
                return {"still": "invalid"}
            if scenario == "repair_abstain":
                return {"steps": []}
            return valid

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    endpoint = root(pid) + "/runs/" + parent["id"] + "/replan"
    response = client.post(
        endpoint,
        json={
            "envelope": envelope,
            "execute": scenario
            not in ("repair_schema", "repair_scope", "stale_parent"),
        },
        headers=TOKEN,
    )
    if scenario in ("repair_schema", "repair_scope"):
        assert response.status_code == 200, response.text
        assert response.json()["proposal"]["planner"]["schema_repaired"] is True
        assert response.json()["run"] is None
    else:
        assert response.status_code == 422, response.text
    assert len(calls) == (1 if scenario in ("abstain", "stale_parent") else 2)
    assert len(list_jobs(pid)) == 2
    assert len(engine.list_runs(pid)) == 1


def test_live_revision_benchmark_rejects_provider_outages_and_false_abstention():
    from tooling.research_revision_benchmark import score

    case = {"expect_abstention": True}
    assert score(
        case,
        422,
        {"detail": "Research model abstained: no supported revision proposed."},
        {},
    )
    for status, detail in [
        (502, "Research model provider unavailable."),
        (422, "Research revision remains invalid after one repair."),
        (403, "Forbidden"),
        (200, "Research model abstained: no supported revision proposed."),
    ]:
        assert not score(case, status, {"detail": detail}, {})
    assert not score(
        {"expected_tools": ["measure"], "expected_reuse": []},
        200,
        {"run": {"id": "unexpected"}},
        {},
    )


def test_live_revision_benchmark_positive_oracle(client):
    from tooling.research_revision_benchmark import score
    from intelligence.research_revision import Envelope, Patch, prepare
    from copy import deepcopy

    pid = project(client)
    run = _revision_root(
        client,
        pid,
        {"area": region()},
        [
            {"id": "area", "tool": "measure"},
            {"id": "select", "tool": "spatial_select", "depends_on": ["area"]},
        ],
    )
    parent = drive(client, pid, run["id"])
    assert parent["status"] == "completed"
    envelope = Envelope(allowed_tools=["spatial_statistics"], max_new_jobs=1)
    patch = Patch.model_validate(
        {
            "title": "Selection summary",
            "reason": "Summarize the existing selection.",
            "evidence_steps": ["select"],
            "reuse": ["select"],
            "steps": [
                {
                    "id": "stats",
                    "tool": "spatial_statistics",
                    "depends_on": ["select"],
                    "params": {"source_step": "select"},
                }
            ],
        }
    )
    proposal, _ = prepare(pid, run["id"], envelope, patch)
    proposal["planner"] = {"mode": "dynamic_revision"}
    body = {"proposal": proposal, "run": None}
    case = {
        "envelope": envelope.model_dump(mode="json"),
        "expected_tools": ["spatial_statistics"],
        "expected_reuse": ["area", "select"],
        "required_edges": [["spatial_statistics", "select"]],
    }
    assert score(case, 200, body, parent)
    for field, value in (
        ("model_passes", 1),
        ("new_jobs", 2),
        ("parent_run_id", "other"),
    ):
        bad = deepcopy(body)
        bad["proposal"]["context"]["revision_receipt"][field] = value
        assert not score(case, 200, bad, parent)
    bad = deepcopy(body)
    bad["proposal"]["context"]["revision_receipt"]["checkpoints"]["area"][
        "output_sha256"
    ] = ("0" * 64)
    assert not score(case, 200, bad, parent)
    assert not score(
        {**case, "required_edges": [["spatial_statistics", "missing"]]},
        200,
        body,
        parent,
    )


def test_exact_spatial_block_sign_flip_matches_brute_force():
    from itertools import product
    from intelligence.research_spatial_statistics import exact_block_sign_flip

    rng = np.random.default_rng(9201)
    for n in range(1, 11):
        for _ in range(10):
            values = rng.integers(-5, 6, size=n).tolist()
            observed = abs(sum(values))
            oracle = (
                sum(
                    abs(sum(s * v for s, v in zip(signs, values))) >= observed
                    for signs in product((-1, 1), repeat=n)
                )
                / 2**n
            )
            assert exact_block_sign_flip(values) == oracle
    assert exact_block_sign_flip([1] * 8) == 2 / 256
    assert exact_block_sign_flip([500]) == 1.0
    assert exact_block_sign_flip([0] * 500) == 1.0
    assert exact_block_sign_flip([1] * 500) == 2.0**-499
    for bad in ([True], [1.0], [501], [0] * 501):
        with pytest.raises(ValueError):
            exact_block_sign_flip(bad)


def test_spatial_block_inference_does_not_treat_neighbors_as_independent():
    from copy import deepcopy
    from intelligence.research_spatial_statistics import compare, validate_memberships, PROTOCOL, SCALES
    from intelligence.research_statistics import exact_discordance

    def evidence(group_count, matched):
        rows = [
            {
                "reference_sha256": canonical_hash(i),
                "area_m2": 100.0,
                "matched_iou": 0.9 if matched else None,
                "block_ids": {
                    str(s): canonical_hash([s, i % group_count]) for s in SCALES
                },
            }
            for i in range(80)
        ]
        return {
            "observations": rows,
            "spatial_blocks": {
                "protocol": PROTOCOL,
                "scales_m": list(SCALES),
                "membership_sha256": canonical_hash(
                    [[r["reference_sha256"], r["block_ids"]] for r in rows]
                ),
            },
        }

    assert exact_discordance(0, 80) < 1e-20
    assert all(
        r["status"] == "inconclusive"
        for r in compare({"a": evidence(2, False), "b": evidence(2, True)})[
            "comparisons"
        ]
    )
    result = compare({"a": evidence(8, False), "b": evidence(8, True)})
    assert len(result["comparisons"]) == 3
    for row in result["comparisons"]:
        assert row["blocks"] == row["informative_blocks"] == 8
        assert (
            row["p_block_exact"] == 2 / 256 and row["p_block_holm"] == 6 / 256
        )
    changed = deepcopy(evidence(8, True))
    changed["observations"][0]["block_ids"]["250"] = "f" * 64
    with pytest.raises(ValueError, match="checksum"):
        validate_memberships(changed)
    changed["spatial_blocks"]["membership_sha256"] = canonical_hash(
        [
            [r["reference_sha256"], r["block_ids"]]
            for r in changed["observations"]
        ]
    )
    with pytest.raises(ValueError, match="memberships differ"):
        compare({"a": evidence(8, False), "b": changed})


def test_spatial_metric_grid_deterministic_and_multiscale():
    from shapely.geometry import shape
    from intelligence.research_spatial_statistics import memberships, SCALES

    aoi = shape(region(-3000, -3000, 3000, 3000))
    geometries = [
        shape(region(100, 100, 110, 110)),
        shape(region(101, 101, 111, 111)),
        shape(region(1800, 1800, 1810, 1810)),
    ]
    a = memberships(aoi, geometries)
    assert a == memberships(aoi, geometries)
    assert a == list(reversed(memberships(aoi, list(reversed(geometries)))))
    assert a[0] == a[1]
    assert all(a[0][str(scale)] != a[2][str(scale)] for scale in SCALES)


def test_dynamic_revision_executes_real_terrain_spectral_and_vector_variants(
    client, monkeypatch, tmp_path
):
    from orchestration.queue import list_jobs

    pid = project(client)
    add_feature(client, pid, region(10, 10, 20, 20), "Sample parcel")
    yy, xx = np.indices((64, 64))
    dem = (100 + 0.25 * xx + 0.1 * yy).astype(np.float32)[None]
    image = np.full((3, 64, 64), 20, np.uint8)
    image[0, :, :32] = 60
    image[0, :, 32:] = 180
    context = {
        "area": region(),
        "image_id": raster(tmp_path, "revision-ndvi", image),
        "dem_id": raster(tmp_path, "revision-dem", dem),
        "dem_meters_confirmed": True,
        "spectral_bands": {"index": "ndvi", "first_band": 1, "second_band": 2},
        "full_image_spectral_confirmed": True,
    }
    parent = _revision_root(
        client,
        pid,
        context,
        [
            {"id": "slope", "tool": "terrain_summary"},
            {
                "id": "index",
                "tool": "spectral_index",
                "params": {"threshold": 0.2},
            },
            {"id": "select", "tool": "spatial_select"},
        ],
    )
    done = drive(client, pid, parent["id"])
    assert done["status"] == "completed", done["steps"]
    endpoint = root(pid) + "/runs/" + parent["id"]
    original = get(client, endpoint + "/report")
    original_jobs = len(list_jobs(pid))
    patch = {
        "title": "Cross-domain sensitivity extension",
        "reason": "Compare alternative slope method and classification threshold, and summarize existing vector selection.",
        "evidence_steps": ["slope", "index", "select"],
        "reuse": ["select"],
        "steps": [
            {
                "id": "zt",
                "tool": "terrain_summary",
                "params": {"gradient_method": "zevenbergen_thorne"},
            },
            {
                "id": "strict_index",
                "tool": "spectral_index",
                "params": {"threshold": 0.7},
            },
            {
                "id": "stats",
                "tool": "spatial_statistics",
                "depends_on": ["select"],
                "params": {"source_step": "select"},
            },
        ],
    }

    class Model:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="cross-domain"
        )

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            assert (
                data["available"]["dem"]
                and data["available"]["spectral_full_image_confirmed"]
            )
            assert "sensitivity is not accuracy" in system
            assert {s["step"]["id"] for s in data["previous_steps"]} == {
                "slope",
                "index",
                "select",
            }
            assert all("metrics" in s for s in data["previous_steps"])
            return patch

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    child = post(
        client,
        endpoint + "/replan",
        {
            "envelope": {
                "allowed_tools": [
                    "terrain_summary",
                    "spectral_index",
                    "spatial_statistics",
                ],
                "max_new_jobs": 3,
                "max_model_passes": 0,
            },
            "execute": True,
        },
    )["run"]
    revised = drive(client, pid, child["id"])
    assert revised["status"] == "completed", revised["steps"]
    assert (
        revised["steps"]["select"]["job_id"]
        == done["steps"]["select"]["job_id"]
    )
    assert len(list_jobs(pid)) == original_jobs + 3
    assert revised["steps"]["zt"]["metrics"]["mean_slope_deg"] == pytest.approx(
        done["steps"]["slope"]["metrics"]["mean_slope_deg"], abs=0.08
    )
    assert (
        revised["steps"]["strict_index"]["metrics"]["classified_pixels"]
        < done["steps"]["index"]["metrics"]["classified_pixels"]
    )
    assert revised["steps"]["stats"]["metrics"]["matching_features"] == 1
    assert (
        get(client, endpoint + "/report")["report_sha256"]
        == original["report_sha256"]
    )
    report = get(client, root(pid) + "/runs/" + child["id"] + "/report")
    assert (
        report["revision"]["new_jobs"] == 3
        and report["revision"]["model_passes"] == 0
    )
    assert set(report["revision"]["executed_new_steps"]) == {
        "zt",
        "strict_index",
        "stats",
    }


def test_natural_research_real_dem_hydrology_and_geomorphology(
    client, tmp_path
):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = (100.0 - yy).astype(np.float32)[None]
    context = {
        "area": region(),
        "dem_id": raster(tmp_path, "natural-plane", dem),
        "dem_meters_confirmed": True,
    }
    _, run = approve(client, pid, context, "hydrology_research")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    steps = done["steps"]
    morph = steps["morphology"]["metrics"]
    assert morph["mean_slope_deg"] == pytest.approx(45.0)
    assert morph["circular_mean_aspect_deg"] == pytest.approx(180.0)
    assert morph["mean_tri_m"] == pytest.approx(np.sqrt(6.0))
    assert morph["mean_tpi_m"] == pytest.approx(0.0)
    assert morph["mean_laplacian_per_m"] == pytest.approx(0.0)
    for sid in ("d8", "dinf", "mfd"):
        flow = steps[sid]["metrics"]
        assert flow["terminal_contribution_cells"] == pytest.approx(
            flow["valid_pixels"]
        )
        assert flow["conservation_error_cells"] < 1e-6
        assert flow["maximum_contributing_area_m2"] > 0
    report = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    assert report["complete"] and len(report["sections"]) == 6
    from orchestration.queue import get_job

    raw = [
        get_job(pid, steps[s]["job_id"])["result"]
        for s in ("d8", "dinf", "mfd")
    ]
    assert len({d["support_sha256"] for d in raw}) == 1
    assert steps["network"]["metrics"]["dominant_basin_fraction"] > 0
    assert all("flood" in d["warning"] for d in raw)


@pytest.mark.parametrize("routing", ["d8", "dinf", "mfd"])
def test_natural_hydrology_mass_conservation_and_nodata(routing):
    from intelligence.research_nature import _flow

    rng = np.random.default_rng(616)
    for _ in range(10):
        z = rng.normal(size=(9, 11))
        valid = rng.random(z.shape) > 0.18
        z[~valid] = np.nan
        _, acc, terminal, mass = _flow(
            z, valid, 2.0, 3.0, routing, 1.1, lambda: None
        )
        assert np.isnan(acc[~valid]).all()
        assert not terminal[~valid].any()
        assert mass == pytest.approx(int(valid.sum()), abs=1e-7)


def test_natural_hydrology_rejects_invalid_params_missing_dem_and_small_budget(
    client, tmp_path
):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Plan.model_validate(
            {
                "title": "Wrong parameter",
                "steps": [
                    {
                        "id": "flow",
                        "tool": "hydrology_flow",
                        "params": {"routing": "d8", "mfd_exponent": 2.0},
                    }
                ],
            }
        )
    pid = project(client)
    bad = client.post(
        root(pid) + "/plan",
        json={
            "question": "Study hydrology",
            "context": {"area": region()},
            "preset": "hydrology_research",
        },
        headers=TOKEN,
    )
    assert bad.status_code == 422
    yy, xx = np.indices((64, 64))
    context = {
        "area": region(),
        "dem_id": raster(
            tmp_path, "natural-budget", (100.0 - yy).astype(np.float32)[None]
        ),
        "dem_meters_confirmed": True,
        "max_pixels": 100,
    }
    run = _revision_root(
        client, pid, context, [{"id": "flow", "tool": "hydrology_flow"}]
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "failed"
    assert done["steps"]["flow"]["status"] == "failed"


def test_natural_conditioning_physical_quantities_and_source_immutability():
    from intelligence.research_nature import _condition, _conditioning_receipt
    # A flat rim encloses one pit. The only physical fill is the central
    # 8 m depression, not the ULP perturbation used to route flats.
    z = np.full((5, 5), 10.0, dtype=np.float64)
    z[2, 2] = 2.0
    valid = np.ones_like(z, dtype=bool)
    original = z.copy()
    filled, meta = _condition(z, valid, 2.0, 3.0, "fill", lambda: None)
    receipt = _conditioning_receipt("fill", meta, 6.0)
    assert receipt["conditioned_cells"] == 1
    assert receipt["maximum_fill_depth_m"] == 8.0
    assert receipt["fill_volume_m3"] == 48.0
    assert receipt["flat_routing_cells"] > 0
    assert filled[2, 2] >= 10.0
    assert np.array_equal(z, original)
    # A lower external boundary permits a genuine cut rather than filling.
    z = np.full((5, 5), 10.0, dtype=np.float64)
    z[2, 2] = 2.0
    z[0, 2] = 0.0
    original = z.copy()
    breached, meta = _condition(z, valid, 2.0, 3.0, "breach", lambda: None)
    receipt = _conditioning_receipt("breach", meta, 6.0)
    assert receipt["breached_pits"] >= 1
    assert receipt["excavation_volume_m3"] > 0
    assert np.all(breached[valid] <= z[valid])
    assert np.array_equal(z, original)


def test_natural_dynamic_revision_preserves_grid_identity_and_parent(
    client, tmp_path, monkeypatch
):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    context = {
        "area": region(),
        "dem_id": raster(
            tmp_path,
            "native-revision",
            (200.0 - yy + 0.2 * xx).astype(np.float32)[None],
        ),
        "dem_meters_confirmed": True,
    }
    parent = _revision_root(
        client, pid, context, [{"id": "baseline", "tool": "hydrology_flow"}]
    )
    done = drive(client, pid, parent["id"])
    assert done["status"] == "completed"
    endpoint = root(pid) + "/runs/" + parent["id"]
    original = get(client, endpoint + "/report")

    class Model:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="hydrology-revision"
        )

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            assert data["available"]["dem"]
            assert (
                data["previous_steps"][0]["metrics"]["conservation_error_cells"]
                == 0
            )
            return {
                "title": "Compare fractional routing",
                "reason": "Use the same native support for MFD sensitivity.",
                "evidence_steps": ["baseline"],
                "reuse": ["baseline"],
                "steps": [
                    {
                        "id": "fractional",
                        "tool": "hydrology_flow",
                        "params": {"routing": "mfd", "mfd_exponent": 2.0},
                    }
                ],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Model()
    )
    child = post(
        client,
        endpoint + "/replan",
        {
            "envelope": {
                "allowed_tools": ["hydrology_flow"],
                "max_new_jobs": 1,
            },
            "execute": True,
        },
    )["run"]
    result = drive(client, pid, child["id"])
    assert result["status"] == "completed", result["steps"]
    assert (
        result["steps"]["baseline"]["job_id"]
        == done["steps"]["baseline"]["job_id"]
    )
    from orchestration.queue import get_job, list_jobs

    first, second = [
        get_job(pid, result["steps"][sid]["job_id"])["result"]
        for sid in ("baseline", "fractional")
    ]
    assert first["support_sha256"] == second["support_sha256"]
    assert first["routing"] == "d8" and second["routing"] == "mfd"
    assert len(list_jobs(pid)) == 2
    assert (
        get(client, endpoint + "/report")["report_sha256"]
        == original["report_sha256"]
    )


@pytest.mark.parametrize("operation", ["d8", "dinf", "mfd", "fill", "breach"])
def test_nature_cancellation_propagates_through_production_kernels(operation):
    from intelligence.research_nature import _condition, _flow

    z = np.arange(81, dtype=float).reshape(9, 9)
    valid = np.ones(z.shape, bool)

    def check():
        raise RuntimeError("scientific lease lost")

    with pytest.raises(RuntimeError, match="scientific lease lost"):
        if operation in ("fill", "breach"):
            # Tiny grids may finish before internal periodic checkpoints.
            # Force a pit for breach and a sufficiently large flood grid.
            z = np.arange(10000, dtype=float).reshape(100, 100)
            valid = np.ones(z.shape, bool)
            if operation == "breach":
                z[50, 50] = -1.0
            _condition(z, valid, 1.0, 1.0, operation, check)
        else:
            _flow(z, valid, 1.0, 1.0, operation, 1.1, check)


def test_natural_uncertainty_and_multiscale_real_workflow(client, tmp_path):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = (100.0 - yy + 0.25 * xx).astype(np.float32)[None]
    context = {
        "area": region(),
        "dem_id": raster(tmp_path, "natural-uncertainty", dem),
        "dem_meters_confirmed": True,
    }
    _, run = approve(client, pid, context, "natural_uncertainty")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    steps = done["steps"]
    assert steps["scales"]["metrics"]["tri_scale_difference_m"] > 0
    assert steps["offset"]["metrics"]["slope_sd_deg"] < 1e-10
    assert steps["independent"]["metrics"]["slope_sd_deg"] > 0
    assert steps["correlated"]["metrics"]["slope_sd_deg"] > 0
    assert steps["routing"]["metrics"]["maximum_log1p_difference"] >= 0


def test_nature_multiscale_matches_exact_plane_and_common_support():
    from intelligence.research_nature_experiments import multiscale
    from threading import Event

    yy, xx = np.indices((15, 17))
    z = 2.0 * xx + 3.0 * yy
    valid = np.ones(z.shape, bool)
    valid[7, 8] = False
    with pytest.raises(ValueError, match="No (common|complete) "):
        multiscale(z, valid, 2.0, 3.0, {"radii": [1, 2, 4]}, Event())
    # Place the hole on the edge so a nonempty common support remains.
    valid[:] = True
    valid[0, 0] = False
    result = multiscale(z, valid, 2.0, 3.0, {"radii": [1, 2, 4]}, Event())
    assert result["common_pixels"] == 7 * 9 - 1
    for row in result["scales"]:
        r = row["radius"]
        oracle = np.sqrt(
            sum(
                (2 * dx + 3 * dy) ** 2
                for dx in range(-r, r + 1)
                for dy in range(-r, r + 1)
            )
        )
        assert row["tri_mean_m"] == pytest.approx(oracle)
        assert row["tpi_mean_m"] == pytest.approx(0.0)


def test_nature_uncertainty_repeatability_and_budget():
    from intelligence.research_nature_experiments import uncertainty

    yy, xx = np.indices((13, 15))
    z = 100.0 - yy + 0.25 * xx
    valid = np.ones(z.shape, bool)
    options = {
        "samples": 20,
        "sigma_m": 0.5,
        "seed": 42,
        "error_model": "gaussian_spatial",
        "correlation_length_m": 2.0,
    }
    first = uncertainty(z, valid, 1.0, 1.0, options, lambda: None)
    assert first == uncertainty(z, valid, 1.0, 1.0, options, lambda: None)
    assert (
        first["realizations"]
        != uncertainty(
            z, valid, 1.0, 1.0, {**options, "seed": 43}, lambda: None
        )["realizations"]
    )
    assert first["slope_sd_deg"] > 0
    with pytest.raises(ValueError, match="FFT work budget"):
        uncertainty(
            z,
            valid,
            1.0,
            1.0,
            {**options, "correlation_length_m": 170.0},
            lambda: None,
        )


def test_optical_ecology_real_calibrated_native_grid_and_common_change(
    client, tmp_path
):
    pid = project(client)
    image = np.zeros((7, 64, 64), dtype=np.float32)
    for j, value in enumerate((0.1, 0.2, 0.2, 0.6, 0.3, 0.15, 1.0)):
        image[j] = value
    image[6, 12:20, 12:20] = 0
    before = raster(tmp_path, "ecology-before", image)
    later = image.copy()
    later[3] = 0.3
    later[6, 22:30, 22:30] = 0
    after = raster(tmp_path, "ecology-after", later)
    config = {
        "bands": {
            "blue": 1,
            "green": 2,
            "red": 3,
            "nir": 4,
            "swir1": 5,
            "swir2": 6,
        },
        "reflectance_confirmed": True,
        "qa_band": 7,
        "qa_scheme": "binary",
    }
    context = {
        "area": region(),
        "image_id": before,
        "after_image_id": after,
        "optical_config": config,
    }
    _, run = approve(client, pid, context, "optical_ecology")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    steps = done["steps"]
    assert steps["vegetation"]["metrics"]["index_mean"] == pytest.approx(0.5)
    assert steps["moisture"]["metrics"]["index_mean"] == pytest.approx(1 / 3)
    assert steps["water"]["metrics"]["index_mean"] == pytest.approx(-0.2)
    assert steps["burn"]["metrics"]["index_mean"] == pytest.approx(0.6)
    assert steps["vegetation"]["metrics"]["valid_pixels"] == 3136 - 64
    assert steps["vegetation"]["metrics"]["selected_area_m2"] == 3136 - 64
    paired = _revision_root(
        client,
        pid,
        context,
        [
            {
                "id": "change",
                "tool": "optical_change",
                "params": {"index": "ndvi", "change_threshold": 0.1},
            }
        ],
    )
    final = drive(client, pid, paired["id"])
    assert final["status"] == "completed", json.dumps(final["steps"], indent=2)
    m = final["steps"]["change"]["metrics"]
    assert m["valid_pixels"] == 3136 - 128
    assert m["mean_change"] == pytest.approx(-0.3)
    assert m["loss_pixels"] == m["valid_pixels"] and m["gain_pixels"] == 0
    assert m["stable_pixels"] == 0


def test_optical_rejects_unapproved_roles_and_quality_policy(client, tmp_path):
    pid = project(client)
    image = raster(
        tmp_path, "optical-input", np.full((4, 64, 64), 0.3, np.float32)
    )
    context = {
        "area": region(),
        "image_id": image,
        "optical_config": {
            "bands": {"nir": 1, "red": 2},
            "reflectance_confirmed": True,
            "clear_attested": True,
        },
    }
    for config in (
        {**context["optical_config"], "clear_attested": False},
        {**context["optical_config"], "bands": {"nir": 1, "red": 1}},
        {**context["optical_config"], "reflectance_confirmed": False},
        context["optical_config"],
    ):
        response = client.post(
            root(pid) + "/plan",
            json={
                "question": "Calibrated ecological assessment",
                "context": {**context, "optical_config": config},
                "preset": "optical_ecology",
            },
            headers=TOKEN,
        )
        assert response.status_code == 422, response.text


def test_optical_physical_metadata_qa_and_misaligned_grid(tmp_path):
    from intelligence.research_optical import execute

    def write(name, offset):
        path = tmp_path / name
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=64,
            height=64,
            count=3,
            dtype="uint16",
            crs="EPSG:32617",
            transform=from_origin(500000 + offset, 4500000, 1, 1),
        ) as src:
            values = np.full((3, 64, 64), 1, np.uint16)
            values[0] = 6000
            values[1] = 2000
            values[2, 12:20, 12:20] = 0
            values[0, 22:30, 22:30] = 20000
            src.write(values)
            src.scales = (0.0001, 0.0001, 1.0)
        return path

    before = write("calibrated.tif", 0)
    after = write("offset.tif", 0.5)
    payload = {
        "geometry": region(),
        "options": {
            "index": "ndvi",
            "threshold": 0.3,
            "soil_l": 0.5,
            "change_threshold": 0.1,
        },
        "optical_config": {
            "bands": {"nir": 1, "red": 2},
            "qa_band": 3,
            "qa_scheme": "binary",
        },
        "max_pixels": 10000,
        "memory_mb": 64,
    }
    result = execute(before, None, payload, lambda: None)
    assert result["index_mean"] == pytest.approx(0.5)
    assert result["qa_valid_pixels"] == 3136 - 64
    assert result["valid_pixels"] == 3136 - 128
    with pytest.raises(ValueError, match="exactly aligned"):
        execute(before, after, payload, lambda: None)


def test_native_landscape_and_transition_actual_geotiffs(client, tmp_path):
    pid = project(client)
    before = np.ones((1, 64, 64), np.uint16)
    before[:, :, 32:] = 2
    after = before.copy()
    after[:, 4:60, 4:18] = 2
    cfg = {
        "mode": "categorical",
        "bands": [1],
        "unit": "class codes",
        "semantics_confirmed": True,
    }
    context = {
        "area": region(),
        "image_id": raster(tmp_path, "landcover-before", before),
        "after_image_id": raster(tmp_path, "landcover-after", after),
        "raster_config": cfg,
    }
    _, run = approve(client, pid, context, "landscape_research")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["patches4"]["metrics"]
    assert m["class_count"] == 2 and m["patch_count"] == 2
    assert m["shannon_diversity"] == pytest.approx(np.log(2))
    assert (
        m["largest_patch_fraction"] == 0.5 and m["internal_edge_length_m"] == 56
    )
    assert done["steps"]["transition"]["metrics"][
        "changed_fraction"
    ] == pytest.approx(0.25)
    assert done["steps"]["transition"]["metrics"]["changed_pixels"] == 784
    held = _revision_root(
        client,
        pid,
        context,
        [{"id": "agreement", "tool": "landcover_agreement"}],
    )
    final = drive(client, pid, held["id"])
    assert final["status"] == "completed", json.dumps(final["steps"], indent=2)
    assert final["steps"]["agreement"]["metrics"]["overall_accuracy"] == 0.75


def test_native_spatial_and_temporal_actual_geotiffs(client, tmp_path):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    raster_id = raster(tmp_path, "spatial", (xx + yy).astype(np.float32)[None])
    context = {
        "area": region(),
        "image_id": raster_id,
        "raster_config": {
            "mode": "continuous",
            "bands": [1],
            "unit": "m",
            "semantics_confirmed": True,
        },
    }
    _, run = approve(client, pid, context, "raster_spatial")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    assert done["steps"]["moran"]["metrics"]["observed"] > 0.9
    assert done["steps"]["geary"]["metrics"]["observed"] < 0.1
    days = [0.0, 10.0, 30.0, 60.0]
    stack = np.stack([xx + yy + 0.5 * d for d in days]).astype(np.float32)
    context = {
        **context,
        "image_id": raster(tmp_path, "temporal", stack),
        "raster_config": {
            "mode": "timeseries",
            "bands": [1, 2, 3, 4],
            "unit": "m",
            "semantics_confirmed": True,
            "times_days": days,
        },
    }
    _, run = approve(client, pid, context, "raster_temporal")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["trend"]["metrics"]
    assert m["ols_mean_per_day"] == pytest.approx(0.5)
    assert m["sen_mean_per_day"] == pytest.approx(0.5)
    assert m["increasing_pixels"] == m["valid_pixels"]


def test_landscape_connectivity_nodata_and_trend_exact_oracles():
    from intelligence.research_raster import landscape, trend

    z = np.array([[1.0, 2.0, np.nan], [2.0, 1.0, 2.0], [np.nan, 2.0, 1.0]])
    valid = np.isfinite(z)
    a = landscape(z, valid, 2.0, 3.0, 4, lambda: None)
    b = landscape(z, valid, 2.0, 3.0, 8, lambda: None)
    assert a["patch_count"] == 7 and b["patch_count"] == 2
    assert (
        a["internal_edge_length_m"] == 20
        and a["internal_edge_length_m"] == b["internal_edge_length_m"]
    )
    t = np.array([0.0, 3.0, 8.0, 19.0])
    stack = np.stack([z + 2 * d for d in t])
    result = trend(stack, valid, t, 0.0, lambda: None)
    assert result["ols_mean_per_day"] == pytest.approx(2.0)
    assert result["sen_mean_per_day"] == pytest.approx(2.0)
    assert result["increasing_pixels"] == 7


@pytest.mark.parametrize(
    "rain,cn,depth",
    [
        (0.0, 100.0, 0.0),
        (20.0, 50.0, 0.0),
        (100.0, 100.0, 100.0),
        (100.0, 80.0, (100 - 12.7) ** 2 / (100 - 12.7 + 63.5)),
    ],
)
def test_hydrology_runoff_scenario_exact_depth(rain, cn, depth):
    from intelligence.research_hazards import curve_number_depth

    assert curve_number_depth(rain, cn) == pytest.approx(depth)


def test_drainage_height_and_runoff_real_research(client, tmp_path):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = (100.0 - yy).astype(np.float32)[None]
    context = {
        "area": region(),
        "dem_id": raster(tmp_path, "hydro-scenario", dem),
        "dem_meters_confirmed": True,
    }
    run = _revision_root(
        client,
        pid,
        context,
        [
            {
                "id": "runoff",
                "tool": "hydrology_runoff_scenario",
                "params": {
                    "rainfall_mm": 100.0,
                    "curve_number": 100.0,
                    "conditioning": "none",
                },
            },
            {
                "id": "hand",
                "tool": "hydrology_hand",
                "params": {
                    "stream_cells": 56,
                    "height_threshold_m": 2.0,
                    "conditioning": "none",
                },
            },
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    runoff = done["steps"]["runoff"]["metrics"]
    hand = done["steps"]["hand"]["metrics"]
    assert runoff["generated_runoff_volume_m3"] == pytest.approx(313.6)
    assert runoff["runoff_volume_residual_m3"] == 0.0
    assert hand["supported_pixels"] == 3136
    assert hand["low_relative_height_pixels"] == 56 * 3
    assert hand["channel_cells"] == 56


def test_lidar_research_project_clouds_and_surface_change(client, tmp_path):
    pid = project(client)
    other = project(client)

    def upload(project_id, height):
        raw = "x,y,z\n" + "".join(
            f"{500000+x},{4500000-y},{height}\n"
            for y in range(8, 16)
            for x in range(8, 16)
        )
        response = client.post(
            root(project_id) + "/clouds?epsg=32617&vertical_datum=NAVD88",
            files={"cloud": ("fixture.csv", raw.encode(), "text/csv")},
            headers=TOKEN,
        )
        assert response.status_code == 201, response.text
        return response.json()

    first = upload(pid, 12.0)
    reference = upload(pid, 10.0)
    assert first["points"] == 64
    assert get(client, root(other) + "/clouds")["clouds"] == []
    context = {
        "area": region(),
        "cloud_id": first["id"],
        "reference_cloud_id": reference["id"],
    }
    _, run = approve(client, pid, context, "lidar_research")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    assert done["steps"]["quality"]["metrics"]["unique_points"] == 64
    assert done["steps"]["geometry"]["metrics"][
        "mean_roughness_m"
    ] == pytest.approx(0.0)
    bad = client.post(
        root(other) + "/plan",
        json={
            "question": "Cloud analysis",
            "context": context,
            "preset": "lidar_research",
        },
        headers=TOKEN,
    )
    assert bad.status_code in (404, 422)
    run = _revision_root(
        client,
        pid,
        context,
        [
            {
                "id": "surface",
                "tool": "lidar_surface_change",
                "params": {"cell_size_m": 1.0},
            },
            {
                "id": "canopy",
                "tool": "lidar_canopy",
                "params": {"height_threshold_m": 1.0},
            },
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["surface"]["metrics"]
    assert m["shared_cells"] == 64 and m["net_volume_m3"] == 128.0
    assert (
        done["steps"]["canopy"]["metrics"]["return_fraction_above_threshold"]
        == 1.0
    )
    from storage.database import _connect

    with _connect() as conn:
        conn.execute(
            "UPDATE research_clouds SET data=? WHERE id=?",
            (b"altered", first["id"]),
        )
    bad = client.post(
        root(pid) + "/plan",
        json={
            "question": "Cloud analysis",
            "context": context,
            "preset": "lidar_research",
        },
        headers=TOKEN,
    )
    assert bad.status_code == 422


def test_cross_domain_optical_terrain_and_spatial_classification(
    client, tmp_path
):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    red = np.full(xx.shape, 0.2)
    nir = 0.2 + 0.008 * xx
    image = raster(
        tmp_path, "cross-optical", np.stack([red, nir]).astype(np.float32)
    )
    dem = raster(tmp_path, "cross-dem", (100.0 + xx).astype(np.float32)[None])
    context = {
        "area": region(),
        "image_id": image,
        "dem_id": dem,
        "dem_meters_confirmed": True,
        "optical_config": {
            "bands": {"red": 1, "nir": 2},
            "reflectance_confirmed": True,
            "clear_attested": True,
        },
    }
    run = _revision_root(
        client,
        pid,
        context,
        [{"id": "joint", "tool": "terrain_optical_association"}],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["joint"]["metrics"]
    assert m["pearson_r"] > 0.95 and m["cv_rmse"] < m["baseline_rmse"]
    labels = np.where(xx < 32, 1, 2).astype(np.uint16)
    bands = np.stack(
        [np.where(labels == 1, 0.1, 0.7), np.where(labels == 1, 0.7, 0.1)]
    ).astype(np.float32)
    context = {
        "area": region(),
        "image_id": raster(tmp_path, "class-reflectance", bands),
        "after_image_id": raster(tmp_path, "class-labels", labels[None]),
        "optical_config": context["optical_config"],
        "raster_config": {
            "mode": "categorical",
            "bands": [1],
            "unit": "positive labels",
            "semantics_confirmed": True,
        },
    }
    _, run = approve(client, pid, context, "landcover_model")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["classifier"]["metrics"]
    assert m["overall_accuracy"] == 1.0 and m["macro_recall"] == 1.0
    assert m["majority_baseline_accuracy"] < 1.0


def test_cross_domain_spatial_folds_exclude_all_buffer_neighbors():
    from intelligence.research_fusion import splits
    from scipy.ndimage import binary_dilation

    valid = np.ones((32, 32), bool)
    valid[3:5, 3:5] = False
    hits = np.zeros(valid.shape, int)
    for _, train, test in splits(valid, 8, 3, 2):
        assert not np.any(train & binary_dilation(test, iterations=2))
        hits += test
    assert np.array_equal(hits, valid.astype(int))


def test_seasonal_break_on_native_dated_raster(client, tmp_path):
    pid = project(client)
    days = [30.0 * j for j in range(16)]
    yy, xx = np.indices((64, 64))
    stack = np.stack(
        [
            0.01 * d
            + np.sin(2 * np.pi * d / 120.0)
            + (8.0 if j >= 8 else 0.0)
            + 0.001 * xx
            for j, d in enumerate(days)
        ]
    ).astype(np.float32)
    context = {
        "area": region(4, 4, 12, 12),
        "image_id": raster(tmp_path, "seasonal-break", stack),
        "raster_config": {
            "mode": "timeseries",
            "bands": list(range(1, 17)),
            "unit": "index",
            "semantics_confirmed": True,
            "times_days": days,
        },
    }
    run = _revision_root(
        client,
        pid,
        context,
        [
            {
                "id": "breaks",
                "tool": "raster_seasonal_break",
                "params": {
                    "period": 120.0,
                    "min_segment": 6,
                    "bic_threshold": 6.0,
                },
            }
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["breaks"]["metrics"]
    assert (
        m["eligible_pixels"] == 64
        and m["break_pixels"] == 64
        and m["break_fraction"] == 1.0
    )


def test_advanced_raster_sar_fusion_and_forecast(client, tmp_path):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    stack = np.stack(
        [
            np.ones_like(xx),
            np.zeros_like(xx),
            np.zeros_like(xx),
            np.ones_like(xx),
        ]
    ).astype(np.float32)
    context = {
        "area": region(),
        "image_id": raster(tmp_path, "sar-complex", stack),
        "raster_config": {
            "mode": "multiband",
            "bands": [1, 2, 3, 4],
            "unit": "complex amplitude",
            "semantics_confirmed": True,
        },
    }
    run = _revision_root(
        client, pid, context, [{"id": "coherence", "tool": "sar_coherence"}]
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    assert done["steps"]["coherence"]["metrics"][
        "coherence_mean"
    ] == pytest.approx(1.0)
    stack = np.stack(
        [
            np.full(xx.shape, 10.0),
            np.full(xx.shape, 14.0),
            np.full(xx.shape, 2.0),
            np.full(xx.shape, 2.0),
        ]
    ).astype(np.float32)
    context["image_id"] = raster(tmp_path, "fusion", stack)
    context["raster_config"]["unit"] = "metres"
    run = _revision_root(
        client, pid, context, [{"id": "fusion", "tool": "sensor_fusion"}]
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    assert done["steps"]["fusion"]["metrics"]["fused_mean"] == pytest.approx(
        12.0
    )
    assert done["steps"]["fusion"]["metrics"][
        "uncertainty_mean"
    ] == pytest.approx(np.sqrt(2))
    days = [0.0, 3.0, 7.0, 11.0, 17.0, 20.0]
    stack = np.stack([xx + 2 * d for d in days]).astype(np.float32)
    context = {
        "area": region(4, 4, 12, 12),
        "image_id": raster(tmp_path, "forecast", stack),
        "raster_config": {
            "mode": "timeseries",
            "bands": list(range(1, 7)),
            "times_days": days,
            "unit": "m",
            "semantics_confirmed": True,
        },
    }
    run = _revision_root(
        client,
        pid,
        context,
        [
            {
                "id": "forecast",
                "tool": "raster_forecast",
                "params": {"horizon": 5.0},
            }
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["forecast"]["metrics"]
    assert m["hindcast_rmse"] == pytest.approx(0.0, abs=1e-10)
    assert m["hindcast_skill"] == pytest.approx(1.0)
    assert m["forecast_day"] == 25.0


def test_advanced_hyperspectral_and_kriging_exact_oracles():
    from intelligence.research_raster_advanced import execute

    grid = {
        "affine": [1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32617",
        "shape": [5, 5],
    }
    stack = np.stack(
        [np.full((5, 5), x) for x in (0.8, 0.8, 0.4, 0.8, 0.8, 0.8)]
    )
    result = execute(
        "hyperspectral_absorption",
        stack,
        np.ones((5, 5), bool),
        grid,
        {"wavelengths_nm": [400.0, 450.0, 500.0, 550.0, 600.0, 650.0]},
        {},
        lambda: None,
    )
    assert result["absorption_mean"] == pytest.approx(0.5)
    obs = np.full((5, 5), np.nan)
    obs[0, 0] = obs[0, 4] = obs[4, 0] = obs[4, 4] = 7.0
    stack = np.stack([np.ones((5, 5)), obs])
    result = execute(
        "raster_kriging",
        stack,
        np.ones((5, 5), bool),
        grid,
        {"unit": "m"},
        {"range_m": 3.0, "sill": 1.0, "nugget_ratio": 0.05},
        lambda: None,
    )
    assert result["prediction_mean"] == pytest.approx(7.0)
    assert (
        result["prediction_output_pixels"] == 25 and result["observations"] == 4
    )
    assert result["loo_rmse"] == pytest.approx(0.0)


def test_diffusive_wave_closed_domain_mass_and_flat_oracle(client, tmp_path):
    pid = project(client)
    dem = np.full((1, 64, 64), 100.0, np.float32)
    context = {
        "area": region(4, 4, 12, 12),
        "dem_id": raster(tmp_path, "flat-water", dem),
        "dem_meters_confirmed": True,
    }
    run = _revision_root(
        client,
        pid,
        context,
        [
            {
                "id": "wave",
                "tool": "hydrology_diffusive_wave",
                "params": {
                    "rainfall_mm": 100.0,
                    "curve_number": 100.0,
                    "duration_s": 60.0,
                    "steps": 20,
                },
            }
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["wave"]["metrics"]
    assert m["stored_volume_m3"] == pytest.approx(6.4)
    assert m["mean_final_depth_m"] == pytest.approx(0.1)
    assert m["maximum_final_depth_m"] == pytest.approx(0.1)
    assert m["refinement_target_met"] == 1 and m["wet_pixels"] == 64
    from intelligence.research_hydrodynamics import simulate, distributed_depth

    z = np.array([[1.0, 0.0], [1.0, 0.0]])
    opts = {
        "rainfall_mm": 100.0,
        "curve_number": 100.0,
        "duration_s": 10.0,
        "steps": 50,
        "manning_n": 0.04,
        "wet_threshold_m": 0.05,
        "refinement_tolerance_m": 0.1,
    }
    result = simulate(z, np.ones(z.shape, bool), 1.0, 1.0, opts, lambda: None)
    assert result["stored_volume_m3"] == pytest.approx(0.4)
    assert result["maximum_final_depth_m"] > 0.1
    assert result["mass_residual_m3"] < 1e-8
    assert distributed_depth(
        np.array([0.0, 100.0, 100.0]), np.array([100.0, 100.0, 50.0])
    ).tolist()[:2] == [0.0, 100.0]


def test_research_lidar_streaming_las_uses_native_aoi_and_exact_pairs(
    client, tmp_path
):
    import laspy, io
    from pyproj import CRS

    pid = project(client)
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.01, 0.01, 0.01]
    header.offsets = [500000.0, 4500000.0, 0.0]
    header.add_crs(CRS.from_epsg(32617))
    las = laspy.LasData(header)
    las.x = np.array([500010.0, 500011.0, 500012.0, 500040.0, 500080.0])
    las.y = np.full(5, 4499990.0)
    las.z = np.zeros(5)
    raw = io.BytesIO()
    las.write(raw)
    raw.seek(0)
    response = client.post(
        root(pid) + "/clouds?epsg=32617&vertical_datum=NAVD88",
        files={"cloud": ("points.las", raw.read(), "application/octet-stream")},
        headers=TOKEN,
    )
    assert response.status_code == 201, response.text
    ctx = {"area": region(), "cloud_id": response.json()["id"]}
    run = _revision_root(
        client,
        pid,
        ctx,
        [
            {
                "id": "stream",
                "tool": "lidar_stream_radius",
                "params": {"tile_width_m": 2.0, "radius_m": 1.1},
            }
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["stream"]["metrics"]
    assert m["source_points"] == 5 and m["input_points"] == 4
    assert m["directed_neighbor_pairs"] == 4 and m["mean_neighbors"] == 1.0


def test_research_lidar_registration_exact_translation(client, tmp_path):
    pid = project(client)
    rng = np.random.default_rng(117)
    points = rng.uniform(8, 20, (48, 3))
    points[:, 0] += 500000.0
    points[:, 1] = 4500000.0 - points[:, 1]

    def put(pts):
        raw = "x,y,z\n" + "".join(
            ",".join(str(v) for v in row) + "\n" for row in pts
        )
        response = client.post(
            root(pid) + "/clouds?epsg=32617&vertical_datum=NAVD88",
            files={"cloud": ("cloud.csv", raw.encode(), "text/csv")},
            headers=TOKEN,
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    context = {
        "area": region(),
        "cloud_id": put(points + np.array([0.01, -0.02, 0.03])),
        "reference_cloud_id": put(points),
    }
    run = _revision_root(
        client, pid, context, [{"id": "register", "tool": "lidar_registration"}]
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    m = done["steps"]["register"]["metrics"]
    assert m["after_rmse_m"] < 1e-6 and m["inlier_fraction"] == 1.0


def test_native_preview_support_and_verified_evidence_endpoint(
    client, tmp_path
):
    from intelligence.research_preview import make_preview, validate_preview

    z = np.arange(37 * 43, dtype=float).reshape(37, 43)
    z[5:9, 4:7] = np.nan
    grid = {
        "shape": [37, 43],
        "affine": [1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32617",
    }
    p = make_preview(z, grid, "Depth", "m")
    validate_preview(p, int(np.isfinite(z).sum()))
    assert sum(p["counts"]) == np.isfinite(z).sum()
    assert np.average(
        [v for v in p["means"] if v is not None],
        weights=[n for n in p["counts"] if n],
    ) == pytest.approx(np.nanmean(z))
    bad = {**p, "counts": [p["counts"][0] + 1, *p["counts"][1:]]}
    with pytest.raises(ValueError):
        validate_preview(bad, int(np.isfinite(z).sum()))
    pid = project(client)
    image = raster(
        tmp_path,
        "preview-optical",
        np.stack([np.full((64, 64), 0.2), np.full((64, 64), 0.6)]).astype(
            np.float32
        ),
    )
    ctx = {
        "area": region(),
        "image_id": image,
        "optical_config": {
            "bands": {"red": 1, "nir": 2},
            "reflectance_confirmed": True,
            "clear_attested": True,
        },
    }
    run = _revision_root(
        client, pid, ctx, [{"id": "index", "tool": "optical_profile"}]
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    endpoint = root(pid) + "/runs/" + run["id"] + "/evidence/index"
    value = get(client, endpoint)
    assert value["output_sha256"] == done["steps"]["index"]["output_sha256"]
    assert value["result"]["preview"]["valid_pixels"] == 3136
    assert value["result"]["preview"]["minimum"] == pytest.approx(0.5)
    map_endpoint = root(pid) + "/runs/" + run["id"] + "/map/index"
    layer = get(client, map_endpoint)
    assert layer["output_sha256"] == value["output_sha256"]
    assert (
        sum(
            f["properties"]["native_count"]
            for f in layer["features"]["features"]
        )
        == 3136
    )
    assert client.get(map_endpoint).status_code == 403

    assert client.get(endpoint).status_code == 403
    from storage.database import _connect

    with _connect() as conn:
        changed = conn.execute(
            "UPDATE gis_job_results SET content=? WHERE job_id=?",
            (json.dumps({"preview": p}), done["steps"]["index"]["job_id"]),
        )
        assert changed.rowcount == 1
    assert client.get(endpoint, headers=TOKEN).status_code == 422
    assert client.get(map_endpoint, headers=TOKEN).status_code == 422


def test_live_acceptance_rejects_shared_source_between_independent_cohorts():
    from tooling.research_live_acceptance import validate_manifest

    base = {
        "name": "first",
        "project_id": str(uuid4()),
        "question": "Measure calibrated natural imagery",
        "context": {"area": region(), "image_id": str(uuid4())},
        "cohort": "A",
        "reference_source": "external reference protocol",
        "source_sha256": {"image": "a" * 64},
        "expected_steps": [
            {
                "tool": "optical_profile",
                "params": {},
                "metrics": {"index_mean": [0.4, 0.6]},
            }
        ],
    }
    validate_manifest([base])
    with pytest.raises(ValueError, match="share source bytes"):
        validate_manifest([base, {**base, "name": "second", "cohort": "B"}])
    with pytest.raises(ValueError, match="metric interval"):
        validate_manifest(
            [
                {
                    **base,
                    "expected_steps": [
                        {
                            "tool": "optical_profile",
                            "params": {},
                            "metrics": {"index_mean": [0.6, 0.4]},
                        }
                    ],
                }
            ]
        )


def test_integrated_natural_diagnosis_with_preregistered_predictive_decisions(
    client, tmp_path
):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = raster(
        tmp_path,
        "diagnostic-dem",
        (100.0 + xx + 2 * yy).astype(np.float32)[None],
    )
    signal = (xx + 2 * yy) / 300.0
    optical = raster(
        tmp_path,
        "diagnostic-optical",
        np.stack([np.full(xx.shape, 0.2), 0.2 + signal]).astype(np.float32),
    )
    ctx = {
        "area": region(),
        "dem_id": dem,
        "image_id": optical,
        "dem_meters_confirmed": True,
        "optical_config": {
            "bands": {"red": 1, "nir": 2},
            "reflectance_confirmed": True,
            "clear_attested": True,
        },
    }
    _, run = approve(
        client,
        pid,
        ctx,
        "natural_site_diagnosis",
        question="Assess terrain, drainage and their predictive association with vegetation.",
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    report = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    assert report["complete"] and len(report["sections"]) == 8
    hypotheses = {h["id"]: h for h in report["decisions"]["hypotheses"]}
    assert hypotheses["elevation_predictive_skill"]["status"] == "satisfied"
    assert (
        hypotheses["elevation_predictive_skill"]["criteria"][0]["observed"] > 0
    )
    assert hypotheses["drainage_predictive_skill"]["status"] in (
        "satisfied",
        "not_satisfied",
    )
    assert all(h["criteria"][0]["output_sha256"] for h in hypotheses.values())


def test_guided_copilot_missing_inputs_and_real_execution(
    client, tmp_path, monkeypatch
):
    pid = project(client)
    calls = []

    class Provider:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="guided-fixture"
        )

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            if data.get("task") == "extract_scientific_requirements":
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {"tool": "terrain_summary", "quote": "terrain"},
                            {"tool": "hydrology_flow", "quote": "drainage"},
                        ]
                    },
                }
            calls.append(data)
            assert "available" not in data and "context" not in data
            assert "question" in data and len(data["tasks"]) == 16
            return {"status": "recommended", "task": "hydrology_research"}

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    endpoint = root(pid) + "/copilot/intent"
    ctx = {"area": region()}
    missing = post(
        client,
        endpoint,
        {
            "question": "Compare drainage routing and watersheds.",
            "context": ctx,
        },
    )
    assert (
        missing["status"] == "recommended"
        and missing["readiness"]["status"] == "needs_inputs"
    )
    assert [m["key"] for m in missing["readiness"]["missing"]] == ["dem"]
    from orchestration.queue import list_jobs

    assert (
        list_jobs(pid) == [] and get(client, root(pid) + "/runs")["runs"] == []
    )
    yy, xx = np.indices((64, 64))
    ctx.update(
        dem_id=raster(
            tmp_path,
            "guided-dem",
            (100.0 - yy + 0.2 * xx).astype(np.float32)[None],
        ),
        dem_meters_confirmed=True,
    )
    ready = post(
        client,
        endpoint,
        {
            "question": "Compare drainage routing and watersheds.",
            "context": ctx,
        },
    )
    assert ready["readiness"]["status"] == "ready_for_review"
    assert ready["readiness"]["sources"] == ["dem"] and list_jobs(pid) == []
    _, run = approve(
        client,
        pid,
        ctx,
        ready["task"],
        question="Compare drainage routing and watersheds.",
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    assert done["steps"]["mfd"]["metrics"]["conservation_error_cells"] < 1e-6
    assert len(calls) == 2


@pytest.mark.parametrize(
    "reply",
    [
        {"status": "unsupported"},
        {
            "status": "clarification",
            "clarification": "Which variable and dates?",
        },
    ],
)
def test_guided_copilot_abstains_without_running_jobs(
    client, monkeypatch, reply
):
    pid = project(client)

    class Provider:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="guided-fixture"
        )

        async def complete_json(self, *_):
            return reply

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    response = post(
        client,
        root(pid) + "/copilot/intent",
        {
            "question": "An unsupported or ambiguous research question",
            "context": {"area": region()},
        },
    )
    assert (
        response["status"] == reply["status"] and response["readiness"] is None
    )
    assert get(client, root(pid) + "/runs")["runs"] == []
    assert (
        client.post(
            root(pid) + "/copilot/intent",
            json={"question": "test", "context": {"area": region()}},
        ).status_code
        == 403
    )


def test_guided_readiness_validates_optical_roles_and_actual_asset(
    client, tmp_path
):
    from intelligence.research_copilot import readiness

    pid = project(client)
    image = raster(
        tmp_path, "guided-optical", np.full((2, 64, 64), 0.2, np.float32)
    )
    ctx = ResearchContext.model_validate(
        {
            "area": region(),
            "image_id": image,
            "optical_config": {
                "bands": {"nir": 1, "red": 2},
                "reflectance_confirmed": True,
                "clear_attested": True,
            },
        }
    )
    value = readiness(pid, ctx, "optical_ecology")
    assert value["status"] == "needs_inputs"
    assert "optical_role:swir1" in [m["key"] for m in value["missing"]]
    offsite = raster(
        tmp_path,
        "guided-offsite",
        np.zeros((1, 64, 64), np.float32),
        x_offset=1000,
    )
    ctx = ResearchContext.model_validate(
        {"area": region(), "dem_id": offsite, "dem_meters_confirmed": True}
    )
    assert (
        readiness(pid, ctx, "hydrology_research")["status"]
        == "incompatible_inputs"
    )


def test_copilot_assessment_distinguishes_execution_from_accuracy(
    client, tmp_path
):
    pid = project(client)
    add_feature(client, pid, region(10, 10, 20, 20), "test polygon")
    _, run = approve(client, pid, {"area": region()}, "vector_review")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed"
    endpoint = root(pid) + "/runs/" + run["id"] + "/assessment"
    result = get(client, endpoint)
    report = get(client, root(pid) + "/runs/" + run["id"] + "/report")
    assert result["accuracy_status"] == "not_independently_established"
    assert result["completed_steps"] == result["planned_steps"] == 4
    assert result["report_sha256"] == report["report_sha256"]
    assert (
        canonical_hash(
            {k: v for k, v in result.items() if k != "assessment_sha256"}
        )
        == result["assessment_sha256"]
    )
    for finding in result["findings"]:
        original = next(
            s for s in report["sections"] if s["step"] == finding["step"]
        )
        assert finding["output_sha256"] == original["output_sha256"]
        assert all(
            f["value"] == original["metrics"][f["metric"]]
            for f in finding["facts"]
        )
    assert client.get(endpoint).status_code == 403
    from storage.database import _connect

    with _connect() as conn:
        row = conn.execute(
            "UPDATE gis_job_results SET content=? WHERE job_id=?",
            ("{}", done["steps"]["area"]["job_id"]),
        )
        assert row.rowcount == 1
    assert client.get(endpoint, headers=TOKEN).status_code == 422


@pytest.mark.parametrize(
    "skill,phrase",
    [(0.1, "improves"), (0.0, "does not improve"), (-0.2, "does not improve")],
)
def test_copilot_predictive_skill_is_not_accuracy(skill, phrase):
    from intelligence.research_assessment import finding

    kind, statement, next_action = finding(
        "terrain_optical_association", {"cv_skill": skill}
    )
    assert kind == "predictive_comparison" and phrase in statement
    assert (
        "causation" in next_action
        and "separate geographic region" in next_action
    )


def test_copilot_readiness_checks_alignment_and_budget_without_provider(
    client, tmp_path, monkeypatch
):
    pid = project(client)

    def forbidden(*_):
        raise AssertionError("Readiness must not call the LLM")

    monkeypatch.setattr("intelligence.research_routes.get_provider", forbidden)
    before = raster(
        tmp_path, "preflight-before", np.ones((1, 64, 64), np.uint16)
    )
    after = raster(
        tmp_path,
        "preflight-shift",
        np.ones((1, 64, 64), np.uint16),
        x_offset=0.5,
    )
    context = {
        "area": region(),
        "image_id": before,
        "after_image_id": after,
        "raster_config": {
            "mode": "categorical",
            "bands": [1],
            "unit": "class code",
            "semantics_confirmed": True,
        },
    }
    endpoint = root(pid) + "/copilot/readiness/landscape_research"
    value = post(client, endpoint, context)
    assert (
        value["status"] == "incompatible_inputs"
        and "aligned" in value["diagnostic"]
    )
    context["after_image_id"] = raster(
        tmp_path, "preflight-aligned", np.full((1, 64, 64), 2, np.uint16)
    )
    value = post(client, endpoint, context)
    assert value["status"] == "ready_for_review"
    assert len(value["native_grids"]) == 3
    assert all(
        g["window_pixels"] <= g["pixel_budget"] for g in value["native_grids"]
    )
    context["max_pixels"] = 100
    value = post(client, endpoint, context)
    assert (
        value["status"] == "incompatible_inputs"
        and "budget" in value["diagnostic"]
    )
    from orchestration.queue import list_jobs

    assert (
        list_jobs(pid) == [] and get(client, root(pid) + "/runs")["runs"] == []
    )
    assert client.post(endpoint, json=context).status_code == 403


def test_configured_preset_preserves_comparison_design_and_rejects_unknown_parameters():
    from intelligence.research_copilot_parameters import configured_preset

    plan = configured_preset(
        "terrain_ecology", {"block_cells": 8, "buffer_cells": 2}
    )
    assert len(plan.steps) == 3
    assert {s.params["predictor"] for s in plan.steps} == {
        "elevation",
        "slope",
        "log_flow",
    }
    assert all(
        s.params["block_cells"] == 8 and s.params["buffer_cells"] == 2
        for s in plan.steps
    )
    for options in (
        {"block_cells": 1},
        {"block_cells": 2.5},
        {"index": 1},
        {"block_cells": True},
    ):
        with pytest.raises(ValueError):
            configured_preset("terrain_ecology", options)
    with pytest.raises(ValueError):
        configured_preset("building_holdout", {"block_cells": 8})


def test_guided_parameters_are_sealed_and_readiness_uses_actual_options(
    client, tmp_path
):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = raster(
        tmp_path,
        "guided-parameters",
        (100.0 - yy + 0.2 * xx).astype(np.float32)[None],
    )
    ctx = {"area": region(), "dem_id": dem, "dem_meters_confirmed": True}
    options = {"stream_cells": 24, "height_threshold_m": 1.5}
    ready = post(
        client,
        root(pid) + "/copilot/readiness/drainage_screening",
        {"context": ctx, "options": options},
    )
    assert ready["status"] == "ready_for_review"
    proposal = post(
        client,
        root(pid) + "/plan",
        {
            "question": "Screen relative drainage height",
            "preset": "drainage_screening",
            "context": ctx,
            "preset_options": options,
        },
    )
    steps = {s["id"]: s for s in proposal["plan"]["steps"]}
    assert (
        steps["height"]["params"]["stream_cells"]
        == steps["routing"]["params"]["stream_cells"]
        == 24
    )
    assert steps["height"]["params"]["height_threshold_m"] == 1.5
    assert proposal["planner"]["parameter_overrides"] == options
    modified = json.loads(json.dumps(proposal["plan"]))
    modified["steps"][0]["params"]["stream_cells"] = 25
    post(
        client,
        root(pid) + "/runs",
        {
            "question": "Screen relative drainage height",
            "context": ctx,
            "plan": modified,
            "plan_sha256": proposal["plan_sha256"],
        },
        code=422,
    )
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": "Screen relative drainage height",
            "context": ctx,
            "plan": proposal["plan"],
            "plan_sha256": proposal["plan_sha256"],
        },
        code=201,
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)


def test_adaptive_natural_diagnosis_common_support_and_verified_comparison(
    client, tmp_path
):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    z = (100.0 + xx + yy * 0.2).astype(np.float32)
    dem = raster(tmp_path, "adaptive-dem", z[None])
    signal = (z - z.min()) / 300.0
    image = raster(
        tmp_path,
        "adaptive-optical",
        np.stack([np.full(z.shape, 0.2), 0.2 + signal]).astype(np.float32),
    )
    ctx = {
        "area": region(),
        "dem_id": dem,
        "image_id": image,
        "dem_meters_confirmed": True,
        "optical_config": {
            "bands": {"red": 1, "nir": 2},
            "reflectance_confirmed": True,
            "clear_attested": True,
        },
    }
    ready = post(
        client,
        root(pid) + "/copilot/readiness/natural_site_diagnosis",
        {"context": ctx, "options": {"block_cells": 8, "buffer_cells": 2}},
    )
    assert (
        ready["status"] == "ready_for_review"
        and ready["adaptive_advice"][0]["candidates"]
    )
    assert all(
        c["options"]["buffer_cells"] == 2
        for c in ready["adaptive_advice"][0]["candidates"]
    )
    _, run = approve(client, pid, ctx, "natural_site_diagnosis")
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    report = get(client, root(pid) + "/runs/" + run["id"] + "/assessment")
    compare = report["adaptive_comparison"]
    assert compare["status"] in (
        "exploratory_preference",
        "inconclusive",
        "stop_no_baseline_gain",
    )
    assert len(compare["candidates"]) == 2
    assert all(
        row["output_sha256"] == done["steps"][row["step"]]["output_sha256"]
        for row in compare["candidates"]
    )
    assert report["accuracy_status"] == "not_independently_established"


def test_production_approval_idempotent_concurrent_replay_and_project_isolation(
    client, monkeypatch
):
    monkeypatch.setenv("GEOFATHOM_EXTERNAL_WORKER", "1")
    pid = project(client)
    other = project(client, "Other project")
    ctx = {"area": region()}
    draft = post(
        client,
        root(pid) + "/plan",
        {"question": QUESTION, "context": ctx, "preset": "vector_review"},
    )
    request_id = str(uuid4())
    body = {
        "question": QUESTION,
        "context": ctx,
        "plan": draft["plan"],
        "plan_sha256": draft["plan_sha256"],
        "request_id": request_id,
    }
    # Same client request delivered many times, including concurrent deliveries.
    with ThreadPoolExecutor(max_workers=6) as pool:
        replies = list(
            pool.map(
                lambda _: post(client, root(pid) + "/runs", body, 201),
                range(12),
            )
        )
    assert len({r["id"] for r in replies}) == 1
    uid = replies[0]["id"]
    assert len(engine.list_runs(pid)) == 1
    post(client, root(pid) + "/runs", {**body, "autonomous": True}, 422)
    post(
        client,
        root(pid) + "/runs",
        {**body, "question": "Different user question"},
        422,
    )
    # A replay is recovery of the original approval, never a new approval
    # of the changed project.
    add_feature(client, pid, region(10, 10, 20, 20), "Changed after approval")
    assert post(client, root(pid) + "/runs", body, 201)["id"] == uid
    assert len(engine.list_runs(pid)) == 1
    assert get(client, root(other) + "/runs")["runs"] == []
    draft2 = post(
        client,
        root(other) + "/plan",
        {"question": QUESTION, "context": ctx, "preset": "vector_review"},
    )
    other_run = post(
        client,
        root(other) + "/runs",
        {**body, "plan": draft2["plan"], "plan_sha256": draft2["plan_sha256"]},
        201,
    )
    assert other_run["id"] != uid
    engine.cancel(pid, uid)
    assert post(client, root(pid) + "/runs", body, 201)["status"] == "cancelled"
    assert len(engine.list_runs(pid)) == 1


def test_production_recovery_after_enqueue_before_publication(
    client, monkeypatch
):
    monkeypatch.setenv("GEOFATHOM_EXTERNAL_WORKER", "1")
    pid = project(client)
    _, run = approve(client, pid, {"area": region()})
    uid = run["id"]
    original = engine._publish

    def crash(*args, **kwargs):
        raise RuntimeError("Simulated orchestrator exit before publication")

    monkeypatch.setattr(engine, "_publish", crash)
    with pytest.raises(RuntimeError, match="Simulated orchestrator exit"):
        engine.advance(pid, uid)
    from orchestration.queue import list_jobs

    first = list_jobs(pid)
    assert len(first) == 2
    assert all(
        n["status"] == "pending" for n in engine.get(pid, uid)["steps"].values()
    )
    monkeypatch.setattr(engine, "_publish", original)
    restored = engine.advance(pid, uid)
    assert {j["id"] for j in first} == {j["id"] for j in list_jobs(pid)}
    assert sum(n["status"] == "queued" for n in restored["steps"].values()) == 2
    assert engine.cancel(pid, uid)["status"] == "cancelled"


def test_production_retry_refuses_corrupted_successful_checkpoint(
    client, monkeypatch
):
    monkeypatch.setenv("GEOFATHOM_EXTERNAL_WORKER", "1")
    pid = project(client)
    _, run = approve(client, pid, {"area": region()})
    uid = run["id"]
    add_feature(client, pid, region(10, 10, 20, 20), "Unapproved change")
    from orchestration.queue import _worker, list_jobs
    from storage.database import database_path, _connect

    for _ in range(12):
        state = engine.advance(pid, uid)
        if state["status"] in engine.TERMINAL:
            break
        for n in state["steps"].values():
            if n["status"] == "queued":
                _worker(n["job_id"], str(database_path().resolve()))
    assert (
        state["status"] == "failed"
        and state["steps"]["area"]["status"] == "completed"
    )
    area = state["steps"]["area"]["job_id"]
    count = len(list_jobs(pid))
    with _connect() as c:
        assert (
            c.execute(
                "UPDATE gis_job_results SET content=? WHERE job_id=?",
                ("{}", area),
            ).rowcount
            == 1
        )
    with pytest.raises(ValueError, match="checkpoint evidence"):
        engine.retry(pid, uid)
    assert (
        engine.get(pid, uid)["status"] == "failed"
        and len(list_jobs(pid)) == count
    )


def test_rc_service_fingerprint_is_authenticated_and_matches_approved_execution(
    client,
):
    from intelligence.research_plan import research_software

    pid = project(client)
    endpoint = root(pid) + "/copilot/qualification-identity"
    assert client.get(endpoint).status_code == 403
    identity = get(client, endpoint)["software"]
    assert identity == research_software()
    proposal, run = approve(client, pid, {"area": region()}, "vector_review")
    assert proposal["context"]["software"] == identity
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed"
    assert (
        get(client, root(pid) + "/runs/" + run["id"] + "/report")["context"][
            "software"
        ]
        == identity
    )


def test_research_discovery_api_metadata_only(client, monkeypatch):
    from imagery import stac

    calls = []

    async def fake_search(bbox, collection, limit, start_date, end_date):
        calls.append((bbox, collection, limit, start_date, end_date))
        return {
            "items": [
                {
                    "id": "clear",
                    "collection": collection,
                    "datetime": "2026-01-20T00:00:00Z",
                    "bbox": list(bbox),
                    "cloud_cover": 5,
                },
                {
                    "id": "cloudy",
                    "collection": collection,
                    "datetime": "2026-01-20T00:00:00Z",
                    "bbox": list(bbox),
                    "cloud_cover": 90,
                },
            ]
        }

    monkeypatch.setattr(stac, "search_stac", fake_search)
    pid = project(client)
    url = root(pid) + "/data/discover"
    body = {
        "bbox": [-83.0, 39.0, -82.0, 40.0],
        "collection": "sentinel-2-l2a",
        "start_date": "2026-01-01",
        "end_date": "2026-02-01",
    }
    result = post(client, url, body)
    assert [r["id"] for r in result["candidates"]] == ["clear"]
    assert result["rejected"][0]["reasons"] == ["excessive_cloud_cover"]
    assert result["asset_approval"] is False
    assert get(client, root(pid) + "/runs") == {"runs": []}
    assert len(calls) == 1
    post(client, url, {**body, "bbox": [-83.0, 39.0, -79.0, 40.0]}, 422)
    post(client, url, {**body, "start_date": "2026-02-30"}, 422)
    post(client, url, {**body, "unexpected_url": "https://example.org"}, 422)
    assert len(calls) == 1
    response = client.post(url, json=body)
    assert response.status_code == 403
    assert len(calls) == 1


def test_research_discovery_api_provider_failure(client, monkeypatch):
    import httpx
    from imagery import stac

    async def unavailable(*args):
        raise httpx.ConnectError("catalog offline")

    monkeypatch.setattr(stac, "search_stac", unavailable)
    pid = project(client)
    result = post(
        client,
        root(pid) + "/data/discover",
        {
            "bbox": [-83.0, 39.0, -82.0, 40.0],
            "collection": "sentinel-1-grd",
            "start_date": "2026-01-01",
            "end_date": "2026-02-01",
        },
        502,
    )
    assert (
        result["detail"] == "Public catalog discovery unavailable or invalid."
    )


def test_research_alignment_api_creates_unapproved_asset(client, tmp_path):
    from imagery.store import image_file, list_images
    from imagery.harmonize import digest

    source = raster(
        tmp_path,
        "align-source",
        np.arange(64, dtype=np.float32).reshape(1, 8, 8),
    )
    template = raster(
        tmp_path, "align-template", np.zeros((1, 8, 8), np.float32)
    )
    pid = project(client)
    url = root(pid) + "/data/align"
    body = {
        "source_id": source,
        "template_id": template,
        "source_sha256": digest(image_file(source)),
        "template_sha256": digest(image_file(template)),
        "kind": "continuous",
        "method": "bilinear",
        "minimum_valid_fraction": 1.0,
        "confirm_derived_grid": True,
    }
    before = list_images()["count"]
    post(client, url, {**body, "source_sha256": "0" * 64}, 422)
    post(client, url, {**body, "confirm_derived_grid": False}, 422)
    post(client, url, {**body, "kind": "categorical"}, 422)
    assert client.post(url, json=body).status_code == 403
    assert list_images()["count"] == before
    result = post(client, url, body, 201)
    receipt = result["alignment"]
    asset = result["asset"]
    assert result["research_approval"] is False and asset["id"] not in (
        source,
        template,
    )
    assert (
        receipt["valid_fraction"] == 1.0
        and receipt["output_sha256"] == asset["sha256"]
    )
    assert json.loads(asset["provenance"]) == receipt
    assert digest(image_file(source)) == body["source_sha256"]
    assert digest(image_file(template)) == body["template_sha256"]
    with (
        rasterio.open(image_file(asset["id"])) as aligned,
        rasterio.open(image_file(source)) as original,
    ):
        np.testing.assert_array_equal(aligned.read(1), original.read(1))
        assert aligned.transform == original.transform
    assert get(client, root(pid) + "/runs") == {"runs": []}
    assert list_images()["count"] == before + 1


def test_scientific_design_missing_data_then_prepare_same_graph(
    client, tmp_path, monkeypatch
):
    calls = []
    raw = {
        "status": "designed",
        "plan": {
            "title": "Drainage and terrain study",
            "steps": [
                {"id": "area", "tool": "measure"},
                {"id": "terrain", "tool": "terrain_summary"},
                {
                    "id": "drainage",
                    "tool": "hydrology_flow",
                    "depends_on": ["terrain"],
                },
            ],
        },
    }

    class Provider:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="design-fixture"
        )

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            assert "available" not in data and "context" not in data
            if data.get("task") == "extract_scientific_requirements":
                assert len(calls) == 1
                assert data["question"] == "Compare terrain and drainage."
                assert "plan" not in data
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {"tool": "terrain_summary", "quote": "terrain"},
                            {"tool": "hydrology_flow", "quote": "drainage"},
                        ]
                    },
                }
            assert len(calls) == 2
            assert data["tool_input_requirements"]["hydrology_flow"] == ["dem"]
            assert {row["tool"] for row in data["requirements"]["steps"]} == {
                "terrain_summary",
                "hydrology_flow",
            }
            return raw

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    pid = project(client)
    endpoint = root(pid) + "/design"
    body = {
        "question": "Compare terrain and drainage.",
        "context": {"area": region()},
    }
    first = post(client, endpoint, body)
    assert (
        first["status"] == "designed" and first["execution_authorized"] is False
    )
    assert len(calls) == 2
    assert first["planner"]["intent_coverage"]["status"] == "satisfied"
    assert first["planner"]["intent_coverage"]["required_steps"] == 2
    assert {
        row["tool"] for row in first["plan"]["intent_requirements"]["steps"]
    } == {"terrain_summary", "hydrology_flow"}
    assert first["proposal"] is None and "plan_sha256" not in first
    assert first["assessment"]["status"] == "needs_inputs"
    assert first["assessment"]["requirements"] == [
        {
            "key": "dem",
            "status": "missing",
            "steps": ["drainage", "terrain"],
            "catalog_hints": [],
        }
    ]
    assert first["assessment"]["dependency_layers"] == [
        ["area", "terrain"],
        ["drainage"],
    ]
    assert get(client, root(pid) + "/runs") == {"runs": []}
    dem = raster(
        tmp_path,
        "design-dem",
        np.arange(64 * 64, dtype=np.float32).reshape(1, 64, 64),
    )
    updated = {
        **body,
        "context": {
            **body["context"],
            "dem_id": dem,
            "dem_meters_confirmed": True,
        },
        "plan": first["plan"],
        "prepare": True,
    }
    ready = post(client, endpoint + "/assess", updated)
    assert len(calls) == 2 and ready["plan"] == first["plan"]
    assert ready["assessment"]["status"] == "ready_for_review", ready
    assert (
        ready["proposal"]["plan"] == first["plan"]
        and ready["execution_authorized"] is False
    )
    assert ready["design_sha256"] != first["design_sha256"]
    assert get(client, root(pid) + "/runs") == {"runs": []}
    approved = post(
        client,
        root(pid) + "/runs",
        {
            "question": body["question"],
            "context": updated["context"],
            "plan": ready["proposal"]["plan"],
            "plan_sha256": ready["proposal"]["plan_sha256"],
        },
        201,
    )
    assert approved["status"] == "ready"
    assert (
        approved["plan"]["intent_requirements"]
        == first["plan"]["intent_requirements"]
    )
    assert len(calls) == 2


@pytest.mark.parametrize(
    "reply",
    [
        {"status": "unsupported"},
        {
            "status": "clarification",
            "clarification": "Which dates should be compared?",
        },
    ],
)
def test_scientific_design_abstention_and_clarification(
    client, monkeypatch, reply
):
    class Provider:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="design-fixture"
        )

        async def complete_json(self, *_):
            return reply

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    pid = project(client)
    body = {"question": "Unspecified research.", "context": {"area": region()}}
    result = post(client, root(pid) + "/design", body)
    assert result["status"] == reply["status"] and result["assessment"] is None
    assert result["plan"] is None and result["proposal"] is None
    assert result["execution_authorized"] is False
    assert client.post(root(pid) + "/design", json=body).status_code == 403
    assert get(client, root(pid) + "/runs") == {"runs": []}


def test_scientific_design_rejects_invalid_provider_after_one_repair(
    client, monkeypatch
):
    calls = []

    class Provider:
        settings = SimpleNamespace(
            llm_provider="fixture", llm_model="design-fixture"
        )

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            if data.get("task") == "extract_scientific_requirements":
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {
                                "tool": "measure",
                                "quote": "Test invalid provider",
                            }
                        ]
                    },
                }
            calls.append(data)
            return {
                "status": "designed",
                "plan": {
                    "title": "Invalid",
                    "steps": [{"id": "a", "tool": "not_registered"}],
                },
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    pid = project(client)
    post(
        client,
        root(pid) + "/design",
        {"question": "Test invalid provider", "context": {"area": region()}},
        422,
    )
    assert len(calls) == 2 and "original_request" in calls[1]
    assert get(client, root(pid) + "/runs") == {"runs": []}


def test_scientific_design_parameter_requirements_and_conflicts(client):
    pid = project(client)
    endpoint = root(pid) + "/design/assess"
    body = {
        "question": "Explore mixed methods.",
        "context": {"area": region()},
        "plan": {
            "title": "Mixed requirements",
            "steps": [
                {
                    "id": "optical",
                    "tool": "optical_profile",
                    "params": {"index": "ndvi"},
                },
                {
                    "id": "buildings",
                    "tool": "building_extraction",
                    "params": {"model_index": 3},
                },
                {"id": "classes", "tool": "landscape_metrics"},
                {"id": "trend", "tool": "raster_trend"},
            ],
        },
        "prepare": True,
    }
    result = post(client, endpoint, body)
    assert (
        result["assessment"]["status"] == "incompatible_design"
        and result["proposal"] is None
    )
    required = {r["key"]: r for r in result["assessment"]["requirements"]}
    assert required["building_models_at_least:4"]["status"] == "missing"
    assert required["optical_role:red"]["status"] == "missing"
    assert required["optical_role:nir"]["status"] == "missing"
    assert required["image"]["catalog_hints"] == [
        "sentinel-2-l2a",
        "landsat-c2-l2",
    ]
    assert "raster_categorical" in required and "raster_timeseries" in required
    assert get(client, root(pid) + "/runs") == {"runs": []}


@pytest.mark.parametrize(
    "family",
    ["routing", "connectivity", "vegetation_threshold", "spatial_neighborhood"],
)
def test_controlled_experiment_real_raster_workflow(
    client, tmp_path, monkeypatch, family
):
    from intelligence.research_experiments import FAMILIES, recognize

    def forbidden(*_):
        raise AssertionError("Controlled experiment must not use a provider")

    monkeypatch.setattr("intelligence.research_routes.get_provider", forbidden)
    pid = project(client)
    context = {"area": region()}
    yy, xx = np.indices((64, 64))
    endpoint = root(pid) + "/experiments/prepare"
    question = "Run the selected controlled sensitivity protocol."
    body = {"family": family, "question": question, "context": context}
    missing = post(client, endpoint, body)
    assert (
        missing["assessment"]["status"] == "needs_inputs"
        and missing["proposal"] is None
    )
    if family == "routing":
        context.update(
            dem_id=raster(
                tmp_path,
                "experiment-dem",
                (100.0 - yy).astype(np.float32)[None],
            ),
            dem_meters_confirmed=True,
        )
    elif family == "connectivity":
        context.update(
            image_id=raster(
                tmp_path,
                "experiment-classes",
                (1 + (xx + yy) % 2).astype(np.uint16)[None],
            ),
            raster_config={
                "mode": "categorical",
                "bands": [1],
                "unit": "class code",
                "semantics_confirmed": True,
            },
        )
    elif family == "vegetation_threshold":
        ndvi = np.where(xx < 32, 0.25, 0.35)
        image = np.stack([0.3 * (1 - ndvi), 0.3 * (1 + ndvi)]).astype(
            np.float32
        )
        context.update(
            image_id=raster(tmp_path, "experiment-optical", image),
            optical_config={
                "bands": {"red": 1, "nir": 2},
                "reflectance_confirmed": True,
                "clear_attested": True,
            },
        )
    else:
        context.update(
            image_id=raster(
                tmp_path,
                "experiment-spatial",
                (xx + yy).astype(np.float32)[None],
            ),
            raster_config={
                "mode": "continuous",
                "bands": [1],
                "unit": "m",
                "semantics_confirmed": True,
            },
        )
    prepared = post(client, endpoint, {**body, "context": context})
    assert prepared["assessment"]["status"] == "ready_for_review", prepared
    proposal = prepared["proposal"]
    assert (
        recognize(proposal["plan"]) == family
        and prepared["execution_authorized"] is False
    )
    assert get(client, root(pid) + "/runs") == {"runs": []}
    assert (
        client.post(endpoint, json={**body, "context": context}).status_code
        == 403
    )
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": proposal["plan"],
            "plan_sha256": proposal["plan_sha256"],
        },
        201,
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", done["steps"]
    assessment = get(client, root(pid) + "/runs/" + run["id"] + "/assessment")
    comparison = assessment["controlled_experiment"]
    assert comparison["status"] == "descriptive_comparison", comparison
    assert assessment["accuracy_status"] == "not_independently_established"
    assert comparison["valid_pixels"] == 3136
    assert len(comparison["candidates"]) == len(FAMILIES[family][2])
    if family == "connectivity":
        assert [r["value"] for r in comparison["candidates"]] == [3136, 2]
    elif family == "vegetation_threshold":
        assert [r["value"] for r in comparison["candidates"]] == pytest.approx(
            [1.0, 0.5, 0.0]
        )
    elif family == "routing":
        assert all(r["value"] > 0 for r in comparison["candidates"])
    else:
        assert all(r["value"] > 0.9 for r in comparison["candidates"])
    assert (
        canonical_hash(
            {k: v for k, v in assessment.items() if k != "assessment_sha256"}
        )
        == assessment["assessment_sha256"]
    )


@pytest.mark.parametrize(
    "family", ["runoff_factorial", "routing_factorial", "savi_factorial"]
)
def test_factorial_real_raster_workflow(client, tmp_path, monkeypatch, family):
    from intelligence.research_factorial import recognize
    from intelligence.research_hazards import curve_number_depth

    def forbidden(*_):
        raise AssertionError("Factorial preparation must not call the LLM")

    monkeypatch.setattr("intelligence.research_routes.get_provider", forbidden)
    pid = project(client)
    context = {"area": region()}
    yy, xx = np.indices((64, 64))
    endpoint = root(pid) + "/experiments/factorial/prepare"
    question = "Evaluate the registered two-factor sensitivity experiment."
    body = {
        "family": family,
        "question": question,
        "context": context,
        "max_jobs": 4,
    }
    post(client, endpoint, {**body, "max_jobs": 3}, 422)
    post(client, endpoint, {**body, "max_jobs": True}, 422)
    missing = post(client, endpoint, body)
    assert (
        missing["assessment"]["status"] == "needs_inputs"
        and missing["proposal"] is None
    )
    if family == "savi_factorial":
        # Two reflectance regimes with known SAVI for both soil L values.
        red = np.where(xx < 32, 0.1, 0.2)
        nir = np.where(xx < 32, 0.5, 0.3)
        context.update(
            image_id=raster(
                tmp_path,
                "factorial-optical",
                np.stack([red, nir]).astype(np.float32),
            ),
            optical_config={
                "bands": {"red": 1, "nir": 2},
                "reflectance_confirmed": True,
                "clear_attested": True,
            },
        )
    else:
        context.update(
            dem_id=raster(
                tmp_path, "factorial-dem", (100.0 - yy).astype(np.float32)[None]
            ),
            dem_meters_confirmed=True,
        )
    prepared = post(client, endpoint, {**body, "context": context})
    assert prepared["assessment"]["status"] == "ready_for_review", prepared
    assert prepared["budget"] == {
        "authorized_max_jobs": 4,
        "planned_jobs": 4,
        "unused_jobs": 0,
    }
    proposal = prepared["proposal"]
    assert (
        recognize(proposal["plan"]) == family
        and prepared["execution_authorized"] is False
    )
    assert get(client, root(pid) + "/runs") == {"runs": []}
    assert (
        client.post(endpoint, json={**body, "context": context}).status_code
        == 403
    )
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": proposal["plan"],
            "plan_sha256": proposal["plan_sha256"],
        },
        201,
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", done["steps"]
    assessment = get(client, root(pid) + "/runs/" + run["id"] + "/assessment")
    result = assessment["factorial_experiment"]
    assert result["status"] == "descriptive_comparison", result
    assert result["valid_pixels"] == 3136 and len(result["arms"]) == 4
    assert assessment["accuracy_status"] == "not_independently_established"
    values = [a["value"] for a in result["arms"]]
    if family == "runoff_factorial":
        assert values == pytest.approx(
            [
                curve_number_depth(p, c)
                for p in (50.0, 100.0)
                for c in (60.0, 80.0)
            ]
        )
    elif family == "savi_factorial":
        expected = []
        for soil in (0.25, 0.75):
            for threshold in (0.2, 0.4):
                expected.append(
                    sum(
                        (1 + soil) * (n - r) / (n + r + soil) >= threshold
                        for r, n in ((0.1, 0.5), (0.2, 0.3))
                    )
                    / 2
                )
        assert values == pytest.approx(expected)
    else:
        assert all(0 < v <= 3136 for v in values)
    v00, v01, v10, v11 = values
    a, b = result["factors"]
    c = result["contrasts"]
    assert c["main_effects"][a] == pytest.approx(
        ((v10 - v00) + (v11 - v01)) / 2
    )
    assert c["main_effects"][b] == pytest.approx(
        ((v01 - v00) + (v11 - v10)) / 2
    )
    assert c["interaction_difference_of_differences"] == pytest.approx(
        v11 - v10 - v01 + v00
    )
    assert (
        canonical_hash(
            {k: v for k, v in assessment.items() if k != "assessment_sha256"}
        )
        == assessment["assessment_sha256"]
    )


def test_adaptive_campaign_real_dem_reuses_jobs_and_stops(
    client, tmp_path, monkeypatch
):
    def forbidden(*_):
        raise AssertionError("Adaptive campaign must not call the LLM")

    monkeypatch.setattr("intelligence.research_routes.get_provider", forbidden)
    pid = project(client)
    yy, xx = np.indices((64, 64))
    context = {
        "area": region(),
        "dem_id": raster(
            tmp_path, "campaign-dem", (100.0 - yy).astype(np.float32)[None]
        ),
        "dem_meters_confirmed": True,
    }
    question = "Explore nonlinear rainfall and curve number response."
    prepared = post(
        client,
        root(pid) + "/experiments/factorial/prepare",
        {
            "family": "runoff_factorial",
            "question": question,
            "context": context,
            "max_jobs": 4,
        },
    )
    proposal = prepared["proposal"]
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": proposal["plan"],
            "plan_sha256": proposal["plan_sha256"],
        },
        201,
    )
    run = drive(client, pid, run["id"])
    assert run["status"] == "completed", run["steps"]
    root_id = run["id"]
    root_report = get(client, root(pid) + "/runs/" + root_id + "/report")
    seen = {s["job_id"] for s in run["steps"].values()}
    for round_no in range(3):
        endpoint = root(pid) + "/runs/" + run["id"] + "/campaign"
        assert client.get(endpoint).status_code == 403
        before = get(client, root(pid) + "/runs")
        result = get(client, endpoint)
        assert (
            result == get(client, endpoint)
            and get(client, root(pid) + "/runs") == before
        )
        assert result["total_planned_jobs"] == len(seen) <= 10
        if result["status"] != "next_round":
            assert result["status"] in (
                "sampled_tolerance_met",
                "budget_exhausted",
            ), result
            assert not result["next_steps"] and result["proposal"] is None
            break
        assert len(result["next_steps"]) == (2 if round_no == 0 else 4)
        post(client, endpoint + "/approve", {"plan_sha256": "0" * 64}, 422)
        digest = result["proposal"]["plan_sha256"]
        child = post(
            client, endpoint + "/approve", {"plan_sha256": digest}, 201
        )
        assert get(client, endpoint)["status"] == "already_extended"
        post(client, endpoint + "/approve", {"plan_sha256": digest}, 422)
        assert all(
            child["steps"][sid]["job_id"] == node["job_id"]
            for sid, node in run["steps"].items()
        )
        jobs = {s["job_id"] for s in child["steps"].values()}
        assert len(jobs - seen) == len(result["next_steps"])
        seen = jobs
        run = drive(client, pid, child["id"])
        assert run["status"] == "completed", run["steps"]
    else:
        pytest.fail("Campaign did not stop within the fixed round budget")
    assert (
        get(client, root(pid) + "/runs/" + root_id + "/report") == root_report
    )
    assert len(seen) in (6, 10)
    assert result["remaining_jobs"] == 10 - len(seen)


def test_adaptive_campaign_real_savi_rejects_drift_and_concurrent_approval(
    client, tmp_path, monkeypatch
):
    """Numerical optical campaign plus real input drift and competing approvals."""
    from imagery.store import image_file

    def forbidden(*_):
        raise AssertionError(
            "Adaptive scientific campaign must not call the LLM"
        )

    monkeypatch.setattr("intelligence.research_routes.get_provider", forbidden)
    pid = project(client)
    yy, xx = np.indices((64, 64))
    red = np.full(xx.shape, 0.1, dtype=np.float32)
    nir = (0.105 + xx / 150).astype(np.float32)
    image = raster(tmp_path, "campaign-savi", np.stack([red, nir]))
    context = {
        "area": region(),
        "image_id": image,
        "optical_config": {
            "bands": {"red": 1, "nir": 2},
            "reflectance_confirmed": True,
            "clear_attested": True,
        },
    }
    question = "Explore sensitivity of SAVI selected area to soil adjustment and threshold."
    prep = post(
        client,
        root(pid) + "/experiments/factorial/prepare",
        {
            "family": "savi_factorial",
            "question": question,
            "context": context,
            "max_jobs": 4,
        },
    )
    proposal = prep["proposal"]
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": proposal["plan"],
            "plan_sha256": proposal["plan_sha256"],
        },
        201,
    )
    run = drive(client, pid, run["id"])
    assert run["status"] == "completed", run["steps"]
    root_id = run["id"]
    root_report = get(client, root(pid) + "/runs/" + root_id + "/report")
    endpoint = root(pid) + "/runs/" + root_id + "/campaign"
    initial = get(client, endpoint)
    assert initial["status"] == "next_round", initial
    # Changing actual stored source bytes after the root must invalidate preparation.
    path = image_file(image)
    original = path.read_bytes()
    try:
        with rasterio.open(path, "r+") as ds:
            ds.write(np.full((64, 64), 0.7, np.float32), 2)
        assert path.read_bytes() != original
        post(
            client,
            endpoint + "/approve",
            {"plan_sha256": initial["proposal"]["plan_sha256"]},
            422,
        )
        assert len(get(client, root(pid) + "/runs")["runs"]) == 1
    finally:
        path.write_bytes(original)
    current = get(client, endpoint)
    assert (
        current["proposal"]["plan_sha256"] == initial["proposal"]["plan_sha256"]
    )

    # The durable single-child transaction must arbitrate simultaneous approvals.
    def approve_once():
        return client.post(
            endpoint + "/approve",
            json={"plan_sha256": current["proposal"]["plan_sha256"]},
            headers=TOKEN,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(lambda _: approve_once(), range(2)))
    assert sorted(r.status_code for r in replies) == [201, 422], [
        r.text for r in replies
    ]
    child = next(r.json() for r in replies if r.status_code == 201)
    assert all(
        child["steps"][sid]["job_id"] == n["job_id"]
        for sid, n in run["steps"].items()
    )
    run = drive(client, pid, child["id"])
    assert run["status"] == "completed", run["steps"]
    decision = get(client, root(pid) + "/runs/" + run["id"] + "/campaign")
    if decision["status"] == "next_round":
        child = post(
            client,
            root(pid) + "/runs/" + run["id"] + "/campaign/approve",
            {"plan_sha256": decision["proposal"]["plan_sha256"]},
            201,
        )
        run = drive(client, pid, child["id"])
        assert run["status"] == "completed", run["steps"]
        decision = get(client, root(pid) + "/runs/" + run["id"] + "/campaign")
    assert decision["status"] in (
        "sampled_tolerance_met",
        "budget_exhausted",
    ), decision
    assert (
        decision["proposal"] is None
        and 6 <= decision["total_planned_jobs"] <= 10
    )
    # Independently calculate each executed SAVI arm using the original physical
    # reflectance and the known native AOI pixel centers.
    r = red[4:60, 4:60].astype(np.float64)
    n = nir[4:60, 4:60].astype(np.float64)
    for step in run["plan"]["steps"]:
        opts = step["params"]
        soil = opts["soil_l"]
        expected = float(
            np.mean((1 + soil) * (n - r) / (n + r + soil) >= opts["threshold"])
        )
        assert run["steps"][step["id"]]["metrics"][
            "selected_fraction"
        ] == pytest.approx(expected)
    assert (
        get(client, root(pid) + "/runs/" + root_id + "/report") == root_report
    )


def test_research_native_optical_stack_api_and_ndvi(client, tmp_path):
    from imagery.store import image_file, list_images
    from imagery.harmonize import digest
    from imagery.research_optical_stack import _quality
    from imagery.remote_kernels import quality_mask

    for scheme, maximum in (
        ("binary", 1),
        ("sentinel_clear", 11),
        ("landsat_clear", 65535),
    ):
        values = np.r_[np.arange(maximum + 1, dtype=float), np.nan]
        np.testing.assert_array_equal(
            _quality(values, scheme), quality_mask(values, scheme) == 1
        )
    pid = project(client)
    ids = [
        raster(tmp_path, "stack-red", np.full((1, 64, 64), 0.2, np.float32)),
        raster(tmp_path, "stack-nir", np.full((1, 64, 64), 0.6, np.float32)),
    ]
    qa = np.ones((1, 64, 64), np.uint8)
    qa[:, 12:20, 12:20] = 0
    ids.append(raster(tmp_path, "stack-qa", qa))
    refs = [
        {"image_id": uid, "sha256": digest(image_file(uid)), "band": 1}
        for uid in ids
    ]
    body = {
        "bands": {"red": refs[0], "nir": refs[1]},
        "quality": refs[2],
        "quality_scheme": "binary",
        "acquisition_date": "2025-06-23",
        "minimum_valid_fraction": 0.9,
        "confirm_reflectance": True,
        "confirm_same_acquisition": True,
    }
    endpoint = root(pid) + "/data/optical-stack"
    before = list_images()["count"]
    assert client.post(endpoint, json=body).status_code == 403
    post(client, endpoint, {**body, "confirm_same_acquisition": False}, 422)
    post(
        client,
        endpoint,
        {**body, "quality": {**refs[2], "sha256": "0" * 64}},
        422,
    )
    post(client, endpoint, {**body, "quality": refs[0]}, 422)
    assert list_images()["count"] == before
    result = post(client, endpoint, body, 201)
    receipt = result["stack"]
    asset = result["asset"]
    assert (
        result["research_approval"] is False
        and receipt["research_approval"] is False
    )
    assert (
        receipt["valid_pixels"] == 4096 - 64
        and asset["sha256"] == receipt["output_sha256"]
    )
    assert json.loads(asset["provenance"]) == receipt
    assert all(
        digest(image_file(ref["image_id"])) == ref["sha256"] for ref in refs
    )
    assert get(client, root(pid) + "/runs") == {"runs": []}
    context = {
        "area": region(),
        "image_id": asset["id"],
        "optical_config": {
            "bands": receipt["band_roles"],
            "reflectance_confirmed": True,
            "qa_band": receipt["qa_band"],
            "qa_scheme": "binary",
        },
    }
    question = "Verify native calibrated vegetation index."
    prepared = post(
        client,
        root(pid) + "/design/assess",
        {
            "question": question,
            "context": context,
            "prepare": True,
            "plan": {
                "title": "Native optical NDVI",
                "steps": [
                    {
                        "id": "ndvi",
                        "tool": "optical_profile",
                        "params": {"index": "ndvi", "threshold": 0.3},
                    }
                ],
            },
        },
    )
    assert prepared["assessment"]["status"] == "ready_for_review", prepared
    proposal = prepared["proposal"]
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": proposal["plan"],
            "plan_sha256": proposal["plan_sha256"],
        },
        201,
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", done["steps"]
    metrics = done["steps"]["ndvi"]["metrics"]
    assert metrics["index_mean"] == pytest.approx(0.5)
    assert (
        metrics["valid_pixels"] == 3136 - 64
        and metrics["selected_fraction"] == 1.0
    )


def test_research_public_acquisition_assembly_and_ndvi(
    client, tmp_path, monkeypatch
):
    """Real TIFF bytes and kernels; only the external HTTP transport is simulated."""
    import httpx
    from rasterio.warp import transform_bounds
    from imagery import research_acquisition as acquisition
    from imagery.store import image_file, describe, list_images
    from imagery.harmonize import digest

    item = "S2A_17TKE_20250623_0_L2A"
    prefix = (
        "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/17/T/KE/2025/6/"
        + item
        + "/"
    )
    doc = {
        "type": "Feature",
        "id": item,
        "collection": "sentinel-2-l2a",
        "properties": {"datetime": "2025-06-23T15:00:00Z"},
        "assets": {},
    }
    raw = {}
    for role, code, res, data in [
        ("red", "B04", 10, np.full((16, 16), 3000, np.uint16)),
        ("nir", "B08", 10, np.full((16, 16), 7000, np.uint16)),
        (
            "scl",
            "SCL",
            20,
            np.tile(np.array([9, 9, 9, 4, 4, 4, 4, 4], np.uint8), (8, 1)),
        ),
    ]:
        p = tmp_path / (role + ".tif")
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            width=data.shape[1],
            height=data.shape[0],
            count=1,
            dtype=str(data.dtype),
            crs="EPSG:32617",
            transform=from_origin(500000, 4500000, res, res),
        ) as ds:
            ds.write(data, 1)
        href = prefix + code + ".tif"
        raw[href] = p.read_bytes()
        doc["assets"][role] = {"href": href}
        if role != "scl":
            doc["assets"][role]["raster:bands"] = [
                {"scale": 0.0001, "offset": -0.1}
            ]
    requests = []

    def handler(request):
        url = str(request.url)
        requests.append(url)
        content = (
            json.dumps(doc).encode()
            if url == acquisition.item_url(item)
            else raw[url]
        )
        return httpx.Response(200, stream=httpx.ByteStream(content))

    monkeypatch.setattr(
        acquisition,
        "client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(handler), follow_redirects=False
        ),
    )
    pid = project(client)
    base = root(pid) + "/data"
    assert (
        client.post(
            base + "/acquisition/resolve", json={"item": item, "role": "red"}
        ).status_code
        == 403
    )
    assert not requests
    sources = {}
    for role in ("red", "nir", "scl"):
        selection = {"item": item, "role": role}
        manifest = post(client, base + "/acquisition/resolve", selection)
        body = {
            **selection,
            "manifest_sha256": manifest["manifest_sha256"],
            "confirm_download": True,
        }
        if role == "red":
            post(
                client,
                base + "/acquisition/download",
                {**body, "manifest_sha256": "0" * 64},
                422,
            )
            assert list_images()["count"] == 0
        acquired = post(client, base + "/acquisition/download", body, 201)
        assert acquired["research_approval"] is False
        asset = acquired["asset"]
        assert digest(image_file(asset["id"])) == asset["sha256"]
        assert json.loads(describe(asset["id"])["provenance"])["item"] == item
        sources[role] = {
            "image_id": asset["id"],
            "sha256": asset["sha256"],
            "band": 1,
        }
    body = {
        "template_id": sources["red"]["image_id"],
        "template_sha256": sources["red"]["sha256"],
        "bbox": list(
            transform_bounds(
                "EPSG:32617", "EPSG:4326", 500021, 4499861, 500139, 4499979
            )
        ),
        "bindings": {
            r: {
                **sources[r],
                "encoding": "explicit",
                "scale": 0.0001,
                "offset": -0.1,
            }
            for r in ("red", "nir")
        },
        "qa": {**sources["scl"], "scheme": "sentinel_clear"},
        "acquisition_date": "2025-06-23",
        "minimum_valid_fraction": 0.4,
        "confirm_same_acquisition_and_calibration": True,
    }
    post(
        client,
        base + "/assemble",
        {**body, "acquisition_date": "2025-06-24"},
        422,
    )
    post(client, base + "/assemble", {**body, "template_sha256": "0" * 64}, 422)
    post(
        client,
        base + "/assemble",
        {
            **body,
            "bindings": {
                **body["bindings"],
                "red": {**body["bindings"]["red"], "offset": 0.0},
            },
        },
        422,
    )
    assert list_images()["count"] == 3 and get(client, root(pid) + "/runs") == {
        "runs": []
    }
    result = post(client, base + "/assemble", body, 201)
    assert result["research_approval"] is False and list_images()["count"] == 4
    assert result["asset"]["sha256"] == result["assembly"]["output_sha256"]
    assert result["assembly"]["common_valid_fraction"] < 1
    assert result["suggested_optical_config"]["reflectance_confirmed"] is False
    context = {
        "area": region(40, 40, 120, 120),
        "image_id": result["asset"]["id"],
        "optical_config": {
            **result["suggested_optical_config"],
            "reflectance_confirmed": True,
        },
    }
    question = (
        "Assess NDVI threshold sensitivity on the assembled calibrated scene."
    )
    prepared = post(
        client,
        root(pid) + "/experiments/prepare",
        {
            "family": "vegetation_threshold",
            "question": question,
            "context": context,
        },
    )
    assert prepared["assessment"]["status"] == "ready_for_review", prepared
    proposal = prepared["proposal"]
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": proposal["plan"],
            "plan_sha256": proposal["plan_sha256"],
        },
        201,
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", done["steps"]
    for node in done["steps"].values():
        assert node["metrics"]["index_mean"] == pytest.approx(0.5)
        assert node["metrics"]["selected_fraction"] == 1.0
        assert 0 < node["metrics"]["valid_pixels"] < 64


def test_illustrated_terrain_report_real_native_evidence(
    client, monkeypatch, tmp_path
):
    import hashlib
    import io
    import zipfile
    from intelligence.research_figures import REGISTRY

    pid = project(client)
    yy, xx = np.indices((64, 64))
    dem = (100 + 0.25 * xx + 0.1 * yy + 0.002 * xx * yy).astype(np.float32)[
        None
    ]
    context = {
        "area": region(),
        "dem_id": raster(tmp_path, "figure-dem", dem),
        "dem_meters_confirmed": True,
    }
    proposed = {
        "title": "Illustrated native terrain",
        "steps": [
            {"id": "morph", "tool": "terrain_morphology"},
            {"id": "scales", "tool": "terrain_multiscale"},
        ],
        "figures": [
            {
                "kind": kind,
                "source_step": "morph"
                if value[0] == "terrain_morphology"
                else "scales",
            }
            for kind, value in REGISTRY.items()
            if kind
            in (
                "elevation_map",
                "slope_map",
                "elevation_distribution",
                "slope_distribution",
                "aspect_rose",
                "multiscale_comparison",
            )
        ],
    }

    class Provider:
        settings = SimpleNamespace(
            llm_provider="ollama", llm_model="test-structured-fixture"
        )

        async def complete_json(self, system, message):
            assert "figure_registry" in message
            if (
                json.loads(message).get("task")
                == "extract_scientific_requirements"
            ):
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {
                                "tool": "terrain_morphology",
                                "quote": "scientific terrain figures",
                            },
                            {
                                "tool": "terrain_multiscale",
                                "quote": "scientific terrain figures",
                            },
                        ],
                        "required_figures": [
                            f["kind"] for f in proposed["figures"]
                        ],
                    },
                }
            return proposed

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda model: Provider()
    )
    question = "Make six scientific terrain figures and a Markdown report."
    draft = post(
        client,
        root(pid) + "/plan",
        {"question": question, "context": context, "model_id": "fixture"},
    )
    assert len(draft["plan"]["figures"]) == 6
    original = {
        "question": question,
        "context": context,
        "plan": draft["plan"],
        "plan_sha256": draft["plan_sha256"],
    }
    changed = {
        **original,
        "plan": {**draft["plan"], "figures": draft["plan"]["figures"][:-1]},
    }
    assert (
        client.post(
            root(pid) + "/runs", json=changed, headers=TOKEN
        ).status_code
        == 422
    )
    run = post(client, root(pid) + "/runs", original, 201)
    result = drive(client, pid, run["id"])
    assert result["status"] == "completed", result["steps"]
    url = root(pid) + "/runs/" + run["id"] + "/report?format=zip"
    response = client.get(url, headers=TOKEN)
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        report = z.read("report.md").decode()
        receipts = json.loads(z.read("figures/receipts.json"))
        manifest = json.loads(z.read("manifest.json"))
        assert len(receipts) == 6
        for receipt in receipts:
            assert receipt["png"] in report
            assert z.read(receipt["png"]).startswith(b"\x89PNG\r\n\x1a\n")
            assert b"<svg" in z.read(receipt["svg"])
        for name, digest in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        for item in (
            "Abstract",
            "Methodology",
            "Discussion",
            "Limitations",
            "Conclusion",
        ):
            assert "## " + item in report
        by_kind = {r["kind"]: r for r in receipts}
        assert (
            sum(by_kind["elevation_distribution"]["data"]["counts"])
            == by_kind["elevation_map"]["data"]["valid_pixels"]
        )
        assert (
            sum(by_kind["slope_distribution"]["data"]["counts"])
            == by_kind["slope_map"]["data"]["valid_pixels"]
        )
        from intelligence.research_figure_style import PROFILE

        for receipt in receipts:
            assert receipt["render_quality"]["profile"] == PROFILE
        slope = by_kind["slope_map"]["data"]
        assert sum(slope["slope_classes"]["counts"]) == slope["valid_pixels"]
        assert sum(slope["slope_classes"]["percent"]) == pytest.approx(100.0)
        assert slope["cartography"]["north"] == "grid_north"
        original_report = z.read("report.json")
        original_evidence = {
            name: z.read(name)
            for name in z.namelist()
            if name.startswith("evidence/")
        }
    from tooling.republish_research import republish

    updated, document, new_receipts = republish(response.content)
    with zipfile.ZipFile(io.BytesIO(updated)) as regenerated:
        assert regenerated.read("report.json") == original_report
        assert all(
            regenerated.read(name) == data
            for name, data in original_evidence.items()
        )
        assert len(new_receipts) == 6
        assert (
            document["report_sha256"]
            == json.loads(original_report)["report_sha256"]
        )
    damaged = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(response.content)) as source,
        zipfile.ZipFile(damaged, "w") as target,
    ):
        for name in source.namelist():
            target.writestr(
                name,
                b"tampered" if name == "report.json" else source.read(name),
            )
    with pytest.raises(ValueError, match="checksum"):
        republish(damaged.getvalue())


@pytest.mark.parametrize(
    "figure",
    [
        {"kind": "shell", "source_step": "morph"},
        {"kind": "slope_map", "source_step": "missing"},
        {"kind": "multiscale_comparison", "source_step": "morph"},
    ],
)
def test_reject_unregistered_or_wrong_figure_dependency(figure):
    with pytest.raises(ValueError):
        Plan.model_validate(
            {
                "title": "invalid",
                "steps": [{"id": "morph", "tool": "terrain_morphology"}],
                "figures": [figure],
            }
        )


def test_empty_figure_plan_preserves_legacy_serialization():
    plan = Plan.model_validate(
        {"title": "legacy", "steps": [{"id": "area", "tool": "measure"}]}
    )
    assert "figures" not in plan.model_dump(mode="json")


def test_every_scientific_tool_has_registered_figure_contract():
    from intelligence.research_plan import TOOLS
    from intelligence.research_figure_catalog import DEFAULTS, REGISTRY, resolved_specs

    assert set(DEFAULTS) == set(TOOLS)
    for tool, kinds in DEFAULTS.items():
        assert kinds and all(REGISTRY[k][0] == tool for k in kinds)
    plan = Plan.model_validate(
        {
            "title": "Full vector report",
            "steps": [{"id": "area", "tool": "measure"}],
            "figure_policy": "all_steps",
        }
    )
    assert resolved_specs(plan.model_dump(mode="json")) == [
        {"kind": "study_area_map", "source_step": "area"}
    ]


def test_full_vector_report_uses_actual_selected_geometries(client):
    import io, zipfile

    pid = project(client)
    add_feature(client, pid, region(12, 12, 20, 20), "Inside")
    context = {"area": region()}
    question = "Measure and plot selected features."
    plan = {
        "title": "Full vector report",
        "figure_policy": "all_steps",
        "steps": [
            {"id": "area", "tool": "measure"},
            {"id": "select", "tool": "spatial_select"},
            {
                "id": "stats",
                "tool": "spatial_statistics",
                "depends_on": ["select"],
                "params": {"source_step": "select"},
            },
        ],
    }
    draft = post(
        client,
        root(pid) + "/design/assess",
        {
            "question": question,
            "context": context,
            "plan": plan,
            "prepare": True,
        },
    )["proposal"]
    assert draft
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": draft["plan"],
            "plan_sha256": draft["plan_sha256"],
        },
        201,
    )
    assert drive(client, pid, run["id"])["status"] == "completed"
    response = client.get(
        root(pid) + "/runs/" + run["id"] + "/report?format=zip", headers=TOKEN
    )
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        receipts = json.loads(z.read("figures/receipts.json"))
        rows = {r["kind"]: r for r in receipts}
        assert set(rows) == {
            "study_area_map",
            "selected_features_map",
            "spatial_feature_types",
        }
        assert rows["selected_features_map"]["data"]["feature_count"] == 1
        assert rows["spatial_feature_types"]["data"]["values"] == [1]


def test_all_steps_figures_preserve_approved_conditional_omissions():
    from intelligence.research_figures import render

    document = {
        "plan": {
            "figure_policy": "all_steps",
            "steps": [{"id": "a", "tool": "measure"}],
        },
        "status": "completed",
        "complete": True,
        "sections": [
            {
                "step": "a",
                "tool": "measure",
                "status": "not_applicable",
                "reason": "Condition false.",
            }
        ],
    }
    files, receipts = render(document, {})
    assert not files and receipts[0]["status"] == "not_applicable"


def test_illustrated_publication_is_persistent_and_authenticated(client):
    import hashlib, io, zipfile
    from storage.database import _connect

    pid = project(client)
    context = {"area": region()}
    question = "Map the approved AOI and publish a complete report."
    plan = {
        "title": "Published AOI",
        "figure_policy": "all_steps",
        "steps": [{"id": "area", "tool": "measure"}],
    }
    draft = post(
        client,
        root(pid) + "/design/assess",
        {
            "question": question,
            "context": context,
            "plan": plan,
            "prepare": True,
        },
    )["proposal"]
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": context,
            "plan": draft["plan"],
            "plan_sha256": draft["plan_sha256"],
        },
        201,
    )
    assert drive(client, pid, run["id"])["status"] == "completed"
    base = root(pid) + "/runs/" + run["id"]
    receipt = get(client, base + "/publication")
    assert receipt["status"] == "ready" and len(receipt["figures"]) == 1
    figure = receipt["figures"][0]
    png = client.get(base + "/" + figure["png"], headers=TOKEN)
    assert png.status_code == 200 and png.content.startswith(b"\x89PNG")
    assert client.get(base + "/" + figure["png"]).status_code == 403
    assert client.get(base + "/publication").status_code == 403
    archive = client.get(base + "/report?format=zip", headers=TOKEN)
    assert (
        archive.status_code == 200
        and hashlib.sha256(archive.content).hexdigest()
        == receipt["bundle_sha256"]
    )
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        assert (
            z.read("report.md")
            == client.get(
                base + "/report?format=markdown", headers=TOKEN
            ).content
        )
    with _connect() as c:
        c.execute(
            "UPDATE research_publications SET bundle_sha256=? WHERE run_id=?",
            ("0" * 64, run["id"]),
        )
    assert (
        client.get(base + "/report?format=zip", headers=TOKEN).status_code
        == 422
    )


def test_additional_native_raster_publication_contracts(client, tmp_path):
    pid = project(client)
    yy, xx = np.indices((64, 64))
    rng = np.random.default_rng(318)

    def execute(tool, stack, mode="multiband", params=None, **config):
        ctx = {
            "area": region(4, 4, 12, 12),
            "image_id": raster(
                tmp_path, tool, np.asarray(stack, dtype=np.float32)
            ),
            "raster_config": {
                "mode": mode,
                "bands": list(range(1, len(stack) + 1)),
                "unit": "m",
                "semantics_confirmed": True,
                **config,
            },
        }
        run = _revision_root(
            client,
            pid,
            ctx,
            [{"id": "analysis", "tool": tool, "params": params or {}}],
        )
        done = drive(client, pid, run["id"])
        assert done["status"] == "completed", json.dumps(
            done["steps"], indent=2
        )
        return done["steps"]["analysis"]["metrics"]

    stack = np.stack(
        [
            np.full(xx.shape, x, dtype=float)
            for x in (0.8, 0.8, 0.4, 0.8, 0.8, 0.8)
        ]
    )
    assert execute(
        "hyperspectral_absorption",
        stack,
        wavelengths_nm=[400.0, 450.0, 500.0, 550.0, 600.0, 650.0],
        unit="reflectance",
    )["absorption_mean"] == pytest.approx(0.5, abs=1e-6)
    obs = np.full(xx.shape, np.nan)
    obs[5, 5] = obs[5, 10] = obs[10, 5] = obs[10, 10] = 7.0
    assert execute(
        "raster_kriging",
        np.stack([np.ones(xx.shape), obs]),
        params={"range_m": 3.0, "sill": 1.0, "nugget_ratio": 0.05},
    )["prediction_mean"] == pytest.approx(7.0)
    assert (
        execute(
            "distributed_runoff",
            np.stack([np.full(xx.shape, 100.0), np.full(xx.shape, 80.0)]),
            unit="rainfall mm and curve number",
        )["runoff_volume_m3"]
        > 0
    )
    assert (
        execute(
            "raster_association",
            np.stack([xx + yy, 2 * xx + yy]),
            mode="continuous",
        )["pearson_r"]
        > 0
    )
    assert (
        execute(
            "spatial_error_model",
            np.stack([2 * xx + rng.normal(size=xx.shape), xx]),
        )["rmse"]
        > 0
    )
    assert (
        execute(
            "raster_local_hotspots",
            np.stack([xx + yy]),
            mode="continuous",
            params={"permutations": 19},
        )["tested_pixels"]
        > 0
    )
    stack = np.stack(
        [xx + 0.3 * t + rng.normal(0, 0.1, xx.shape) for t in range(12)]
    )
    assert (
        execute(
            "raster_temporal_inference",
            stack,
            mode="timeseries",
            times_days=list(range(12)),
            params={"permutations": 19, "block_length": 3},
        )["tested_pixels"]
        > 0
    )


def test_covariance_change_actual_cloud_publication_contract(client):
    pid = project(client)
    points = np.asarray(
        [
            [500000.0 + x, 4500000.0 - y, 10.0 + 0.02 * x]
            for x in range(8, 16)
            for y in range(8, 16)
        ]
    )

    def put(pts):
        raw = "x,y,z\n" + "".join(
            ",".join(str(v) for v in row) + "\n" for row in pts
        )
        response = client.post(
            root(pid) + "/clouds?epsg=32617&vertical_datum=NAVD88",
            files={"cloud": ("cloud.csv", raw.encode(), "text/csv")},
            headers=TOKEN,
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    ctx = {
        "area": region(),
        "cloud_id": put(points + np.array([0.0, 0.0, 0.2])),
        "reference_cloud_id": put(points),
    }
    params = {
        "cell_size_m": 2.0,
        "neighbors": 16,
        "radius_m": 3.0,
        "half_depth_m": 3.0,
        "horizontal_sigma_m": 0.05,
        "vertical_sigma_m": 0.05,
        "registration_sigma_m": 0.05,
        "minimum_neighbors": 3,
    }
    run = _revision_root(
        client,
        pid,
        ctx,
        [
            {
                "id": "covariance",
                "tool": "lidar_covariance_change",
                "params": params,
            }
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    assert done["steps"]["covariance"]["metrics"]["tested_cores"] > 0


@pytest.mark.parametrize("bins", [30, 40])
@pytest.mark.parametrize(
    "values",
    [
        [0.0] * 20,
        [45.0, np.nextafter(45.0, np.inf)] * 10,
        [
            45.0,
            np.nextafter(45.0, np.inf),
            np.nextafter(np.nextafter(45.0, np.inf), np.inf),
        ]
        * 8,
        [-3.0, 0.0, 9.0],
        [0.0, np.nextafter(0.0, 1.0)],
        [np.finfo(float).max] * 2,
        [-np.finfo(float).max, np.finfo(float).max],
    ],
)
def test_scientific_histogram_preserves_population_at_float_limits(
    values, bins
):
    from intelligence.research_figure_renderers import stable_histogram

    counts, edges = stable_histogram(values, bins)
    assert 1 <= len(counts) <= bins
    assert len(edges) == len(counts) + 1
    assert np.isfinite(edges).all()
    assert np.all(edges[1:] > edges[:-1])
    assert edges[0] <= min(values) and edges[-1] >= max(values)
    assert counts.sum() == len(values)
    # Independently count membership, including the rightmost endpoint.
    expected = [
        sum(
            left <= v and (v < right or (j == len(counts) - 1 and v == right))
            for v in values
        )
        for j, (left, right) in enumerate(zip(edges[:-1], edges[1:]))
    ]
    assert counts.tolist() == expected


def test_uncertainty_renderer_near_constant_realizations():
    from matplotlib.figure import Figure
    from intelligence.research_figures import _save
    from intelligence.research_figure_catalog import RECIPES
    from intelligence.research_figure_renderers import render_recipe

    values = [45.0, np.nextafter(45.0, np.inf)] * 12
    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    data, caption = render_recipe(
        ax,
        fig,
        RECIPES["terrain_slope_uncertainty"],
        {},
        {"realizations": values},
        {},
    )
    assert data["population"] == len(values)
    assert sum(data["counts"]) == len(values)
    assert data["actual_bins"] == 1
    png, svg = _save(fig)
    assert (
        png.startswith(bytes([137, 80, 78, 71, 13, 10, 26, 10]))
        and b"<svg" in svg
    )


def test_live_planner_repairs_missing_scientific_requirement_before_approval(
    client, monkeypatch, tmp_path
):
    pid = project(client)
    dem = raster(
        tmp_path,
        "coverage-dem",
        np.arange(4096, dtype=np.float32).reshape(1, 64, 64),
    )
    context = {"area": region(), "dem_id": dem, "dem_meters_confirmed": True}
    question = "Calculate elevation statistics and terrain morphology. Produce a comprehensive illustrated report."
    calls = []
    contract = {
        "steps": [
            {"tool": "terrain_summary", "quote": "elevation statistics"},
            {"tool": "terrain_morphology", "quote": "terrain morphology"},
        ],
        "figure_policy": "all_steps",
    }
    first = {
        "title": "Incomplete",
        "steps": [{"id": "morph", "tool": "terrain_morphology"}],
        "figure_policy": "all_steps",
    }
    second = {
        "title": "Complete",
        "steps": [
            *first["steps"],
            {"id": "summary", "tool": "terrain_summary"},
        ],
        "figure_policy": "all_steps",
    }

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if data.get("task") == "extract_scientific_requirements":
                assert "plan" not in data and "available" not in data
                return {"status": "supported", "requirements": contract}
            if len(calls) == 2:
                return first
            assert data["validation_issues"][0]["type"] == "missing_requirement"
            assert (
                data["validation_issues"][0]["required"]["tool"]
                == "terrain_summary"
            )
            assert (
                data["original_request"]["requirements"]["steps"][0]["tool"]
                == "terrain_summary"
            )
            return second

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    proposal = post(
        client,
        root(pid) + "/plan",
        {"question": question, "context": context, "model_id": "fixture"},
    )
    assert len(calls) == 3 and not proposal["planner"]["schema_repaired"]
    assert proposal["planner"]["intent_coverage"]["coverage_repaired"]
    assert proposal["planner"]["intent_coverage"]["required_steps"] == 2
    assert (
        proposal["plan"]["intent_requirements"]["figure_policy"] == "all_steps"
    )
    assert get(client, root(pid) + "/runs") == {"runs": []}
    assert client.get("/projects/" + pid + "/jobs").json()["jobs"] == []
    tampered = {**proposal["plan"], "steps": first["steps"]}
    body = {
        "question": question,
        "context": context,
        "plan": tampered,
        "plan_sha256": proposal["plan_sha256"],
    }
    assert (
        client.post(root(pid) + "/runs", json=body, headers=TOKEN).status_code
        == 422
    )
    # Removing the contract does not preserve the approval seal either.
    altered = {
        k: v for k, v in proposal["plan"].items() if k != "intent_requirements"
    }
    assert (
        client.post(
            root(pid) + "/runs", json={**body, "plan": altered}, headers=TOKEN
        ).status_code
        == 422
    )
    run = post(
        client, root(pid) + "/runs", {**body, "plan": proposal["plan"]}, 201
    )
    assert (
        run["plan"]["intent_requirements"]
        == proposal["plan"]["intent_requirements"]
    )


def test_planner_rejects_persistent_coverage_failure_without_jobs(
    client, monkeypatch
):
    pid = project(client)
    calls = []

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            calls.append(json.loads(prompt))
            return {
                "title": "Incomplete",
                "steps": [{"id": "area", "tool": "measure"}],
            }

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    body = {
        "question": "Measure area and select features.",
        "context": {"area": region()},
        "requirements": {
            "steps": [{"tool": "measure"}, {"tool": "spatial_select"}]
        },
    }
    response = client.post(root(pid) + "/plan", json=body, headers=TOKEN)
    assert (
        response.status_code == 422
        and "spatial_select" in response.json()["detail"]
    )
    assert len(calls) == 2
    assert get(client, root(pid) + "/runs") == {"runs": []}
    assert client.get("/projects/" + pid + "/jobs").json()["jobs"] == []


def test_requirement_contract_distinct_variants_parameters_edges_gates_and_figures():
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_requirements import coverage_issues

    plan = Plan.model_validate(
        {
            "title": "Contract",
            "steps": [
                {"id": "area", "tool": "measure"},
                {
                    "id": "select",
                    "tool": "spatial_select",
                    "depends_on": ["area"],
                    "params": {"limit": 20},
                },
                {
                    "id": "stats",
                    "tool": "spatial_statistics",
                    "depends_on": ["select"],
                    "params": {"source_step": "select"},
                },
                {
                    "id": "qa",
                    "tool": "topology_qa",
                    "depends_on": ["area"],
                    "when": {
                        "source_step": "area",
                        "metric": "area_m2",
                        "operator": "gt",
                        "threshold": 100.0,
                    },
                },
            ],
        }
    )
    contract = ResearchRequirements.model_validate(
        {
            "steps": [
                {
                    "tool": "spatial_select",
                    "params": {"limit": 20},
                    "depends_on_tools": ["measure"],
                },
                {"tool": "spatial_select", "params": {"limit": 30}},
                {"tool": "spatial_statistics", "depends_on_tools": ["measure"]},
                {"tool": "topology_qa", "unconditional": True},
            ],
            "figure_policy": "all_steps",
            "required_figures": ["study_area_map"],
            "forbidden_tools": ["measure"],
        }
    )
    issues = coverage_issues(plan, contract)
    assert [
        i["requirement"] for i in issues if i["type"] == "missing_requirement"
    ] == [1, 2, 3]
    assert {i["type"] for i in issues} == {
        "missing_requirement",
        "forbidden_tools",
        "figure_policy",
        "missing_figures",
    }
    # A distinct variant requirement cannot be fulfilled by the same node.
    twice = ResearchRequirements.model_validate(
        {"steps": [{"tool": "spatial_select"}, {"tool": "spatial_select"}]}
    )
    assert len(coverage_issues(plan, twice)) == 1
    gated = ResearchRequirements.model_validate(
        {
            "steps": [
                {
                    "tool": "topology_qa",
                    "gate": {
                        "source_tool": "measure",
                        "metric": "area_m2",
                        "operator": "gt",
                        "threshold": 100.0,
                    },
                }
            ]
        }
    )
    assert coverage_issues(plan, gated) == []


def test_requirement_extraction_rejects_ungrounded_quote(client, monkeypatch):
    pid = project(client)
    calls = []

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            calls.append(json.loads(prompt))
            return {
                "status": "supported",
                "requirements": {
                    "steps": [{"tool": "measure", "quote": "Invented request"}]
                },
            }

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    response = client.post(
        root(pid) + "/plan",
        json={"question": "Measure area.", "context": {"area": region()}},
        headers=TOKEN,
    )
    assert (
        response.status_code == 422
        and "not grounded" in response.json()["detail"]
    )
    assert len(calls) == 1 and get(client, root(pid) + "/runs") == {"runs": []}


def test_design_repairs_semantic_coverage_before_prepare(client, monkeypatch):
    pid = project(client)
    calls = []
    question = "Measure area and select saved features."

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if data.get("task") == "extract_scientific_requirements":
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {"tool": "measure", "quote": "Measure area"},
                            {
                                "tool": "spatial_select",
                                "quote": "select saved features",
                            },
                        ]
                    },
                }
            steps = [{"id": "area", "tool": "measure"}]
            if len(calls) == 3:
                assert (
                    data["validation_issues"][0]["type"]
                    == "missing_requirement"
                )
                steps.append({"id": "select", "tool": "spatial_select"})
            return {
                "status": "designed",
                "plan": {"title": "Design", "steps": steps},
            }

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    response = post(
        client,
        root(pid) + "/design",
        {"question": question, "context": {"area": region()}},
    )
    assert (
        response["planner"]["intent_coverage"]["coverage_repaired"]
        and len(calls) == 3
    )
    assert response["proposal"] is None and not response["execution_authorized"]


def test_requirement_gate_cannot_hide_required_descendant():
    from intelligence.research_plan import ResearchRequirements
    from intelligence.research_requirements import coverage_issues

    plan = Plan.model_validate(
        {
            "title": "Gated ancestors",
            "steps": [
                {"id": "area", "tool": "measure"},
                {
                    "id": "select",
                    "tool": "spatial_select",
                    "depends_on": ["area"],
                    "when": {
                        "source_step": "area",
                        "metric": "area_m2",
                        "operator": "gt",
                        "threshold": 100.0,
                    },
                },
                {
                    "id": "stats",
                    "tool": "spatial_statistics",
                    "depends_on": ["select"],
                    "params": {"source_step": "select"},
                },
            ],
        }
    )
    requirements = ResearchRequirements.model_validate(
        {"steps": [{"tool": "spatial_statistics", "unconditional": True}]}
    )
    assert (
        coverage_issues(plan, requirements)[0]["type"] == "missing_requirement"
    )


def test_explicit_tool_declaration_is_not_a_keyword_match():
    from intelligence.research_requirements import declared_tools, verify_declared_tools
    from intelligence.research_plan import ResearchRequirements

    assert declared_tools("Do not run terrain_summary.") == set()
    assert declared_tools(
        "Required tools: terrain_summary, terrain_morphology."
    ) == {"terrain_summary", "terrain_morphology"}
    with pytest.raises(ValueError, match="Unregistered tool"):
        declared_tools("Required tools: execute_shell.")
    contract = ResearchRequirements.model_validate(
        {"steps": [{"tool": "terrain_morphology"}]}
    )
    with pytest.raises(ValueError, match="terrain_summary"):
        verify_declared_tools(
            contract, "Required tools: terrain_summary, terrain_morphology."
        )


def test_planner_rejects_incomplete_explicit_intent_extraction(
    client, monkeypatch
):
    pid = project(client)
    calls = []

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            assert data["explicit_required_tools"] == [
                "measure",
                "spatial_select",
            ]
            return {
                "status": "supported",
                "requirements": {
                    "steps": [{"tool": "measure", "quote": "measure"}]
                },
            }

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    response = client.post(
        root(pid) + "/plan",
        json={
            "question": "Required tools: measure, spatial_select.",
            "context": {"area": region()},
        },
        headers=TOKEN,
    )
    assert (
        response.status_code == 422
        and "spatial_select" in response.json()["detail"]
    )
    assert len(calls) == 1 and get(client, root(pid) + "/runs") == {"runs": []}


@pytest.mark.parametrize(
    "failure_stage",
    [
        None,
        "requirements",
        "plan generation",
        "plan repair",
        "requirements length",
        "plan length",
    ],
)
def test_exact_tool_scope_and_deadline_at_plan_endpoint(
    client, monkeypatch, failure_stage
):
    from intelligence.llm import research_response_schema, research_output_limit, research_request_timeout, ModelLengthError

    question = "Inspect the site. Required exact tool multiset: measure, measure. Measure it twice."
    stages = []
    deadlines = []

    class Provider:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="scope")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            stage = "requirements" if "task" in data else "plan generation"
            if "original_request" in data:
                stage = "plan repair"
                data = data["original_request"]
            stages.append(stage)
            remaining = research_request_timeout.get()
            assert 0 < remaining <= (300 if stage == "requirements" else 600)
            assert research_output_limit.get() == (
                4096 if stage == "requirements" else 16384
            )
            deadlines.append(time.monotonic() + remaining)
            if stage == "plan repair":
                assert deadlines[-1] == pytest.approx(
                    deadlines[-2], abs=0.05, rel=0
                )
            if (
                stage == "requirements"
                and failure_stage == "requirements length"
            ) or (
                stage == "plan generation" and failure_stage == "plan length"
            ):
                raise ModelLengthError(
                    "Model response was truncated at a length limit."
                )
            assert [row["name"] for row in data["tools"]] == ["measure"]
            assert all(
                entry["source_tool"] == "measure"
                for entry in data["figure_registry"].values()
            )
            node = (
                "ScientificRequirement" if stage == "requirements" else "Step"
            )
            variants = research_response_schema.get()["$defs"][node]["anyOf"]
            assert [v["properties"]["tool"]["const"] for v in variants] == [
                "measure"
            ]
            if stage == failure_stage:
                raise TimeoutError()
            if stage == "requirements":
                assert data["exact_tool_multiset"] == ["measure", "measure"]
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {"tool": "measure", "quote": "Measure it twice"}
                        ]
                        * 2
                    },
                }
            if failure_stage == "plan repair":
                return {
                    "title": "Incomplete",
                    "steps": [{"id": "first", "tool": "measure"}],
                }
            return {
                "title": "Two measurements",
                "steps": [
                    {"id": "first", "tool": "measure"},
                    {"id": "second", "tool": "measure"},
                ],
            }

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    pid = project(client)
    length_failure = failure_stage in ("requirements length", "plan length")
    code = 502 if length_failure else (504 if failure_stage else 200)
    result = post(
        client,
        root(pid) + "/plan",
        {"question": question, "context": {"area": region()}},
        code,
    )
    if length_failure:
        assert "length limit during " + stages[-1] in result["detail"]
        assert len(stages) == (
            1 if failure_stage == "requirements length" else 2
        )
    elif failure_stage:
        assert (
            failure_stage in result["detail"]
            and stages.count(failure_stage) == 1
        )
    else:
        assert result["status"] == "requires_approval"
        assert [s["tool"] for s in result["plan"]["steps"]] == [
            "measure",
            "measure",
        ]
    assert get(client, root(pid) + "/runs") == {"runs": []}


def test_exact_tool_declaration_preserves_multiplicity_and_open_scope():
    from intelligence.research_requirements import exact_tool_multiset, verify_declared_tools, CoverageError
    from intelligence.research_plan import ResearchRequirements

    assert exact_tool_multiset("Required tools: measure.") is None
    assert (
        exact_tool_multiset("Do not use Required exact tool multiset: measure.")
        is None
    )
    question = "Required exact tool multiset: measure, measure."
    with pytest.raises(CoverageError, match="counts"):
        verify_declared_tools(
            ResearchRequirements(steps=[{"tool": "measure"}]), question
        )


def test_spatial_extensions_approved_workers(client, tmp_path):
    pid = project(client)
    yy, xx = np.indices((64, 64), dtype=float)
    z = 100.0 + 0.25 * xx + 0.1 * yy + 0.001 * xx * yy
    dem = raster(tmp_path, "surface-horizon", z.astype(np.float32)[None])
    ctx = {
        "area": region(),
        "dem_id": dem,
        "dem_meters_confirmed": True,
        "memory_mb": 128,
    }
    run = _revision_root(
        client,
        pid,
        ctx,
        [
            {"id": "surface", "tool": "terrain_surface_geometry"},
            {
                "id": "horizon",
                "tool": "terrain_horizon",
                "params": {"radius_cells": 2},
            },
        ],
    )
    done = drive(client, pid, run["id"])
    assert done["status"] == "completed", json.dumps(done["steps"], indent=2)
    assert done["steps"]["surface"]["metrics"]["surface_to_plan_ratio"] > 1
    assert 0 < done["steps"]["horizon"]["metrics"]["mean_sky_view_fraction"] < 1
    for tool, stack, mode, params, extra in (
        ("raster_variogram", z[None], "continuous", {"max_lag": 3}, {}),
        (
            "raster_temporal_persistence",
            np.stack([xx - 10, xx - 5, xx - 12, xx - 4]),
            "timeseries",
            {"threshold": 0.0},
            {"times_days": [0.0, 5.0, 12.0, 30.0]},
        ),
    ):
        ctx = {
            "area": region(),
            "image_id": raster(tmp_path, tool, stack.astype(np.float32)),
            "raster_config": {
                "mode": mode,
                "bands": list(range(1, len(stack) + 1)),
                "unit": "m",
                "semantics_confirmed": True,
                **extra,
            },
        }
        run = _revision_root(
            client,
            pid,
            ctx,
            [{"id": "analysis", "tool": tool, "params": params}],
        )
        done = drive(client, pid, run["id"])
        assert done["status"] == "completed", json.dumps(
            done["steps"], indent=2
        )
        assert (
            done["steps"]["analysis"]["metrics"][
                "total_pairs"
                if tool == "raster_variogram"
                else "total_state_transitions"
            ]
            > 0
        )


def test_full_figure_library_project_access_and_supplement(client):
    import hashlib, io, zipfile

    pid = project(client)
    library = root(pid) + "/figure-library"
    assert client.get(library).status_code == 403
    listing = get(client, library + "?limit=1000")
    assert (
        listing["registered"]
        == listing["eligible"]
        == listing["matched"]
        == 968
    )
    assert len({row["kind"] for row in listing["items"]}) == 968
    ctx = {"area": region()}
    question = "Measure the study boundary."
    plan = {
        "title": "Measure the study boundary",
        "steps": [{"id": "area", "tool": "measure"}],
    }
    draft = post(
        client,
        root(pid) + "/design/assess",
        {"question": question, "context": ctx, "plan": plan, "prepare": True},
    )["proposal"]
    run = post(
        client,
        root(pid) + "/runs",
        {
            "question": question,
            "context": ctx,
            "plan": draft["plan"],
            "plan_sha256": draft["plan_sha256"],
        },
        201,
    )
    assert drive(client, pid, run["id"])["status"] == "completed"
    base = root(pid) + "/runs/" + run["id"]
    before = get(client, base + "/report")
    route = base + "/figure-library/area/native_aoi_geometry"
    assert client.get(route).status_code == 403
    response = client.get(route + "?format=zip", headers=TOKEN)
    assert response.status_code == 200, response.text[:500]
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        receipt = json.loads(z.read("receipt.json"))
        manifest = json.loads(z.read("manifest.json"))
        assert (
            receipt["source_output_sha256"]
            == response.headers["X-GeoFathom-Source-SHA256"]
        )
        assert receipt["parent_report_sha256"] == before["report_sha256"]
        assert all(
            hashlib.sha256(z.read(n)).hexdigest() == v
            for n, v in manifest.items()
        )
    for variant, mime, ext in (
        ("transparent_png", "image/png", "-transparent.png"),
        ("transparent_svg", "image/svg+xml", "-transparent.svg"),
    ):
        response = client.get(route + "?format=" + variant, headers=TOKEN)
        assert response.status_code == 200, response.text[:500]
        assert response.headers["content-type"].startswith(mime)
        assert ext in response.headers["content-disposition"]
    assert get(client, base + "/report") == before
    assert (
        client.get(
            base + "/figure-library/area/sar_coherence_map", headers=TOKEN
        ).status_code
        == 422
    )


@pytest.mark.parametrize("mode", ["auto", "model_generated"])
def test_explicit_protocol_api_keeps_compiler_modes_separate(
    client, monkeypatch, mode
):
    from tooling.research_live_replay import question_for
    from intelligence.research_declared_protocol import require_exact_graph

    original = Plan.model_validate(
        {
            "title": "Measure",
            "steps": [{"id": "area", "tool": "measure"}],
            "figure_policy": "professional",
        }
    )
    q = question_for(
        {
            "request": {
                "question": "Measure the area.",
                "plan": original.model_dump(mode="json"),
            }
        },
        0,
    )
    calls = []

    class Provider:
        settings = SimpleNamespace(llm_provider="fixture", llm_model="scope")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if mode == "auto":
                assert "declared_steps" in data
                return {"title": "Explicit area calculation"}
            if len(calls) == 1:
                assert (
                    data["plan_schema"]["$defs"]["Step"]["properties"]["when"][
                        "type"
                    ]
                    == "null"
                )
                return {
                    "title": "Invalid",
                    "steps": [
                        {
                            "id": "area",
                            "tool": "measure",
                            "when": {
                                "source_step": "area",
                                "metric": "area_m2",
                                "operator": "gt",
                                "threshold": 0.0,
                            },
                        }
                    ],
                    "figure_policy": "professional",
                }
            assert "Conditional gate" in data["validation_issues"][0]["message"]
            return {
                "title": "Generated area calculation",
                "steps": [{"id": "area", "tool": "measure"}],
                "figure_policy": "professional",
            }

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    pid = project(client)
    draft = post(
        client,
        root(pid) + "/plan",
        {"question": q, "context": {"area": region()}, "planning_mode": mode},
    )
    assert draft["planner"]["compilation_mode"] == (
        "explicit_protocol" if mode == "auto" else "model_generated_dag"
    )
    assert (
        draft["planner"]["autonomous_planning"] is False
    )  # fully declared protocol, not blind planning
    require_exact_graph(Plan.model_validate(draft["plan"]), original)
    assert len(calls) == (1 if mode == "auto" else 2)
    assert get(client, root(pid) + "/runs") == {"runs": []}
    approved = post(
        client,
        root(pid) + "/runs",
        {
            "question": q,
            "context": {"area": region()},
            "plan": draft["plan"],
            "plan_sha256": draft["plan_sha256"],
        },
        201,
    )
    assert drive(client, pid, approved["id"])["status"] == "completed"


def test_live_explicit_protocol_recovers_missing_tool_with_model_slots(
    client, monkeypatch
):
    from tooling.research_live_replay import question_for
    from intelligence.research_declared_protocol import require_exact_graph

    original = Plan.model_validate(
        {
            "title": "Measure twice",
            "steps": [
                {"id": "first", "tool": "measure"},
                {"id": "second", "tool": "measure"},
            ],
            "figure_policy": "professional",
        }
    )
    q = question_for(
        {
            "request": {
                "question": "Measure twice.",
                "plan": original.model_dump(mode="json"),
            }
        },
        0,
    )
    calls = []

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if len(calls) == 1:
                return {
                    "title": "Omitted operation",
                    "steps": [{"id": "first", "tool": "measure"}],
                    "figure_policy": "professional",
                }
            assert data["schema"]["title"] == "ScientificOperationSlots"
            return {
                "title": "Two measurements",
                "operations": data["declared_operations"],
                "figure_policy": "professional",
                "figures": [],
            }

    monkeypatch.setattr(
        "intelligence.research_routes._provider", lambda _: Provider()
    )
    monkeypatch.setattr(
        "intelligence.research_runtime.is_live_provider", lambda _: True
    )
    pid = project(client)
    draft = post(
        client,
        root(pid) + "/plan",
        {
            "question": q,
            "context": {"area": region()},
            "planning_mode": "model_generated",
        },
    )
    assert len(calls) == 2
    assert draft["planner"]["compilation_mode"] == "model_generated_dag"
    assert draft["planner"]["model_generation_strategy"] == "operation_slots"
    assert draft["planner"]["model_role"] == "constrained_dag_generation"
    assert draft["planner"]["autonomous_planning"] is False
    require_exact_graph(Plan.model_validate(draft["plan"]), original)
    assert get(client, root(pid) + "/runs") == {"runs": []}


def test_live_design_malformed_clarification_recovers_with_typed_plan(
    client, monkeypatch
):
    calls = []

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if len(calls) == 1:
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {"tool": "raster_forecast", "quote": "forecast"}
                        ]
                    },
                }
            if len(calls) == 2:
                return {
                    "status": "clarification",
                    "clarification": "Estimate a forecast from the observations.",
                }
            assert data["original_request"]["schema"]["title"] == "Plan"
            assert "Scientific protocol stage: plan\n" in system
            return {
                "title": "Forecast study",
                "steps": [{"id": "forecast", "tool": "raster_forecast"}],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    monkeypatch.setattr(
        "intelligence.research_runtime.is_live_provider", lambda _: True
    )
    pid = project(client)
    result = post(
        client,
        root(pid) + "/design",
        {
            "question": "Estimate a forecast from observations.",
            "context": {"area": region()},
        },
    )
    assert result["status"] == "designed"
    assert result["planner"]["plan_only_repair"] is True
    assert result["assessment"]["status"] == "needs_inputs"
    assert result["plan"]["steps"][0]["tool"] == "raster_forecast"
    assert len(calls) == 3
    assert get(client, root(pid) + "/runs") == {"runs": []}


def test_live_reviewed_area_geographic_clarification_recovers_without_changing_aoi(
    client, monkeypatch
):
    calls = []
    area = region()

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if len(calls) == 1:
                assert data["reviewed_area"]["status"] == "supplied_geometry"
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {"tool": "raster_forecast", "quote": "forecast"}
                        ]
                    },
                }
            if len(calls) == 2:
                assert data["reviewed_area"] == calls[0]["reviewed_area"]
                return {
                    "status": "clarification",
                    "clarification": "Which specific open-water area should be analyzed?",
                }
            assert data["original_request"]["schema"]["title"] == "Plan"
            assert (
                data["original_request"]["reviewed_area"]
                == calls[0]["reviewed_area"]
            )
            return {
                "title": "Forecast study",
                "steps": [{"id": "forecast", "tool": "raster_forecast"}],
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    monkeypatch.setattr(
        "intelligence.research_runtime.is_live_provider", lambda _: True
    )
    pid = project(client)
    result = post(
        client,
        root(pid) + "/design",
        {
            "question": "Estimate a forecast from observations.",
            "context": {"area": area},
        },
    )
    assert (
        result["status"] == "designed" and result["planner"]["plan_only_repair"]
    )
    assert len(calls) == 3 and get(client, root(pid) + "/runs") == {"runs": []}


def test_live_general_illustration_does_not_require_unrequested_recipes(
    client, monkeypatch
):
    calls = []

    class Provider:
        settings = SimpleNamespace(llm_provider="ollama", llm_model="fixture")

        async def complete_json(self, system, prompt):
            data = json.loads(prompt)
            calls.append(data)
            if len(calls) == 1:
                assert data["figure_registry"] == {}
                return {
                    "status": "supported",
                    "requirements": {
                        "steps": [
                            {
                                "tool": "optical_change",
                                "quote": "NDVI change",
                                "params": {"index": "ndvi"},
                            }
                        ],
                        "figure_policy": "professional",
                    },
                }
            return {
                "status": "designed",
                "plan": {
                    "title": "NDVI",
                    "steps": [
                        {
                            "id": "change",
                            "tool": "optical_change",
                            "params": {"index": "ndvi"},
                        }
                    ],
                },
            }

    monkeypatch.setattr(
        "intelligence.research_routes.get_provider", lambda *_: Provider()
    )
    monkeypatch.setattr(
        "intelligence.research_runtime.is_live_provider", lambda _: True
    )
    pid = project(client)
    result = post(
        client,
        root(pid) + "/design",
        {
            "question": "Quantify NDVI change and produce a professional illustrated scientific report.",
            "context": {"area": region()},
        },
    )
    assert (
        result["status"] == "designed"
        and result["plan"]["figure_policy"] == "professional"
    )
    assert result["plan"]["intent_requirements"]["required_figures"] == []
    assert len(calls) == 2


def test_dense_native_research_full_population_and_strict_legacy_limit(
    client, tmp_path
):
    import laspy
    from pyproj import CRS
    from intelligence import research_cloud as cloud
    from shapely.geometry import mapping, box
    from shapely.ops import transform
    from pyproj import Transformer

    pid = project(client)

    def upload(name, xyz):
        h = laspy.LasHeader(point_format=6, version="1.4")
        h.scales = [0.001, 0.001, 0.001]
        h.offsets = [500000, 4500000, 0]
        h.add_crs(CRS.from_user_input("EPSG:32617+5703"))
        data = laspy.LasData(h)
        data.x, data.y, data.z = xyz.T
        path = tmp_path / name
        data.write(path)
        with path.open("rb") as stream:
            return cloud.upload_stream(
                pid, stream, name, 32617, "NAVD88 height"
            )

    x, y = np.meshgrid(
        np.arange(320) * 0.05 + 500000, np.arange(320) * 0.05 + 4500000
    )
    p = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 12.0)))
    rx, ry = np.meshgrid(np.arange(18) + 499999, np.arange(18) + 4499999)
    q = np.column_stack((rx.ravel(), ry.ravel(), np.full(rx.size, 10.0)))
    a = upload("dense.las", p)
    b = upload("ground.las", q)
    assert a["points"] == 102400
    assert cloud.dense_eligible(
        {"lidar_quality", "lidar_geometry", "lidar_canopy"}
    )
    assert not cloud.dense_eligible({"lidar_geometry", "lidar_registration"})
    with pytest.raises(ValueError):
        cloud.approved_asset(pid, a["id"])
    assert cloud.approved_asset(pid, a["id"], dense=True) == a
    area = mapping(
        transform(
            Transformer.from_crs(32617, 4326, always_xy=True).transform,
            box(499999.5, 4499999.5, 500016.5, 4500016.5),
        )
    )
    from intelligence.research_plan import ResearchContext, Plan, freeze_context

    plan = Plan.model_validate(
        {
            "title": "Dense native evidence",
            "steps": [
                {"id": "quality", "tool": "lidar_quality"},
                {"id": "geometry", "tool": "lidar_geometry"},
                {"id": "canopy", "tool": "lidar_canopy"},
            ],
        }
    )
    frozen = freeze_context(
        pid,
        ResearchContext(
            area=area, cloud_id=a["id"], reference_cloud_id=b["id"]
        ),
        plan,
    )
    assert frozen["cloud_assets"] == {"cloud": a, "reference_cloud": b}
    base = {"geometry": area, "cloud": a, "reference_cloud": b}
    quality = cloud.execute(
        pid, {**base, "operation": "lidar_quality", "options": {}}, lambda: None
    )
    geometry = cloud.execute(
        pid,
        {**base, "operation": "lidar_geometry", "options": {"neighbors": 16}},
        lambda: None,
    )
    canopy = cloud.execute(
        pid,
        {
            **base,
            "operation": "lidar_canopy",
            "options": {
                "cell_size_m": 1.0,
                "max_ground_edge_m": 3.0,
                "height_threshold_m": 1.0,
            },
        },
        lambda: None,
    )
    assert quality["input_points"] == quality["unique_points"] == 102400
    assert quality["cloud_figure_data"]["elevation"]["population"] == 102400
    assert geometry["valid_neighborhoods"] == 102400
    assert geometry["mean_roughness_m"] == pytest.approx(0.0)
    assert (
        canopy["supported_returns"] == 102400
        and canopy["unsupported_returns"] == 0
    )
    assert canopy["return_fraction_above_threshold"] == 1.0
