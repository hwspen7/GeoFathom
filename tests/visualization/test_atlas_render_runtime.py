import json
from hashlib import sha256
import numpy as np
import pytest
from tooling import atlas_render_runtime as rt
from intelligence.research_figure_acceleration import directional_semivariance


def test_cpu_directional_pairs_and_missing():
    a = np.array([[1.0, 2.0, np.nan], [4.0, 8.0, 16.0]])
    rows, backend = directional_semivariance(
        a, [(0, 1), (-1, 0), (0, 9)], "cpu"
    )
    assert backend == "cpu"
    assert rows[0] == (3, pytest.approx((1 + 16 + 64) / 6))
    assert rows[1] == (2, pytest.approx((9 + 36) / 4))
    assert rows[2] == (0, None)


@pytest.fixture
def pair(monkeypatch):
    from intelligence import research_figure_style as style

    monkeypatch.setattr(style, "validate_artifacts", lambda *args: {})
    identity = {
        "kind": "test",
        "source_step": "result",
        "source_output_sha256": "a" * 64,
    }
    r = {**identity, "status": "rendered", "png": "a.png", "svg": "a.svg"}
    return identity, r, b"png fixture", b"svg fixture"


def test_cache_transaction_and_tamper(tmp_path, pair):
    identity, r, png, svg = pair
    cache = rt.Cache(tmp_path / "cache", 100000)
    try:
        assert cache.put(identity, r, png, svg)
        assert cache.get(identity) == ({"a.png": png, "a.svg": svg}, [r])
        assert cache.get({**identity, "kind": "other"}) is None
        with cache.conn:
            cache.conn.execute("UPDATE figures SET png=?", (b"tampered",))
        assert cache.get(identity) is None
    finally:
        cache.close()


def test_checkpoint_resume_and_tamper(tmp_path, pair):
    identity, r, png, svg = pair
    out = tmp_path / "atlas"
    out.mkdir()
    checkpoint = rt.Checkpoint(out, {"source": "fixture"}, False)
    stem = "figures/result/test"
    rt.atomic(out / (stem + ".png"), png)
    rt.atomic(out / (stem + ".svg"), svg)
    checkpoint.put(identity, stem, r, png, svg)
    recovered = rt.Checkpoint(out, {"source": "fixture"}, True)
    assert recovered.get(identity, stem) == ({"a.png": png, "a.svg": svg}, [r])
    with pytest.raises(ValueError, match="options differ"):
        rt.Checkpoint(out, {"source": "different"}, True)
    rt.atomic(out / (stem + ".png"), b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        recovered.get(identity, stem)


def test_ordered_serial_and_cache_lookup():
    report = {"plan": {}}
    calls = []

    def render(doc, evidence):
        calls.append(doc["plan"]["figures"][0]["kind"])
        return ({}, [])

    result = list(
        rt.ordered_jobs(
            None,
            1,
            report,
            {},
            "result",
            ["a", "b"],
            lambda k: ("cached", ({}, [])) if k == "a" else None,
            render,
        )
    )
    assert calls == ["b"] and [r[1][0] for r in result] == [
        "cached",
        "rendered",
    ]


@pytest.mark.parametrize("backend", ["cpu", "cpp"])
def test_spawn_production_worker_parity(tmp_path, monkeypatch, backend):
    from tooling.qualify_scientific_atlas import fixtures, fixture_document
    from intelligence.research_figures import render

    if backend == "cpp":
        import os
        from geometry.topology import _native

        lib = _native()
        if lib is None or not hasattr(lib, "gf_figure_abi"):
            if os.getenv("GEOFATHOM_REQUIRE_NATIVE") == "1":
                pytest.fail("Native figure ABI is required")
            pytest.skip("Native figure library not built")
    # The serial renderer and spawned workers must exercise the same explicit
    # numerical backend, independently of the caller's inherited environment.
    monkeypatch.setenv("GEOFATHOM_ATLAS_NUMERIC_BACKEND", backend)
    area, source = fixtures()
    result, metrics = source["terrain_morphology"]
    kinds = [
        "spatial_elevation_directional_variation",
        "spatial_elevation_district_mean",
    ]
    doc = fixture_document("terrain_morphology", area, result, metrics, kinds)
    serial = list(
        rt.ordered_jobs(
            None,
            1,
            doc,
            {"atlas": result},
            "atlas",
            kinds,
            lambda k: None,
            render,
        )
    )
    with rt.pool(2, backend) as executor:
        parallel = list(
            rt.ordered_jobs(
                executor,
                2,
                doc,
                {"atlas": result},
                "atlas",
                kinds,
                lambda k: None,
                render,
            )
        )
    assert len(serial) == len(parallel) == len(kinds)
    for a, b in zip(serial, parallel):
        assert a[2] is None, repr(a[2])
        assert b[2] is None, repr(b[2])
        assert a[0] == b[0]
        assert a[1][1][1] == b[1][1][1]
        assert set(a[1][1][0]) == set(b[1][1][0])
        receipt = a[1][1][1][0]
        if a[0] == "spatial_elevation_directional_variation":
            assert receipt["data"]["numeric_backend"] == (
                "cpp_fp64" if backend == "cpp" else "cpu"
            )
        if a[0] == "spatial_elevation_district_mean" and backend == "cpp":
            assert (
                receipt["render_quality"]["native_raster_color_backend"]
                == "cpp"
            )
            assert receipt["render_quality"]["native_raster_color_pixels"] > 0


def test_output_lease_rejects_second_writer(tmp_path):
    out = tmp_path / "atlas"
    with rt.output_lease(out):
        with pytest.raises(rt.CheckpointError, match="Another atlas export"):
            with rt.output_lease(out):
                pass
    with rt.output_lease(out):
        pass


def test_resume_budget_cannot_shrink(tmp_path):
    out = tmp_path / "atlas"
    out.mkdir()
    rt.Checkpoint(out, {"source": "fixture"}, False, 100)
    with pytest.raises(rt.CheckpointError, match="cannot reduce"):
        rt.Checkpoint(out, {"source": "fixture"}, True, 99)
    rt.Checkpoint(out, {"source": "fixture"}, True, 200)


def test_actual_render_export_resume_and_cache(tmp_path, monkeypatch):
    from tooling import research_atlas_export as exp
    from tooling.qualify_scientific_atlas import fixtures, fixture_document
    from intelligence.research_figures import render

    area, source = fixtures()
    result, metrics = source["terrain_morphology"]
    kinds = [
        "spatial_elevation_directional_variation",
        "spatial_elevation_district_mean",
    ]
    doc = fixture_document("terrain_morphology", area, result, metrics, kinds)
    doc.update(report_sha256="r", plan_sha256="p", run_id="fixture")
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"fixture identity")
    monkeypatch.setattr(
        exp,
        "load_collection",
        lambda _: iter([("study", doc, {"atlas": result})]),
    )
    monkeypatch.setattr(exp, "software_identity", lambda _: {"fixture": 1})
    calls = []

    def measured(doc, evidence):
        calls.append(doc["plan"]["figures"][0]["kind"])
        return render(doc, evidence)

    monkeypatch.setattr(exp, "render", measured)
    out = tmp_path / "atlas"
    cache = tmp_path / "cache"
    options = dict(
        profile="all",
        kinds=kinds,
        composition=False,
        cache_dir=cache,
        workers=1,
    )
    assert exp.export(archive, out, **options) == 0
    assert len(calls) == 2
    calls.clear()
    assert exp.export(archive, out, resume=True, **options) == 0
    assert not calls
    summary = json.loads((out / "summary.json").read_text())
    assert (
        summary["resumed_figures"] == 2
        and summary["submitted_render_jobs"] == 0
    )
    assert exp.export(archive, tmp_path / "second", **options) == 0
    assert not calls
    summary = json.loads((tmp_path / "second" / "summary.json").read_text())
    assert summary["cache_hits"] == 2 and summary["new_rendered_figures"] == 0
