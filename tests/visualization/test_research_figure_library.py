"""Full-registry retrieval and evidence-bound supplementary rendering."""

import io
import json
import zipfile
import hashlib
import pytest
from intelligence.research_figure_catalog import REGISTRY, PROFESSIONAL_DEFAULTS, public_registry, planning_registry, resolved_specs
from intelligence.research_figure_selection import ranked, search, automatic_additions, freeze_selection, semantic_key
from intelligence.research_plan import Plan


def test_every_registered_kind_is_eligible_and_retrievable():
    rows = public_registry()
    assert len(rows) == 968
    assert all(
        row["eligible_in_professional_selection"] for row in rows.values()
    )
    assert {k for k, _ in ranked("")} == set(REGISTRY)
    pages = [search(offset=i, limit=100) for i in range(0, len(REGISTRY), 100)]
    ids = [r["kind"] for p in pages for r in p["items"]]
    assert len(ids) == len(set(ids)) == len(REGISTRY)
    assert set(ids) == set(REGISTRY)
    # Exact ID retrieval exercises every kind, not a sampled subset.
    for kind, (tool, title) in REGISTRY.items():
        assert ranked(kind, {tool})[0] == (kind, ranked(kind, {tool})[0][1])
        assert ranked(kind, {tool})[0][1] >= 10000
        assert kind in planning_registry(kind, {tool})
        assert kind in {k for k, score in ranked(title, {tool}) if score > 0}


def test_professional_selection_searches_beyond_core_by_scientific_title():
    kind = "spatial_elevation_discontinuity_edges"
    assert kind not in PROFESSIONAL_DEFAULTS["terrain_morphology"]
    query = REGISTRY[kind][1]
    plan = Plan.model_validate(
        {
            "title": "Terrain",
            "steps": [{"id": "m", "tool": "terrain_morphology"}],
            "figure_policy": "professional",
        }
    )
    candidate = freeze_selection(plan, query)
    assert kind in {f.kind for f in candidate.figures}
    assert len(resolved_specs(candidate.model_dump(mode="json"))) <= 5
    assert candidate.model_dump(mode="json") == freeze_selection(
        plan, query
    ).model_dump(mode="json")
    assert not plan.figures
    assert semantic_key("study_area_map") == semantic_key("native_aoi_geometry")
    assert semantic_key("atlas_elevation_local_sd") != semantic_key(
        "atlas_elevation_local_mean"
    )


def test_all_968_can_be_explicitly_selected_without_default_exclusion():
    for kind, (tool, _) in REGISTRY.items():
        plan = {
            "steps": [{"id": "result", "tool": tool}],
            "figure_policy": "professional",
        }
        actual = resolved_specs(plan)
        actual += automatic_additions(plan, kind)
        assert {"kind": kind, "source_step": "result"} in actual


def test_supplement_preserves_sealed_report_and_source(tmp_path):
    from tooling.qualify_scientific_atlas import fixtures, fixture_document
    from intelligence.research_figure_library import render_supplement
    from orchestration.reproducibility import canonical_hash

    area, source = fixtures()
    result, metrics = source["terrain_morphology"]
    doc = fixture_document("terrain_morphology", area, result, metrics, [])
    doc.update(
        run_id="run",
        project_id="project",
        report_sha256="a" * 64,
        plan_sha256="b" * 64,
    )
    verified = {
        "step": "atlas",
        "tool": "terrain_morphology",
        "result": result,
        "output_sha256": canonical_hash(result),
    }
    digest = canonical_hash(doc)
    data, receipt = render_supplement(
        doc, verified, "spatial_elevation_discontinuity_edges", "zip"
    )
    assert canonical_hash(doc) == digest
    assert receipt["source_output_sha256"] == canonical_hash(result)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        record = json.loads(z.read("receipt.json"))
        manifest = json.loads(z.read("manifest.json"))
        assert record["parent_report_sha256"] == doc["report_sha256"]
        from intelligence.research_figure_transparency import FORMATS, validate

        assert set(manifest) == {record[k] for k in FORMATS} | {"receipt.json"}
        validate(
            z.read(record["transparent_png"]),
            z.read(record["transparent_svg"]),
            record["render_quality"],
        )
        assert z.read(record["png"]).startswith(
            b"\x89PNG\r\n\x1a\n"
        ) and b"<svg" in z.read(record["svg"])
        assert all(
            hashlib.sha256(z.read(name)).hexdigest() == sha
            for name, sha in manifest.items()
        )
    with pytest.raises(ValueError, match="incompatible"):
        render_supplement(doc, verified, "sar_coherence_map", "png")
    with pytest.raises(ValueError, match="incompatible"):
        render_supplement(
            doc, {**verified, "output_sha256": "0" * 64}, "elevation_map", "png"
        )


def test_resume_verifies_prior_source_and_artifact_before_skipping_render(
    tmp_path, monkeypatch
):
    from tooling import qualify_real_figure_library as q
    from tooling.qualify_scientific_atlas import fixtures, fixture_document
    from intelligence.research_figure_library import render_supplement
    from orchestration.reproducibility import canonical_hash

    area, source = fixtures()
    result, metrics = source["terrain_morphology"]
    doc = fixture_document("terrain_morphology", area, result, metrics, [])
    doc.update(
        run_id="run",
        project_id="project",
        report_sha256="a" * 64,
        plan_sha256="b" * 64,
    )
    evidence = {"atlas": result}
    campaign = tmp_path / "campaign"
    folder = campaign / "case"
    folder.mkdir(parents=True)
    source_archive = folder / "research.zip"
    source_archive.write_bytes(b"test source")
    output = tmp_path / "figures"
    # A restricted deterministic fixture only tests the resume control flow.
    kinds = ("elevation_map", "slope_map")
    monkeypatch.setattr(q, "REGISTRY", {k: REGISTRY[k] for k in kinds})
    monkeypatch.setattr(
        q, "load_collection", lambda archive: iter([("case", doc, evidence)])
    )
    calls = []

    def first(document, verified, kind, format):
        calls.append(kind)
        if kind == "slope_map":
            raise ValueError("fixture missing support")
        return render_supplement(document, verified, kind, format)

    monkeypatch.setattr(q, "render_supplement", first)
    assert q.qualify(campaign, output, 50_000_000) == 2
    prior = json.loads((output / "coverage.json").read_bytes())
    assert prior["verified"] == 1
    saved = (output / "elevation_map.zip").read_bytes()
    calls.clear()

    def second(document, verified, kind, format):
        calls.append(kind)
        return render_supplement(document, verified, kind, format)

    monkeypatch.setattr(q, "render_supplement", second)
    assert q.qualify(campaign, output, 50_000_000, resume=True) == 0
    assert calls == ["slope_map"]
    assert (output / "elevation_map.zip").read_bytes() == saved
    final = json.loads((output / "coverage.json").read_bytes())
    assert final["complete"] and final["verified"] == 2
    (output / "elevation_map.zip").write_bytes(saved + b"tampered")
    with pytest.raises(ValueError, match="checksum differs"):
        q.qualify(campaign, output, 50_000_000, resume=True)
    assert json.loads((output / "coverage.json").read_bytes()) == final
