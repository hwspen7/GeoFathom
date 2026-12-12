"""Export limits must stop rendering and preserve complete evidence pairs."""

import json
from hashlib import sha256
from tooling import research_atlas_export as exporter


def fixture(monkeypatch):
    recipes = {
        "alpha": ("tool", "Alpha"),
        "beta": ("tool", "Beta"),
        "gamma": ("tool", "Gamma"),
    }
    monkeypatch.setattr(exporter, "SUPPLEMENTAL", recipes)
    monkeypatch.setattr(exporter, "BY_TOOL", {})
    monkeypatch.setattr(exporter, "ATLAS", recipes)
    monkeypatch.setattr(exporter, "NATIVE", {})
    calls = []

    def records(_):
        for label in ("first", "second"):
            yield label, {
                "sections": [{"tool": "tool", "step": "result"}],
                "plan": {},
                "report_sha256": "r",
                "plan_sha256": "p",
                "run_id": label,
            }, {}

    def render(view, evidence):
        kind = view["plan"]["figures"][0]["kind"]
        calls.append(kind)
        r = {
            "kind": kind,
            "data": {},
            "png": "a.png",
            "svg": "a.svg",
            "title": kind,
            "caption": "Fixture",
        }
        return {"a.png": b"png123", "a.svg": b"svg123"}, [r]

    monkeypatch.setattr(exporter, "load_collection", records)
    monkeypatch.setattr(exporter, "render", render)
    return calls


def test_budget_stops_rendering_and_keeps_valid_manifest(tmp_path, monkeypatch):
    calls = fixture(monkeypatch)
    out = tmp_path / "atlas"
    assert (
        exporter.export(
            None, out, "all", composition=False, max_output_bytes=18
        )
        == 2
    )
    assert calls == ["alpha", "beta"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["budget_exhausted"] and summary["rendered"] == 1
    assert (
        summary["figure_output_bytes"] == 12 and summary["render_attempts"] == 2
    )
    assert summary["unattempted_with_source_tool"] == ["gamma"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert all(
        sha256((out / p).read_bytes()).hexdigest() == h
        for p, h in manifest.items()
    )
    assert len(list(out.rglob("*.png"))) == len(list(out.rglob("*.svg"))) == 1


def test_unique_recipe_mode_skips_only_successfully_rendered_recipes(
    tmp_path, monkeypatch
):
    calls = fixture(monkeypatch)
    out = tmp_path / "atlas"
    assert (
        exporter.export(
            None, out, "all", composition=False, unique_recipes=True
        )
        == 0
    )
    assert calls == ["alpha", "beta", "gamma"]
    summary = json.loads((out / "summary.json").read_text())
    assert (
        summary["complete_registry_coverage"]
        and summary["skipped_repeated_recipes"] == 3
    )
    assert summary["unique_rendered"] == summary["rendered"] == 3
