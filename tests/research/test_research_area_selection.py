"""Reproducible source-bound geographic study selection."""

import json
import pytest
from shapely.geometry import box, mapping
from tooling import research_area_publication as study


class NoNetwork:

    def get(self, *args, **kwargs):
        pytest.fail("Saved boundary replay must not perform a search")


def row():
    return {
        "id": "osm:relation:123",
        "geometry": mapping(box(118.08, 24.43, 118.18, 24.55)),
        "source": "OpenStreetMap via Nominatim",
    }


def test_saved_polygon_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "measure_geometry", lambda g: None)
    p = tmp_path / "saved.json"
    p.write_text(json.dumps([row()]), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    geom, origin = study.select_area(
        NoNetwork(),
        "Example",
        [118.05, 24.41, 118.21, 24.58],
        False,
        out,
        area_file=p,
        place_id="osm:relation:123",
    )
    assert geom == json.loads(p.read_text())[0]["geometry"]
    assert (
        origin["mode"] == "saved_mapped_place"
        and len(origin["boundary_file_sha256"]) == 64
    )
    assert (
        json.loads((out / "geographic-selection.json").read_text())[
            "selected_id"
        ]
        == "osm:relation:123"
    )


def test_wrong_identity_rejected_without_envelope(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "measure_geometry", lambda g: None)
    p = tmp_path / "saved.json"
    p.write_text(json.dumps([row()]), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(RuntimeError, match="No qualified mapped polygon"):
        study.select_area(
            NoNetwork(),
            "Example",
            [118.05, 24.41, 118.21, 24.58],
            True,
            out,
            area_file=p,
            place_id="osm:relation:456",
        )
    assert (
        json.loads((out / "geographic-selection.json").read_text())["rejected"][
            0
        ]["reason"]
        == "different_place_identity"
    )


def test_tampered_study_geometry_rejected(tmp_path):
    p = tmp_path / "study-area.json"
    p.write_text(
        json.dumps(
            {"geometry": mapping(box(1, 1, 2, 2)), "origin": {"place": row()}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="not identical"):
        study.select_area(NoNetwork(), None, None, False, tmp_path, area_file=p)
