import json
from hashlib import sha256
import pytest
from imagery.store import catalog_limits, cached_acquisition
from tooling.research_area_publication import load_protocols
from tooling.audit_english import CJK


def test_configurable_catalog_budget(monkeypatch):
    monkeypatch.setenv("GEOFATHOM_IMAGERY_MAX_FILES", "512")
    monkeypatch.setenv("GEOFATHOM_IMAGERY_MAX_GIB", "16")
    assert catalog_limits() == (512, 16 * 1024**3)
    monkeypatch.setenv("GEOFATHOM_IMAGERY_MAX_FILES", "0")
    with pytest.raises(ValueError):
        catalog_limits()


def test_cache_identity_requires_fresh_hash(tmp_path, monkeypatch):
    import imagery.store as store
    from uuid import uuid4

    monkeypatch.setenv("GEOFATHOM_IMAGERY_DIR", str(tmp_path))
    uid = str(uuid4())
    p = tmp_path / (uid + ".tif")
    p.write_bytes(b"real fixture bytes")
    approved = {"item": "fixture", "manifest_sha256": "a" * 64}
    digest = sha256(p.read_bytes()).hexdigest()
    receipt = {**approved, "source_sha256": digest, "bytes": p.stat().st_size}
    p.with_suffix(".json").write_text(
        json.dumps({"sha256": digest, "provenance": json.dumps(receipt)})
    )
    monkeypatch.setattr(
        store, "describe", lambda identifier: {"id": identifier}
    )
    assert cached_acquisition(approved) == ({"id": uid}, receipt)
    p.write_bytes(b"changed fixture!!!")
    assert cached_acquisition(approved) is None
    assert cached_acquisition({"item": "other"}) is None


def test_external_protocol_rejects_aoi_replacement(tmp_path):
    row = {
        "label": "external-measurement",
        "title": "Measurement",
        "context": {},
        "steps": [{"id": "result", "tool": "measure"}],
    }
    p = tmp_path / "protocol.json"

    def save():
        p.write_text(
            json.dumps(
                {"schema": "geofathom-real-input-protocols-1", "runs": [row]}
            )
        )

    save()
    assert load_protocols(p) == [row]
    row["context"]["area"] = {"type": "Polygon", "coordinates": []}
    save()
    with pytest.raises(RuntimeError, match="cannot replace"):
        load_protocols(p)


def test_english_policy_detects_script_not_science_notation():
    assert CJK.search(chr(0x4E00))
    assert not CJK.search(
        "Elevation, 30 m, 85%, slope 45 degrees, lambda " + chr(0x03BB)
    )
