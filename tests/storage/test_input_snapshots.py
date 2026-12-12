"""Execution snapshots retain the exact bytes used by local analysis."""

from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import pytest
from storage.snapshots import analysis_snapshot, copy_verified
from imagery.store import image_file


def test_snapshot_survives_source_replacement_and_cleans_up(
    tmp_path, monkeypatch
):
    library = tmp_path / "imagery"
    library.mkdir()
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("GEOFATHOM_IMAGERY_DIR", str(library))
    monkeypatch.setenv("GEOFATHOM_SNAPSHOT_DIR", str(scratch))
    uid = str(uuid4())
    path = library / (uid + ".tif")
    path.write_bytes(b"original")
    with analysis_snapshot("spectral_index", {"image_id": uid}) as provenance:
        frozen = image_file(uid)
        assert frozen != path
        assert frozen.read_bytes() == b"original"
        assert (
            provenance["source_sha256"][uid] == sha256(b"original").hexdigest()
        )
        path.write_bytes(b"updated")
        assert image_file(uid).read_bytes() == b"original"
    assert image_file(uid).read_bytes() == b"updated"
    assert not frozen.exists()
    assert list(scratch.iterdir()) == []


def test_snapshot_checksum_and_failed_task_cleanup(tmp_path, monkeypatch):
    library = tmp_path / "imagery"
    library.mkdir()
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("GEOFATHOM_IMAGERY_DIR", str(library))
    monkeypatch.setenv("GEOFATHOM_SNAPSHOT_DIR", str(scratch))
    uid = str(uuid4())
    source = library / (uid + ".tif")
    source.write_bytes(b"123")
    with pytest.raises(RuntimeError, match="failed"):
        with analysis_snapshot("spectral_index", {"image_id": uid}):
            raise RuntimeError("failed")
    assert list(scratch.iterdir()) == []
    assert (
        copy_verified(source, tmp_path / "copy") == sha256(b"123").hexdigest()
    )


def test_model_snapshot_canonicalizes_relative_directory(tmp_path, monkeypatch):
    from geospatial_vision.semantic import _manifest, model_directory
    from storage.snapshots import model_override

    library = tmp_path / 'imagery'
    library.mkdir()
    models = tmp_path / 'models'
    models.mkdir()
    uid = str(uuid4())
    (library / (uid + '.tif')).write_bytes(b'image')
    weights = models / 'numerical.onnx'
    weights.write_bytes(b'manifest path fixture, no inference')
    (models / 'numerical.json').write_text(
        json.dumps(
            {
                'classes': ['background', 'building'],
                'task': 'building_extraction',
                'output_type': 'binary_logits',
            }
        ),
        encoding='utf-8',
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('GEOFATHOM_IMAGERY_DIR', str(library))
    monkeypatch.setenv('GEOFATHOM_VISION_MODELS_DIR', str(models))
    monkeypatch.setenv('GEOFATHOM_SNAPSHOT_DIR', 'relative-scratch')
    with analysis_snapshot(
        'building_extraction', {'image_id': uid, 'model_id': 'numerical'}
    ) as provenance:
        private = model_override()
        assert private is not None and private == private.resolve()
        assert model_directory() == private
        frozen = _manifest('numerical')['model_path']
        assert (
            frozen.parent == private
            and frozen.read_bytes() == weights.read_bytes()
        )
        assert (
            provenance['model_files_sha256']['numerical.onnx']
            == sha256(weights.read_bytes()).hexdigest()
        )
    assert model_override() is None
    assert not private.exists()
