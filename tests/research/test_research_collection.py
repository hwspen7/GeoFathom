import json
from pathlib import Path
import zipfile
import pytest
from intelligence.research_collection import verified_collection, safe_member
from orchestration.reproducibility import canonical_hash

AREA = {
    "type": "Polygon",
    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
}


@pytest.mark.parametrize(
    "name", ["../x", "/x", "a/../b", "a\\b", "C:x", "a//b"]
)
def test_collection_rejects_path_escape(name):
    with pytest.raises(ValueError):
        safe_member(name)


def test_collection_retains_failed_coverage(tmp_path):
    target = tmp_path / "research.zip"
    rows = [
        {
            "tool": "lidar_quality",
            "status": "NOT_EXECUTED",
            "detail": "Missing verified source",
        }
    ]
    result = verified_collection(target, "Test", AREA, [], rows)
    assert (
        result["runs"] == result["figures"] == 0 and result["coverage"] == rows
    )
    with zipfile.ZipFile(target) as z:
        assert json.loads(z.read("coverage.json"))["coverage"] == rows
        assert "NOT_EXECUTED" in z.read("report.md").decode()
        from hashlib import sha256

        for name, digest in json.loads(z.read("manifest.json")).items():
            assert sha256(z.read(name)).hexdigest() == digest


def test_collection_rejects_other_aoi_before_reading_bundle(tmp_path):
    report = {
        "project_id": "p",
        "run_id": "r",
        "context": {"area": {}},
        "status": "completed",
        "complete": True,
        "sections": [],
    }
    report["report_sha256"] = canonical_hash(report)
    with pytest.raises(ValueError, match="AOI differs"):
        verified_collection(
            tmp_path / "bad.zip",
            "Test",
            AREA,
            [
                {
                    "label": "a",
                    "report": report,
                    "archive": tmp_path / "absent.zip",
                }
            ],
            [],
        )
    assert not (tmp_path / "bad.zip").exists()
