import json
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from imagery.store import file_sha256
from geospatial_vision.building_dataset import freeze_dataset
from tooling.building_adaptation import inventory, audit, chip_stats


def fixture_dataset(root):
    root.mkdir()
    rows = []
    for k, split in enumerate(("train", "validation", "test")):
        ids = np.zeros((256, 256), np.int32)
        ids[15:100, 20:120] = 1
        ids[40:65, 40:70] = 0
        ids[160:180, 160:180] = 2
        rgb = np.full((3, 256, 256), 30 + k, np.uint8)
        rgb[:, ids > 0] = 180 + k
        row = {
            "id": str(k),
            "region": "city" + str(k),
            "group": "scene" + str(k),
            "split": split,
        }
        for name, data in (
            ("image", rgb),
            ("labels", (ids > 0).astype(np.uint8)[None]),
            ("instances", ids[None]),
        ):
            path = root / f"{k}-{name}.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=256,
                height=256,
                count=len(data),
                dtype=data.dtype,
                transform=from_origin(500000 + k * 1000, 4500000, 0.4, 0.4),
                crs="EPSG:32617",
            ) as dst:
                dst.write(data)
            row[name] = path.name
            row[name + "_sha256"] = file_sha256(path)
        rows.append(row)
    return freeze_dataset(root, rows, provenance={"dataset": "synthetic"})


def test_local_inventory_and_review_do_not_approve_or_read_test_for_training(
    tmp_path,
):
    path = fixture_dataset(tmp_path / "candidate")
    result = inventory(tmp_path)
    assert len(result["datasets"]) == 1
    assert result["datasets"][0]["basic_training_support"] is False
    assert result["datasets"][0]["bytes_verified"] is False
    report = audit(path, tmp_path / "audit")
    assert len(report["rows"]) == 2 and {
        r["split"] for r in report["rows"]
    } == {"train", "validation"}
    assert report["checks"]["train_has_complete_courtyards"]
    assert report["checks"]["validation_has_complete_courtyards"]
    assert report["totals"]["train"]["complete"] == 2
    assert report["human_review_complete"] is False
    review = json.loads((tmp_path / "audit/review.json").read_text())
    assert len(review["rows"]) == 2
    assert not any(r["temporal_consistency"] for r in review["rows"])
    assert (tmp_path / "audit/0001.png").is_file()
    with pytest.raises(FileExistsError):
        audit(path, tmp_path / "audit")
