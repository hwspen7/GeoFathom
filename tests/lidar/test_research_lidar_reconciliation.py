"""File-bound CRS reconciliation and DNR registration regression tests."""

from datetime import date
from hashlib import sha256
from pathlib import Path
import zipfile

import numpy as np
import pytest
from pyproj import CRS, Transformer
from shapely.geometry import box, mapping

from imagery import regional_lidar_sources as regional
from imagery.research_lidar_reconciliation import reviewed_crs, reconciled_header

URL = "https://lidarportal.dnr.wa.gov/"


def original(tmp_path):
    laspy = pytest.importorskip("laspy")
    header = laspy.LasHeader(point_format=1, version="1.2")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([500000.0, 5400000.0, 0.0])
    header.add_crs(CRS.from_epsg(32611))
    las = laspy.LasData(header)
    xx, yy = np.meshgrid(np.arange(10), np.arange(10))
    las.x = 500000 + xx.ravel()
    las.y = 5400000 + yy.ravel()
    las.z = np.arange(100) * 0.01 + 50
    las.classification = np.where(np.arange(100) % 2, 1, 2).astype(np.uint8)
    las.gps_time = np.arange(100, dtype=float) + 1000
    path = tmp_path / "original.las"
    las.write(path)
    return path


def review_fixture(tmp_path, path):
    import laspy
    # Synthetic fixture, deliberately not a real provider assertion.
    evidence = tmp_path / "authority.txt"
    evidence.write_text(
        "Synthetic authoritative file-specific CRS test fixture.",
        encoding="utf-8",
    )
    with laspy.open(path) as reader:
        review = {
            "source_sha256": sha256(path.read_bytes()).hexdigest(),
            "evidence_sha256": sha256(evidence.read_bytes()).hexdigest(),
            "evidence_url": URL,
            "evidence_locator": "Synthetic test record section 1",
            "horizontal_epsg": 32610,
            "vertical_epsg": 5703,
            "original_crs_wkt": reader.header.parse_crs().to_wkt(),
            "operator_confirmed": True,
        }
    return evidence, review


def test_crs_review_exact_hashes_and_original_header(tmp_path):
    import copy

    path = original(tmp_path)
    import laspy

    evidence, review = review_fixture(tmp_path, path)
    with laspy.open(path) as reader:
        resolved = reviewed_crs(
            review,
            review["source_sha256"],
            review["evidence_sha256"],
            reader.header,
            "washington_dnr",
        )
        assert [x.to_epsg() for x in resolved.sub_crs_list] == [32610, 5703]
        corrected = reconciled_header(reader.header, resolved)
        assert np.array_equal(corrected.scales, reader.header.scales)
        assert np.array_equal(corrected.offsets, reader.header.offsets)
        assert reader.header.parse_crs().to_epsg() == 32611
        assert corrected.parse_crs().sub_crs_list[1].to_epsg() == 5703
        for change in (
            {"source_sha256": "0" * 64},
            {"evidence_sha256": "0" * 64},
            {"operator_confirmed": False},
            {"original_crs_wkt": None},
            {"evidence_url": "https://example.invalid/"},
            {"vertical_epsg": 32610},
        ):
            with pytest.raises(ValueError):
                reviewed_crs(
                    {**review, **change},
                    review["source_sha256"],
                    review["evidence_sha256"],
                    reader.header,
                    "washington_dnr",
                )
    assert sha256(path.read_bytes()).hexdigest() == review["source_sha256"]


def test_reviewed_registry_revalidates_and_exact_crop_preserves_points(
    tmp_path,
):
    path = original(tmp_path)
    import laspy

    evidence, review = review_fixture(tmp_path, path)
    metadata = tmp_path / "survey.pdf"
    metadata.write_bytes(b"%PDF-1.4\nSynthetic test fixture.")
    dates = {
        "metadata_sha256": sha256(metadata.read_bytes()).hexdigest(),
        "start": "2013-03-26",
        "end": "2013-04-16",
        "evidence_locator": "Synthetic acquisition table page 1",
        "operator_confirmed": True,
    }
    root = tmp_path / "registry"
    start, end = date(2013, 1, 1), date(2013, 12, 31)
    to_geo = Transformer.from_crs(32610, 4326, always_xy=True)
    # A small interior rectangle in the corrected native CRS.
    bounds = to_geo.transform_bounds(500000.5, 5400000.5, 500008.5, 5400008.5)
    with pytest.raises(ValueError, match="vertical"):
        regional.register(
            metadata,
            [path],
            URL,
            confirm=True,
            archive=root,
            observation_review=dates,
        )
    doc = regional.register(
        metadata,
        [path],
        URL,
        confirm=True,
        archive=root,
        observation_review=dates,
        crs_review=review,
        crs_evidence=evidence,
        required_bbox=bounds,
        requested_interval=(start, end),
    )
    assert (
        doc["crs_review"] == review
        and doc["source_association"] == "explicit_operator_attestation"
    )
    assert regional.discover(bounds, start, end, archive=root) == [doc]
    work = tmp_path / "crop"
    work.mkdir()
    paths, receipt = regional.acquire(
        doc, bounds, start, end, work, archive=root
    )
    assert (
        not receipt["research_approval"]
        and paths[0].read_bytes() == path.read_bytes()
    )
    from intelligence.research_public_adapters import crop_lidar

    with laspy.open(paths[0]) as reader:
        resolution = reviewed_crs(
            review,
            review["source_sha256"],
            review["evidence_sha256"],
            reader.header,
            doc["provider"],
        )
    normal = {}
    main, bare, epsg, datum, n, g = crop_lidar(
        paths[0],
        mapping(box(*bounds)),
        work,
        True,
        normalization_receipt=normal,
        reconciliation=resolution,
    )
    assert (
        epsg == 32610
        and n >= 30
        and 3 <= g < n
        and normal["reviewed_crs_reconciliation_applied"]
    )
    source = laspy.read(path)
    selected = laspy.read(main)
    assert all(
        row.tobytes() in {r.tobytes() for r in source.points.array}
        for row in selected.points.array
    )
    assert sha256(path.read_bytes()).hexdigest() == review["source_sha256"]
    (root / doc["id"] / "crs-evidence").write_bytes(b"tampered")
    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(ValueError, match="evidence changed"):
        regional.acquire(doc, bounds, start, end, second, archive=root)


def test_dnr_registration_blocks_dates_before_native_transfer(
    tmp_path, monkeypatch
):
    from imagery import dnr_lidar_registration as pipeline

    metadata = b"<metadata><idinfo><timeperd><timeinfo><rngdates><begdate>20200326</begdate><enddate>20200416</enddate></rngdates></timeinfo><current>ground condition</current></timeperd></idinfo></metadata>"
    calls = []

    def download(session, row, dataset_id, output, **kwargs):
        calls.append(dataset_id)
        assert dataset_id == "1"
        with zipfile.ZipFile(output, "w") as z:
            z.writestr("survey.xml", metadata)
        return {
            "members": [
                {
                    "member": "survey.xml",
                    "bytes": len(metadata),
                    "sha256": sha256(metadata).hexdigest(),
                }
            ]
        }

    monkeypatch.setattr(pipeline.dnr, "download", download)
    row = {
        "requested_start": "2013-01-01",
        "requested_end": "2013-12-31",
        "bbox": [-123.0, 48.0, -122.0, 49.0],
        "datasets": [
            {"dataset_id": "1", "dataset_name": "metadata"},
            {"dataset_id": "2", "dataset_name": "point cloud"},
        ],
    }
    with pytest.raises(ValueError, match="confirmation"):
        pipeline.register_reviewed(
            None, row, metadata_id="1", point_id="2", archive=tmp_path
        )
    assert calls == []
    with pytest.raises(ValueError, match="outside"):
        pipeline.register_reviewed(
            None,
            row,
            metadata_id="1",
            point_id="2",
            confirm=True,
            archive=tmp_path,
        )
    assert calls == ["1"] and not list(tmp_path.glob("regional-*"))


def test_dnr_reviewed_archive_registration_preserves_public_provenance(
    tmp_path, monkeypatch
):
    from imagery import dnr_lidar_registration as pipeline
    from pyproj.crs import CompoundCRS

    laspy = pytest.importorskip("laspy")
    path = original(tmp_path)
    data = laspy.read(path)
    data.header = reconciled_header(
        data.header,
        CompoundCRS(
            name="Synthetic projected + vertical CRS",
            components=[CRS.from_epsg(32610), CRS.from_epsg(5703)],
        ),
    )
    valid = tmp_path / "valid.las"
    data.write(valid)
    raw = valid.read_bytes()
    metadata = b"<metadata><idinfo><timeperd><timeinfo><rngdates><begdate>20130326</begdate><enddate>20130416</enddate></rngdates></timeinfo><current>ground condition</current></timeperd></idinfo></metadata>"
    calls = []

    def download(session, row, dataset_id, output, **kwargs):
        assert kwargs["confirm"] is True
        calls.append(dataset_id)
        name, payload = (
            ("survey.xml", metadata) if dataset_id == "1" else ("tile.las", raw)
        )
        with zipfile.ZipFile(output, "w") as z:
            z.writestr(name, payload)
        return {
            "provider": "washington_dnr",
            "dataset_id": dataset_id,
            "sha256": sha256(output.read_bytes()).hexdigest(),
            "members": [
                {
                    "member": name,
                    "bytes": len(payload),
                    "sha256": sha256(payload).hexdigest(),
                }
            ],
        }

    monkeypatch.setattr(pipeline.dnr, "download", download)
    to_geo = Transformer.from_crs(32610, 4326, always_xy=True)
    bounds = to_geo.transform_bounds(500000.5, 5400000.5, 500008.5, 5400008.5)
    row = {
        "project": "Synthetic test survey",
        "requested_start": "2013-01-01",
        "requested_end": "2013-12-31",
        "bbox": list(bounds),
        "datasets": [
            {"dataset_id": "1", "dataset_name": "metadata"},
            {"dataset_id": "2", "dataset_name": "point cloud"},
        ],
    }
    root = tmp_path / "registry"
    result = pipeline.register_reviewed(
        None, row, metadata_id="1", point_id="2", confirm=True, archive=root
    )
    assert calls == ["1", "2"]
    provenance = result["public_acquisition_receipt"]
    assert provenance["native_member_sha256"] == [sha256(raw).hexdigest()]
    assert provenance["metadata_member_sha256"] == sha256(metadata).hexdigest()
    assert provenance["execution_authorized"] is False
    assert (root / result["id"] / "tile-0.las").read_bytes() == raw


def test_multitile_reviewed_crs_registry_and_mosaic_preserve_native_samples(
    tmp_path,
):
    from imagery.research_lidar_mosaic import crop_tiles

    laspy = pytest.importorskip("laspy")
    leftdir = tmp_path / "left"
    leftdir.mkdir()
    rightdir = tmp_path / "right"
    rightdir.mkdir()
    left = original(leftdir)
    right = original(rightdir)
    data = laspy.read(right)
    # Overlap one native grid column, but keep distinct pulse identities.
    data.x = np.asarray(data.x) + 8
    data.gps_time = np.asarray(data.gps_time) + 10000
    data.write(right)
    evidence1, review1 = review_fixture(leftdir, left)
    evidence2, review2 = review_fixture(rightdir, right)
    metadata = tmp_path / "survey.pdf"
    metadata.write_bytes(b"%PDF-1.4\nSynthetic test fixture.")
    dates = {
        "metadata_sha256": sha256(metadata.read_bytes()).hexdigest(),
        "start": "2013-03-26",
        "end": "2013-04-16",
        "evidence_locator": "Synthetic acquisition table page 1",
        "operator_confirmed": True,
    }
    root = tmp_path / "registry"
    start, end = date(2013, 1, 1), date(2013, 12, 31)
    geographic = Transformer.from_crs(32610, 4326, always_xy=True)
    bounds = geographic.transform_bounds(500000.5, 5400001, 500016.5, 5400008)
    with pytest.raises(ValueError, match="one explicit"):
        regional.register(
            metadata,
            [left, right],
            URL,
            confirm=True,
            archive=root,
            observation_review=dates,
            crs_reviews=[review1],
            crs_evidences=[evidence1],
        )
    doc = regional.register(
        metadata,
        [left, right],
        URL,
        confirm=True,
        archive=root,
        observation_review=dates,
        crs_reviews=[review1, review2],
        crs_evidences=[evidence1, evidence2],
        required_bbox=bounds,
        requested_interval=(start, end),
    )
    work = tmp_path / "work"
    work.mkdir()
    paths, receipt = regional.acquire(
        doc, bounds, start, end, work, archive=root
    )
    assert len(doc["crs_reviews"]) == 2
    assert [sha256(p.read_bytes()).hexdigest() for p in paths] == [
        review1["source_sha256"],
        review2["source_sha256"],
    ]
    resolutions = [
        regional.tile_resolution(doc, i, p, root / doc["id"])
        for i, p in enumerate(paths)
    ]
    main, bare, epsg, datum, n, g, merge = crop_tiles(
        paths, mapping(box(*bounds)), work, True, reconciliations=resolutions
    )
    assert epsg == 32610 and n >= 30 and 3 <= g < n
    assert merge["coordinate_normalization"][
        "reviewed_crs_reconciliation_applied"
    ]
    source = {
        row.tobytes() for p in paths for row in laspy.read(p).points.array
    }
    assert all(row.tobytes() in source for row in laspy.read(main).points.array)
    (root / doc["id"] / "crs-evidence-1").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="evidence changed"):
        regional.tile_resolution(doc, 1, paths[1], root / doc["id"])
