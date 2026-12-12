"""Project-scoped bounded point-cloud assets and scientific adapters.

Raw input bytes are stored transactionally, not exposed as arbitrary file
paths. A run verifies the exact source bytes and declared metric CRS/datum.
"""

import hashlib
import io
import math
import json
from contextlib import contextmanager
from tempfile import TemporaryFile
from pathlib import Path
from uuid import uuid4
import numpy as np
from storage.database import _connect, _required_project, StorageError
from analysis.lidar_science import MAX_BYTES, MAX_POINTS, read_cloud, metric_crs, analyze

TOOLS = {
    "lidar_quality",
    "lidar_geometry",
    "lidar_canopy",
    "lidar_surface_change",
    "lidar_registration",
    "lidar_covariance_change",
    "lidar_stream_radius",
}
PAIRED = {
    "lidar_canopy",
    "lidar_surface_change",
    "lidar_registration",
    "lidar_covariance_change",
}
MAX_STREAM_UPLOAD = 128 * 1024 * 1024
MAX_PROJECT_BYTES = 512 * 1024 * 1024
# Separate resource class for exact native research operations. The legacy
# interactive/general-purpose point-cloud algorithms retain their own caps.
DENSE_TOOLS = {"lidar_quality", "lidar_geometry", "lidar_canopy"}
MAX_DENSE_POINTS = 500_000
MAX_DENSE_NEIGHBOR_WORK = MAX_DENSE_POINTS * 64


def dense_eligible(tools):
    return bool(set(tools) & DENSE_TOOLS) and set(tools) <= DENSE_TOOLS | {
        "lidar_stream_radius"
    }


def _decode(raw, name, epsg):
    from importlib.util import find_spec

    if (
        name.lower().endswith((".las", ".laz"))
        and find_spec("laspy") is not None
    ):
        from analysis.lidar_disk import read_compressed

        p, meta = read_compressed(io.BytesIO(raw), epsg, MAX_POINTS)
        return p
    return read_cloud(raw, name)[0]


def _schema(conn):
    conn.execute(
        """CREATE TABLE IF NOT EXISTS research_clouds (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        name TEXT NOT NULL, epsg INTEGER NOT NULL, datum TEXT NOT NULL, points INTEGER NOT NULL,
        sha256 TEXT NOT NULL, data BLOB NOT NULL)"""
    )


def upload(project, raw, name, epsg, datum):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Research point cloud must be 1 byte–16 MiB.")
    name = Path(name).name[:160]
    datum = datum.strip()
    if (
        not name.lower().endswith((".csv", ".las", ".laz"))
        or not 1 <= len(datum) <= 160
    ):
        raise ValueError(
            "Choose XYZ CSV or LAS/LAZ and declare the metric vertical datum."
        )
    metric_crs(epsg)
    xyz = _decode(raw, name, epsg)
    uid = str(uuid4())
    digest = hashlib.sha256(raw).hexdigest()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _required_project(conn, project)
        _schema(conn)
        count, total = conn.execute(
            "SELECT count(*),coalesce(sum(length(data)),0) FROM research_clouds WHERE project_id=?",
            (project,),
        ).fetchone()
        if count >= 8 or total + len(raw) > MAX_PROJECT_BYTES:
            raise ValueError(
                "Research point-cloud catalog limit is eight files per project."
            )
        conn.execute(
            "INSERT INTO research_clouds VALUES (?,?,?,?,?,?,?,?)",
            (uid, project, name, epsg, datum, len(xyz), digest, raw),
        )
    return {
        "id": uid,
        "name": name,
        "epsg": epsg,
        "datum": datum,
        "points": len(xyz),
        "sha256": digest,
    }


def upload_stream(project, stream, name, epsg, datum):
    """Persist large LAS/LAZ by incremental SQLite BLOB I/O; validate decoded count."""
    name = Path(name).name[:160]
    datum = datum.strip()
    if not name.lower().endswith((".las", ".laz")):
        return upload(project, stream.read(MAX_BYTES + 1), name, epsg, datum)
    if not 1 <= len(datum) <= 160:
        raise ValueError("Declare vertical datum.")
    from analysis.lidar_disk import _laspy, _metadata, _points, MAX_STREAM_POINTS, CHUNK

    metric_crs(epsg)
    laspy = _laspy()
    with TemporaryFile("w+b") as tmp:
        digest = hashlib.sha256()
        size = 0
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_STREAM_UPLOAD:
                raise ValueError("LAS/LAZ research upload exceeds 128 MiB.")
            digest.update(block)
            tmp.write(block)
        if not size:
            raise ValueError("Empty cloud file.")
        tmp.seek(0)
        try:
            with laspy.open(tmp, closefd=False) as reader:
                _metadata(reader.header, epsg)
                declared = int(reader.header.point_count)
                if not 0 < declared <= MAX_STREAM_POINTS:
                    raise ValueError("LAS/LAZ point limit is 10 million.")
                count = sum(
                    len(_points(record))
                    for record in reader.chunk_iterator(CHUNK)
                )
                if count != declared:
                    raise ValueError("LAS/LAZ count mismatch.")
        except (
            laspy.errors.LaspyException,
            OSError,
            EOFError,
            RuntimeError,
        ) as error:
            raise ValueError("LAS/LAZ decode failed: " + str(error)) from error
        tmp.seek(0)
        uid = str(uuid4())
        checksum = digest.hexdigest()
        with _connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            _required_project(conn, project)
            _schema(conn)
            n, total = conn.execute(
                "SELECT count(*),coalesce(sum(length(data)),0) FROM research_clouds WHERE project_id=?",
                (project,),
            ).fetchone()
            if n >= 8 or total + size > MAX_PROJECT_BYTES:
                raise ValueError("Project point-cloud storage budget exceeded.")
            cur = conn.execute(
                "INSERT INTO research_clouds VALUES (?,?,?,?,?,?,?,zeroblob(?))",
                (uid, project, name, epsg, datum, count, checksum, size),
            )
            with conn.blobopen(
                "research_clouds", "data", cur.lastrowid
            ) as dest:
                while True:
                    block = tmp.read(1024 * 1024)
                    if not block:
                        break
                    dest.write(block)
        return {
            "id": uid,
            "name": name,
            "epsg": epsg,
            "datum": datum,
            "points": count,
            "sha256": checksum,
        }


@contextmanager
def snapshot(project, uid, check=lambda: None):
    """Copy approved bytes under a read snapshot, without a large Python BLOB."""
    with TemporaryFile("w+b") as tmp:
        with _connect() as conn:
            conn.execute("BEGIN")
            _required_project(conn, project)
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_clouds'"
            ).fetchone():
                raise StorageError("Point cloud not found in project.")
            row = conn.execute(
                "SELECT rowid,id,name,epsg,datum,points,sha256,length(data) AS size FROM research_clouds WHERE project_id=? AND id=?",
                (project, uid),
            ).fetchone()
            if row is None:
                raise StorageError("Point cloud not found in project.")
            asset = dict(row)
            rowid = asset.pop("rowid")
            size = asset.pop("size")
            if not 0 < size <= MAX_STREAM_UPLOAD:
                raise ValueError("Invalid cloud snapshot size.")
            digest = hashlib.sha256()
            with conn.blobopen(
                "research_clouds", "data", rowid, readonly=True
            ) as source:
                remaining = size
                while remaining:
                    check()
                    block = source.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError("Truncated cloud snapshot.")
                    digest.update(block)
                    tmp.write(block)
                    remaining -= len(block)
            if digest.hexdigest() != asset["sha256"]:
                raise ValueError("Point cloud bytes changed.")
        metric_crs(asset["epsg"])
        tmp.seek(0)
        yield asset, tmp


def approved_asset(project, uid, streaming=False, dense=False):
    with snapshot(project, uid) as (asset, stream):
        if streaming:
            if not asset["name"].lower().endswith((".las", ".laz")):
                raise ValueError("Streaming requires LAS/LAZ.")
        elif dense and asset["name"].lower().endswith((".las", ".laz")):
            if (
                asset["points"] > MAX_DENSE_POINTS
                or stream.seek(0, 2) > MAX_STREAM_UPLOAD
            ):
                raise ValueError(
                    "Exact dense native research cloud exceeds the bounded point or byte budget."
                )
        elif asset["points"] > MAX_POINTS or stream.seek(0, 2) > MAX_BYTES:
            raise ValueError("Use lidar_stream_radius for large point clouds.")
        return asset


def catalog(project):
    with _connect() as conn:
        _required_project(conn, project)
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_clouds'"
        ).fetchone():
            return []
        return [
            dict(row)
            for row in conn.execute(
                "SELECT id,name,epsg,datum,points,sha256 FROM research_clouds WHERE project_id=? ORDER BY name,id",
                (project,),
            )
        ]


def load(project, uid, *, dense=False, check=lambda: None):
    with snapshot(project, uid, check) as (data, stream):
        if dense and data["name"].lower().endswith((".las", ".laz")):
            from analysis.lidar_disk import _laspy, _metadata, _points, CHUNK

            n = data["points"]
            if not 0 < n <= MAX_DENSE_POINTS:
                raise ValueError(
                    "Exact dense native research point budget exceeded."
                )
            xyz = np.empty((n, 3), dtype=np.float64)
            count = 0
            laspy = _laspy()
            with laspy.open(stream, closefd=False) as reader:
                _metadata(reader.header, data["epsg"])
                if reader.header.point_count != n:
                    raise ValueError("Point cloud count changed.")
                for records in reader.chunk_iterator(CHUNK):
                    check()
                    part = _points(records)
                    if count + len(part) > n:
                        raise ValueError("Point cloud count changed.")
                    xyz[count : count + len(part)] = part
                    count += len(part)
            if count != n:
                raise ValueError("Point cloud count changed.")
            return data, xyz
        if data["points"] > MAX_POINTS:
            raise ValueError("Use lidar_stream_radius for large point clouds.")
        raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Use lidar_stream_radius for large point clouds.")
        xyz = _decode(raw, data["name"], data["epsg"])
        if len(xyz) != data["points"]:
            raise ValueError("Point cloud count changed.")
        return data, xyz


def crop(xyz, area, epsg):
    from shapely.geometry import shape
    from shapely.ops import transform
    from shapely import intersects_xy
    from pyproj import Transformer

    region = transform(
        Transformer.from_crs("EPSG:4326", epsg, always_xy=True).transform,
        shape(area),
    )
    if not region.is_valid or region.is_empty:
        raise ValueError("Invalid projected cloud AOI.")
    return xyz[intersects_xy(region, xyz[:, 0], xyz[:, 1])]


def execute(project, payload, check):
    from analysis.lidar_science import _local_geometry

    op = payload["operation"]
    options = payload["options"]
    if op == "lidar_stream_radius":
        from analysis.lidar_disk import _laspy, _metadata, _points, CHUNK
        from analysis.lidar_tiles import tiled_radius_summary

        with snapshot(project, payload["cloud"]["id"], check) as (
            asset,
            stream,
        ):
            if asset != payload["cloud"]:
                raise ValueError("Cloud identity differs from approval.")
            laspy = _laspy()
            count = 0
            try:
                with laspy.open(stream, closefd=False) as reader:
                    _metadata(reader.header, asset["epsg"])

                    def chunks():
                        nonlocal count
                        for record in reader.chunk_iterator(CHUNK):
                            check()
                            xyz = _points(record)
                            count += len(xyz)
                            yield crop(xyz, payload["geometry"], asset["epsg"])

                    _, metrics = tiled_radius_summary(
                        chunks(),
                        options["tile_width_m"],
                        options["radius_m"],
                        check=check,
                    )
            except (
                laspy.errors.LaspyException,
                OSError,
                EOFError,
                RuntimeError,
            ) as error:
                raise ValueError(
                    "Streaming cloud failed: " + str(error)
                ) from error
            if count != asset["points"]:
                raise ValueError("Streamed source count changed.")
        return {
            **metrics,
            "source_points": count,
            "source_sha256": asset["sha256"],
            "horizontal_epsg": asset["epsg"],
            "vertical_datum": asset["datum"],
            "warning": "Exact AOI-cropped point neighborhoods with complete tile halos within selected AOI; outside returns and boundary correction excluded.",
        }
    dense = op in DENSE_TOOLS
    asset, xyz = load(project, payload["cloud"]["id"], dense=dense, check=check)
    if asset != payload["cloud"]:
        raise ValueError("Cloud identity differs from approval.")
    p = crop(xyz, payload["geometry"], asset["epsg"])
    if not len(p):
        raise ValueError("No point-cloud returns within AOI.")
    check()
    result = {
        "input_points": int(len(p)),
        "source_points": int(len(xyz)),
        "source_sha256": asset["sha256"],
        "horizontal_epsg": asset["epsg"],
        "vertical_datum": asset["datum"],
    }
    if op in PAIRED:
        reference, q = load(
            project, payload["reference_cloud"]["id"], dense=dense, check=check
        )
        if (
            reference != payload["reference_cloud"]
            or reference["epsg"] != asset["epsg"]
            or reference["datum"] != asset["datum"]
        ):
            raise ValueError(
                "Reference cloud identity or common CRS/datum mismatch."
            )
        q = crop(q, payload["geometry"], asset["epsg"])
        if not len(q):
            raise ValueError("No reference points within AOI.")
        result.update(
            reference_sha256=reference["sha256"],
            reference_points=int(len(q)),
            reference_source_points=reference["points"],
        )
    if op == "lidar_quality":
        from .research_figure_renderers import capture_histogram, capture_cloud

        result["cloud_figure_data"] = {
            "elevation": capture_histogram(p[:, 2]),
            "point_map": capture_cloud(p, asset["epsg"]),
        }
        low = float(p[:, 2].min())
        high = float(p[:, 2].max())
        result.update(
            unique_points=int(len(np.unique(p, axis=0))),
            minimum_z_m=low,
            maximum_z_m=high,
            median_z_m=float(np.median(p[:, 2])),
            warning="Observed XYZ returns only, operator-declared vertical datum; not a completeness or survey accuracy assessment.",
        )
    elif op == "lidar_geometry":
        k = options["neighbors"]
        if len(p) * k > MAX_DENSE_NEIGHBOR_WORK:
            raise ValueError("Point neighborhood work budget exceeded.")
        geom = _local_geometry(p, k, check=check)
        good = np.isfinite(geom).all(axis=1)
        if not good.any():
            raise ValueError("No identifiable local point neighborhoods.")
        from .research_figure_renderers import capture_histogram

        result["cloud_figure_data"] = {
            "roughness": capture_histogram(geom[good, 3])
        }
        result.update(
            valid_neighborhoods=int(good.sum()),
            mean_roughness_m=float(np.mean(geom[good, 3])),
            mean_planarity=float(np.mean(geom[good, 4])),
            warning="Local PCA geometric statistics on identifiable native returns. Neighborhoods are not independent and edge support may be incomplete.",
        )
    elif op == "lidar_canopy":
        # The research tool publishes summary statistics, not the interactive
        # endpoint's full per-cell CSV. Preserve its exact population and
        # avoid materializing unused per-cell quantile tables.
        from analysis.lidar_science import _ground

        ground = _ground(p, q, options["max_ground_edge_m"], check=check)
        height = p[:, 2] - ground
        valid = np.isfinite(height)
        if not valid.any():
            raise ValueError("No supported ground-normalized returns.")
        h = height[valid]
        size = options["cell_size_m"]
        threshold = options["height_threshold_m"]
        cells = np.unique(
            np.floor(p[valid, :2] / size).astype(np.int64), axis=0
        )
        result.update(
            supported_returns=int(valid.sum()),
            unsupported_returns=int((~valid).sum()),
            negative_height_returns=int((h < 0).sum()),
            occupied_cells=len(cells),
            height_threshold_m=threshold,
            return_fraction_above_threshold=float(np.mean(h > threshold)),
            warning="Ground-normalized return statistics using supplied ground cloud and supported TIN interpolation only; not canopy areal cover, LAI or biomass.",
        )
    elif op == "lidar_registration":
        from analysis.lidar_advanced import register
        from scipy.spatial import cKDTree

        if len(p) * options["max_iterations"] > 5_000_000:
            raise ValueError("Registration work budget exceeded.")
        before, _ = cKDTree(q).query(p)
        before_rmse = float(np.sqrt(np.mean(before**2)))
        table, meta = register(
            p,
            q,
            options["max_distance_m"],
            options["trim_fraction"],
            options["max_iterations"],
            options["tolerance_m"],
        )
        if not meta["inlier_points"]:
            raise ValueError("Registration found no inliers.")
        result.update(
            meta,
            before_rmse_m=before_rmse,
            after_rmse_m=float(np.sqrt(np.mean(table[:, 3] ** 2))),
            warning="Trimmed rigid point-to-point ICP, identity initialization and common metric datum. No independent control points; no registration accuracy certification.",
        )
    elif op == "lidar_covariance_change":
        from analysis.lidar_science import _groups
        from analysis.lidar_covariance import covariance_change

        _, inverse, counts = _groups(q, options["cell_size_m"], 3)
        cores = np.column_stack(
            [np.bincount(inverse, weights=q[:, j]) / counts for j in range(3)]
        )
        table, meta = covariance_change(
            p,
            q,
            cores,
            options["neighbors"],
            options["radius_m"],
            options["half_depth_m"],
            options["horizontal_sigma_m"],
            options["vertical_sigma_m"],
            options["registration_sigma_m"],
            options["minimum_neighbors"],
        )
        if not meta["tested_cores"]:
            raise ValueError("No identifiable covariance-change cores.")
        result.update(
            meta,
            core_count=len(cores),
            warning="Conditional anisotropic instrumental and normal covariance propagation; independent returns, fixed registration and BY correction, not external accuracy.",
        )
    elif op == "lidar_surface_change":
        output = analyze("surface_change", p, q, size=options["cell_size_m"])
        result.update(
            output["metrics"],
            warning="Shared XY-cell median surface differences; same CRS and vertical datum attested. No registration, uncertainty, or causal erosion attribution; volumes only over shared cells.",
        )
    else:
        raise ValueError("Unknown cloud research tool.")
    check()
    return result
