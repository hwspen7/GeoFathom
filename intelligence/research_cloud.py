"""Project-scoped bounded point-cloud assets and scientific adapters.

Raw input bytes are stored transactionally, not exposed as arbitrary file
paths. A run verifies the exact source bytes and declared metric CRS/datum.
"""
import hashlib
import io
import math
import json
from pathlib import Path
from uuid import uuid4
import numpy as np
from storage.database import _connect,_required_project,StorageError
from analysis.lidar_science import MAX_BYTES,MAX_POINTS,read_cloud,metric_crs,analyze

TOOLS={"lidar_quality","lidar_geometry","lidar_canopy","lidar_surface_change"}
PAIRED={"lidar_canopy","lidar_surface_change"}


def _decode(raw,name,epsg):
    from importlib.util import find_spec
    if name.lower().endswith((".las",".laz")) and find_spec("laspy") is not None:
        from analysis.lidar_disk import read_compressed
        p,meta=read_compressed(io.BytesIO(raw),epsg,MAX_POINTS)
        return p
    return read_cloud(raw,name)[0]


def _schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS research_clouds (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        name TEXT NOT NULL, epsg INTEGER NOT NULL, datum TEXT NOT NULL, points INTEGER NOT NULL,
        sha256 TEXT NOT NULL, data BLOB NOT NULL)""")


def upload(project,raw,name,epsg,datum):
    if not raw or len(raw)>MAX_BYTES:raise ValueError("Research point cloud must be 1 byte–16 MiB.")
    name=Path(name).name[:160];datum=datum.strip()
    if not name.lower().endswith((".csv",".las",".laz")) or not 1<=len(datum)<=160:
        raise ValueError("Choose XYZ CSV or LAS/LAZ and declare the metric vertical datum.")
    metric_crs(epsg);xyz=_decode(raw,name,epsg)
    uid=str(uuid4());digest=hashlib.sha256(raw).hexdigest()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _required_project(conn,project);_schema(conn)
        count=conn.execute("SELECT COUNT(*) FROM research_clouds WHERE project_id=?",(project,)).fetchone()[0]
        if count>=8:raise ValueError("Research point-cloud catalog limit is eight files per project.")
        conn.execute("INSERT INTO research_clouds VALUES (?,?,?,?,?,?,?,?)",
                     (uid,project,name,epsg,datum,len(xyz),digest,raw))
    return {"id":uid,"name":name,"epsg":epsg,"datum":datum,"points":len(xyz),"sha256":digest}


def catalog(project):
    with _connect() as conn:
        _required_project(conn,project)
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_clouds'").fetchone():return []
        return [dict(row) for row in conn.execute("SELECT id,name,epsg,datum,points,sha256 FROM research_clouds WHERE project_id=? ORDER BY name,id",(project,))]


def load(project,uid):
    with _connect() as conn:
        _required_project(conn,project)
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_clouds'").fetchone():
            raise StorageError("Point cloud not found in project.")
        row=conn.execute("SELECT id,name,epsg,datum,points,sha256,data FROM research_clouds WHERE project_id=? AND id=?",(project,uid)).fetchone()
        if row is None:raise StorageError("Point cloud not found in project.")
        data=dict(row);raw=data.pop("data")
    if len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=data["sha256"]:
        raise ValueError("Point cloud bytes changed.")
    metric_crs(data["epsg"]);xyz=_decode(raw,data["name"],data["epsg"])
    if len(xyz)!=data["points"]:raise ValueError("Point cloud count changed.")
    return data,xyz


def crop(xyz,area,epsg):
    from shapely.geometry import shape
    from shapely.ops import transform
    from shapely import intersects_xy
    from pyproj import Transformer
    region=transform(Transformer.from_crs("EPSG:4326",epsg,always_xy=True).transform,shape(area))
    if not region.is_valid or region.is_empty:raise ValueError("Invalid projected cloud AOI.")
    return xyz[intersects_xy(region,xyz[:,0],xyz[:,1])]


def execute(project,payload,check):
    from analysis.lidar_science import _local_geometry
    op=payload["operation"];options=payload["options"]
    asset,xyz=load(project,payload["cloud"]["id"])
    if asset!=payload["cloud"]:raise ValueError("Cloud identity differs from approval.")
    p=crop(xyz,payload["geometry"],asset["epsg"])
    if not len(p):raise ValueError("No point-cloud returns within AOI.")
    check()
    result={"input_points":int(len(p)),"source_points":int(len(xyz)),
            "source_sha256":asset["sha256"],"horizontal_epsg":asset["epsg"],"vertical_datum":asset["datum"]}
    if op in PAIRED:
        reference,q=load(project,payload["reference_cloud"]["id"])
        if reference!=payload["reference_cloud"] or reference["epsg"]!=asset["epsg"] or reference["datum"]!=asset["datum"]:
            raise ValueError("Reference cloud identity or common CRS/datum mismatch.")
        q=crop(q,payload["geometry"],asset["epsg"])
        if not len(q):raise ValueError("No reference points within AOI.")
        result.update(reference_sha256=reference["sha256"],reference_points=int(len(q)),reference_source_points=reference["points"])
    if op=="lidar_quality":
        low=float(p[:,2].min());high=float(p[:,2].max())
        result.update(unique_points=int(len(np.unique(p,axis=0))),minimum_z_m=low,maximum_z_m=high,
                      median_z_m=float(np.median(p[:,2])),
                      warning="Observed XYZ returns only, operator-declared vertical datum; not a completeness or survey accuracy assessment.")
    elif op=="lidar_geometry":
        k=options["neighbors"]
        if len(p)*k>2_000_000:raise ValueError("Point neighborhood work budget exceeded.")
        geom=_local_geometry(p,k);good=np.isfinite(geom).all(axis=1)
        if not good.any():raise ValueError("No identifiable local point neighborhoods.")
        result.update(valid_neighborhoods=int(good.sum()),mean_roughness_m=float(np.mean(geom[good,3])),
                      mean_planarity=float(np.mean(geom[good,4])),
                      warning="Local PCA geometric statistics on identifiable native returns. Neighborhoods are not independent and edge support may be incomplete.")
    elif op=="lidar_canopy":
        output=analyze("canopy_structure",p,q,size=options["cell_size_m"],max_edge=options["max_ground_edge_m"],threshold=options["height_threshold_m"])
        result.update(output["metrics"],warning="Ground-normalized return statistics using supplied ground cloud and supported TIN interpolation only; not canopy areal cover, LAI or biomass.")
    elif op=="lidar_surface_change":
        output=analyze("surface_change",p,q,size=options["cell_size_m"])
        result.update(output["metrics"],warning="Shared XY-cell median surface differences; same CRS and vertical datum attested. No registration, uncertainty, or causal erosion attribution; volumes only over shared cells.")
    else:raise ValueError("Unknown cloud research tool.")
    check()
    return result
