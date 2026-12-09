"""Operator-reviewed regional native survey archive, separate from online catalog proof.

The administrator registers original vendor files and authoritative FGDC
ground-observation metadata. The provider association is explicitly attested
by the operator, not independently verified online. Public requests can
select only immutable registered entries, never arbitrary local paths.
"""
import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
import hashlib
import json
import os
import re

from shapely.geometry import box
from shapely.ops import unary_union
from jobs.reproducibility import canonical_hash
from .cache_integrity import plain
from .usgs_lidar_sources import observation_interval,NATIVE_LAZ_MAX_BYTES
from .research_lidar_mosaic import MAX_TILES,MAX_AGGREGATE_BYTES,MAX_NATIVE_POINTS

SCHEMA="geofathom-regional-native-lidar-1"
MAX_ENTRIES=32
MAX_METADATA=2*1024**2
PROVIDERS={"lidarportal.dnr.wa.gov":"washington_dnr",
           "pugetsoundlidar.ess.washington.edu":"puget_sound_lidar_consortium"}


def root():
    from .store import imagery_dir
    return imagery_dir()/".regional-native-lidar"


def source_provider(url):
    u=urlsplit(url)
    if u.scheme!="https" or u.netloc not in PROVIDERS or u.fragment or len(url)>1024:
        raise ValueError("Regional survey source must identify a registered official portal.")
    if u.query and not (u.netloc=="lidarportal.dnr.wa.gov" and u.path=="/download" and re.fullmatch(r"ids=[0-9]+(?:,[0-9]+){0,3}",u.query)):
        raise ValueError("Unregistered regional source query.")
    return PROVIDERS[u.netloc]


def digest(path,limit):
    if not plain(path,"file") or not 0<path.stat().st_size<=limit:
        raise ValueError("Regional source file missing or exceeds byte budget.")
    checksum=hashlib.sha256();count=0
    with path.open("rb") as src:
        while block:=src.read(1024**2):
            count+=len(block)
            if count>limit:raise ValueError("Regional source exceeds byte budget.")
            checksum.update(block)
    return count,checksum.hexdigest()


def native_header(path,*,decode=False):
    import laspy
    import numpy as np
    from pyproj import Transformer
    from .research_lidar_crs import metric_lattice
    with laspy.open(path) as reader:
        h=reader.header;lattice=metric_lattice(h)
        if not 0<h.point_count<=100_000_000 or h.point_format.id in (4,5,9,10):
            raise ValueError("Unsupported regional native point format or count.")
        if not np.isfinite(h.mins).all() or not np.isfinite(h.maxs).all():
            raise ValueError("Invalid native regional bounds.")
        trans=Transformer.from_crs(lattice.source_horizontal,4326,always_xy=True)
        bounds=trans.transform_bounds(float(h.mins[0]),float(h.mins[1]),float(h.maxs[0]),float(h.maxs[1]),densify_pts=21,errcheck=True)
        if not -180<=bounds[0]<bounds[2]<=180 or not -90<=bounds[1]<bounds[3]<=90:
            raise ValueError("Invalid regional geographic bounds.")
        if decode:
            count=0
            for points in reader.chunk_iterator(100000):
                if not all(np.isfinite(np.asarray(getattr(points,k))).all() for k in ("x","y","z")):
                    raise ValueError("Nonfinite regional native coordinates.")
                count+=len(points)
            if count!=h.point_count:raise ValueError("Incomplete regional native point cloud.")
        return {"points":int(h.point_count),"bbox":list(bounds),"crs_wkt":h.parse_crs().to_wkt(),
                "horizontal_epsg":lattice.source_horizontal.to_epsg(),
                "vertical_crs":lattice.source_vertical.name}


def _copy(source,target,size,checksum):
    from .usgs_lidar_sources import _copy_verified
    _copy_verified(source,target,size,checksum)


def register(metadata,tiles,source_url,*,confirm=False,archive=None):
    if confirm is not True:raise ValueError("Explicit operator confirmation of provider/file/metadata association required.")
    provider=source_provider(source_url)
    if not 1<=len(tiles)<=MAX_TILES:raise ValueError("Register one to four original survey tiles.")
    archive=Path(archive) if archive is not None else root()
    archive.mkdir(parents=True,exist_ok=True)
    if not plain(archive,"directory"):raise ValueError("Invalid regional archive root.")
    metadata=Path(metadata);msize,mhash=digest(metadata,MAX_METADATA)
    raw=metadata.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=mhash:raise ValueError("Regional metadata changed.")
    lo,hi=observation_interval(raw)
    if (hi-lo).days>366:raise ValueError("Regional metadata exceeds approved survey interval budget.")
    lock=archive/".register-lock"
    lock.mkdir()
    try:
        with TemporaryDirectory(prefix=".pending-",dir=archive) as work:
            staged=Path(work)/"entry";staged.mkdir();rows=[]
            for index,source in enumerate(tiles):
                source=Path(source)
                if source.suffix.lower() not in (".las",".laz"):raise ValueError("Only original LAS/LAZ tiles may be registered.")
                size,sha=digest(source,NATIVE_LAZ_MAX_BYTES)
                filename=f"tile-{index}"+source.suffix.lower()
                target=staged/filename;_copy(source,target,size,sha)
                header=native_header(target,decode=True)
                rows.append({"file":filename,"original_name":source.name,"bytes":size,"sha256":sha,**header})
            if len({r["sha256"] for r in rows})!=len(rows):
                raise ValueError("Duplicate regional tile bytes.")
            if len({r["crs_wkt"] for r in rows})!=1:
                raise ValueError("Regional tiles must share a native coordinate system.")
            if sum(r["bytes"] for r in rows)>MAX_AGGREGATE_BYTES or sum(r["points"] for r in rows)>MAX_NATIVE_POINTS:
                raise ValueError("Aggregate regional source budget exceeded.")
            geom=unary_union([box(*r["bbox"]) for r in rows])
            record={"schema":SCHEMA,"collection":"regional-native-lidar","quantity":"point_cloud",
                "provider":provider,"source_url":source_url,"metadata_sha256":mhash,"metadata_bytes":msize,
                "start_datetime":str(lo)+"T00:00:00Z","end_datetime":str(hi)+"T23:59:59Z",
                "tiles":rows,"bbox":list(geom.bounds),
                "source_association":"explicit_operator_attestation",
                "qualification":"Operator-supplied original survey bytes and vendor metadata; not independently verified online."}
            record["id"]="regional-"+canonical_hash(record)[:32]
            record["manifest_sha256"]=canonical_hash(record)
            dest=archive/record["id"]
            if dest.exists():raise FileExistsError("Regional survey already registered.")
            if sum(1 for p in archive.iterdir() if p.name.startswith("regional-"))>=MAX_ENTRIES:
                raise ValueError("Regional survey registry capacity reached.")
            (staged/"metadata.xml").write_bytes(raw)
            (staged/"manifest.json").write_text(json.dumps(record,allow_nan=False,sort_keys=True),encoding="utf-8")
            os.rename(staged,dest)
            return record
    finally:lock.rmdir()


def _record(entry):
    if not plain(entry,"directory") or not re.fullmatch(r"regional-[0-9a-f]{32}",entry.name):
        raise ValueError("Invalid regional registry entry.")
    path=entry/"manifest.json"
    if not plain(path,"file") or not 0<path.stat().st_size<=256*1024:
        raise ValueError("Invalid regional manifest.")
    row=json.loads(path.read_text(encoding="utf-8"))
    core={k:v for k,v in row.items() if k!="manifest_sha256"}
    if (row.get("schema")!=SCHEMA or row.get("id")!=entry.name or
        row.get("manifest_sha256")!=canonical_hash(core) or
        row.get("provider")!=source_provider(row["source_url"]) or
        row.get("source_association")!="explicit_operator_attestation"):
        raise ValueError("Regional manifest identity changed.")
    identity={k:v for k,v in core.items() if k!="id"}
    if row["id"]!="regional-"+canonical_hash(identity)[:32]:
        raise ValueError("Regional manifest content changed.")
    if not 1<=len(row["tiles"])<=MAX_TILES:
        raise ValueError("Invalid regional tile count.")
    for i,tile in enumerate(row["tiles"]):
        if tile["file"] not in (f"tile-{i}.las",f"tile-{i}.laz"):
            raise ValueError("Invalid regional tile path.")
    return row


def discover(bbox,start,end,*,archive=None):
    archive=Path(archive) if archive is not None else root()
    if not plain(archive,"directory"):return []
    target=box(*bbox);rows=[]
    for entry in sorted(archive.glob("regional-*"))[:MAX_ENTRIES]:
        try:
            row=_record(entry)
            if not start<=date.fromisoformat(row["start_datetime"][:10])<=date.fromisoformat(row["end_datetime"][:10])<=end:
                continue
            if unary_union([box(*t["bbox"]) for t in row["tiles"]]).covers(target):rows.append(row)
        except (ValueError,OSError,KeyError,TypeError):continue
    return rows[:3]


def acquire(approved,bbox,start,end,folder,*,archive=None):
    archive=Path(archive) if archive is not None else root()
    if approved not in discover(bbox,start,end,archive=archive):
        raise ValueError("Reviewed regional source is no longer registered.")
    entry=archive/approved["id"]
    size,sha=digest(entry/"metadata.xml",MAX_METADATA)
    if (size,sha)!=(approved["metadata_bytes"],approved["metadata_sha256"]):
        raise ValueError("Regional survey metadata changed.")
    if observation_interval((entry/"metadata.xml").read_bytes())!=(date.fromisoformat(approved["start_datetime"][:10]),date.fromisoformat(approved["end_datetime"][:10])):
        raise ValueError("Regional observation dates changed.")
    paths=[]
    for tile in approved["tiles"]:
        source=entry/tile["file"];target=Path(folder)/tile["file"]
        _copy(source,target,tile["bytes"],tile["sha256"])
        actual=native_header(target,decode=True)
        if any(tile[k]!=v for k,v in actual.items()):
            raise ValueError("Regional native point metadata changed.")
        paths.append(target)
    return paths,{"manifest":approved,"research_approval":False,"source_association":"explicit_operator_attestation",
                  "qualification":"Registered original bytes rehashed and fully decoded; independent online source identity not attested."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata",type=Path,required=True)
    parser.add_argument("--tile",type=Path,action="append",required=True)
    parser.add_argument("--source-url",required=True)
    parser.add_argument("--confirm-provider-association",action="store_true")
    args=parser.parse_args()
    print(json.dumps(register(args.metadata,args.tile,args.source_url,confirm=args.confirm_provider_association),indent=2))


if __name__=="__main__":main()
