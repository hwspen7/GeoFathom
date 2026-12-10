"""Reviewed DNR archive acquisition into the production regional registry.

This is an administrative workflow, not an Agent tool. It never admits
unverified project labels, missing vertical CRS, or guessed CRS corrections.
"""
import argparse
from datetime import date
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import hashlib
import zipfile

from . import dnr_lidar_sources as dnr
from . import regional_lidar_sources as regional
from .research_acquisition import client
from .research_lidar_mosaic import MAX_TILES,MAX_AGGREGATE_BYTES


def extract_member(archive,row,destination):
    """Copy one previously validated archive member to a controlled filename."""
    with zipfile.ZipFile(archive) as z:
        info=z.getinfo(row["member"])
        if info.file_size!=row["bytes"]:
            raise ValueError("DNR member size changed after validation.")
        checksum=hashlib.sha256();size=0
        with z.open(info) as src, destination.open("xb") as dst:
            while block:=src.read(1024**2):
                size+=len(block)
                if size>row["bytes"]:raise ValueError("DNR member exceeds reviewed size.")
                checksum.update(block);dst.write(block)
        if size!=row["bytes"] or checksum.hexdigest()!=row["sha256"]:
            raise ValueError("DNR member differs from archive receipt.")
    return destination


def register_reviewed(session,reviewed,*,metadata_id,point_id,confirm=False,
                      metadata_member=None,observation_review=None,
                      crs_review=None,crs_evidence=None,archive=None):
    if confirm is not True:
        raise ValueError("Explicit operator confirmation of DNR survey association required.")
    start,end=date.fromisoformat(reviewed["requested_start"]),date.fromisoformat(reviewed["requested_end"])
    selected={str(d["dataset_id"]):d for d in reviewed["datasets"]}
    metadata_id,point_id=str(metadata_id),str(point_id)
    if (selected.get(metadata_id,{}).get("dataset_name")!="metadata" or
        selected.get(point_id,{}).get("dataset_name")!="point cloud"):
        raise ValueError("Reviewed DNR metadata and native dataset IDs required.")
    root=Path(archive) if archive is not None else regional.root()
    root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".dnr-import-",dir=root) as work:
        work=Path(work)
        meta_zip=work/"metadata.zip";native_zip=work/"native.zip"
        meta=dnr.download(session,reviewed,metadata_id,meta_zip,confirm=True)
        members=[r for r in meta["members"] if
                 PurePosixPath(r["member"]).suffix.lower()==(".pdf" if observation_review is not None else ".xml")]
        if metadata_member is not None:
            members=[r for r in members if r["member"]==metadata_member]
        if len(members)!=1:
            raise ValueError("A unique authoritative FGDC XML or explicitly reviewed vendor PDF is required.")
        row=members[0]
        limit=regional.MAX_REVIEWED_METADATA if observation_review is not None else regional.MAX_METADATA
        if row["bytes"]>limit:raise ValueError("DNR metadata exceeds registry budget.")
        metadata=extract_member(meta_zip,row,work/("vendor"+PurePosixPath(row["member"]).suffix.lower()))
        lo,hi=regional._observation_dates(metadata.read_bytes(),observation_review,row["sha256"])
        if not start<=lo<=hi<=end:
            raise ValueError("DNR acquisition dates are outside the approved interval.")
        native=dnr.download(session,reviewed,point_id,native_zip,confirm=True)
        if not 1<=len(native["members"])<=MAX_TILES or sum(x["bytes"] for x in native["members"])>MAX_AGGREGATE_BYTES:
            raise ValueError("DNR native tile set exceeds regional registry limits.")
        paths=[extract_member(native_zip,x,work/("native-"+str(i)+PurePosixPath(x["member"]).suffix.lower()))
               for i,x in enumerate(native["members"])]
        provenance={"provider":dnr.PROVIDER,"reviewed_project":reviewed,
                    "metadata_archive":meta,"native_archive":native,
                    "metadata_member_sha256":row["sha256"],
                    "native_member_sha256":sorted(x["sha256"] for x in native["members"]),
                    "execution_authorized":False}
        return regional.register(metadata,paths,dnr.BASE,confirm=True,archive=root,
            observation_review=observation_review,crs_review=crs_review,crs_evidence=crs_evidence,
            required_bbox=reviewed["bbox"],requested_interval=(start,end),
            acquisition_receipt=provenance)


def read_review(path):
    if path is None:return None
    if not 0<path.stat().st_size<=512*1024:raise ValueError("Review file exceeds byte budget.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",type=Path,required=True,help="Agent source-preview.json containing DNR provider diagnostics")
    p.add_argument("--project",required=True)
    p.add_argument("--metadata-id",required=True)
    p.add_argument("--point-id",required=True)
    p.add_argument("--metadata-member")
    p.add_argument("--observation-review",type=Path)
    p.add_argument("--crs-review",type=Path)
    p.add_argument("--crs-evidence",type=Path)
    p.add_argument("--confirm-provider-association",action="store_true")
    args=p.parse_args()
    preview=read_review(args.preview)
    matches=[row for action in preview["actions"] if action["mode"]=="native_lidar"
             for diagnostic in action.get("provider_diagnostics",[]) if diagnostic.get("provider")==dnr.PROVIDER
             for row in diagnostic.get("projects",[]) if row["project"]==args.project]
    if len(matches)!=1:raise ValueError("Expected exactly one reviewed DNR project in source preview.")
    row=matches[0]
    identity=preview["identity"]
    if (row["bbox"]!=preview["bbox"] or row["requested_start"]!=identity["lidar_start"]
        or row["requested_end"]!=identity["lidar_end"]):
        raise ValueError("DNR project review differs from original scientific request.")
    with client() as session:
        result=register_reviewed(session,row,metadata_id=args.metadata_id,point_id=args.point_id,
            confirm=args.confirm_provider_association,metadata_member=args.metadata_member,
            observation_review=read_review(args.observation_review),
            crs_review=read_review(args.crs_review),crs_evidence=args.crs_evidence)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":main()
