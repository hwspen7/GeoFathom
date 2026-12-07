"""Independent USGS TNM LAZ discovery with strict observation-time evidence.

Catalog publication timestamps and filenames never establish acquisition dates.
Only allowlisted USGS data and vendor metadata origins can be accessed.
"""
from datetime import date
from io import BytesIO
from pathlib import PurePosixPath
import hashlib
import json
import re
from urllib.parse import urlencode,urlsplit
from xml.etree import ElementTree as ET

from .research_acquisition import _stream,MAX_METADATA
from jobs.reproducibility import canonical_hash

API="https://tnmaccess.nationalmap.gov/api/v1/products"
DATA_PREFIXES={
    "rockyweb.usgs.gov":"/vdelivery/Datasets/Staged/Elevation/LPC/",
    "prd-tnm.s3.amazonaws.com":"/StagedProducts/Elevation/LPC/",
}
METADATA_PREFIXES={
    "thor-f5.er.usgs.gov":"/ngtoc/metadata/waf/elevation/lidar_point_cloud/",
    "rockyweb.usgs.gov":"/vdelivery/Datasets/Staged/Elevation/",
    "prd-tnm.s3.amazonaws.com":"/StagedProducts/Elevation/",
}

def trusted_url(value,prefixes,suffix):
    if not isinstance(value,str) or len(value)>2048:
        raise ValueError("Missing registered USGS source URL.")
    u=urlsplit(value)
    if (u.scheme!="https" or u.netloc not in prefixes or u.query or u.fragment
        or not u.path.startswith(prefixes.get(u.netloc,"!")) or not u.path.lower().endswith(suffix)
        or not re.fullmatch(r"/[A-Za-z0-9_./-]+",u.path)
        or any(part in ("",".","..") for part in u.path.split("/")[1:])):
        raise ValueError("USGS source URL outside registered origin or path.")
    return value

def describe_url(value):
    """Describe rejected public URL structure without credentials or query."""
    if not isinstance(value,str):return "missing"
    try:
        u=urlsplit(value)
        path=u.path[:350] if re.fullmatch(r"[A-Za-z0-9_./%-]*",u.path) else "[noncanonical path]"
        return f"scheme={u.scheme}, host={u.hostname}, path={path}, query_present={bool(u.query)}"
    except ValueError:return "malformed URL"


def registered_download(item):
    # TNM publishes multiple aliases for a download. Validate each alias,
    # do not let a stale primary link mask a valid registered alternative.
    urls=item.get("urls")
    fields=[("downloadLazURL",item.get("downloadLazURL")),
            ("downloadURL",item.get("downloadURL")),
            ("urls.LAZ",urls.get("LAZ") if isinstance(urls,dict) else None)]
    valid=set();rejected=[]
    for name,value in fields:
        if not value:continue
        try:valid.add(trusted_url(value,DATA_PREFIXES,".laz"))
        except ValueError:rejected.append(name+": "+describe_url(value))
    if not valid:
        raise ValueError("No registered LAZ download alias: "+"; ".join(rejected))
    # Equivalent mirror links must identify the same tile, never a different
    # scientific source. Prefer the registered Rockyweb origin when present.
    if len({PurePosixPath(urlsplit(u).path).stem for u in valid})!=1:
        raise ValueError("Conflicting USGS LAZ download identities.")
    return sorted(valid,key=lambda u:(urlsplit(u).hostname!="rockyweb.usgs.gov",u))[0]


def _bytes(session,url):
    buf=BytesIO()
    _stream(session,url,MAX_METADATA,buf)
    return buf.getvalue()

def _date(value):
    if not isinstance(value,str) or not re.fullmatch(r"[0-9]{8}",value):
        raise ValueError("Missing exact vendor observation date.")
    return date(int(value[:4]),int(value[4:6]),int(value[6:]))

def observation_interval(xml):
    # No DTD/entity expansion, no guessed publication or processing dates.
    if re.search(br"<!\s*(DOCTYPE|ENTITY)",xml,re.IGNORECASE):
        raise ValueError("Unsupported vendor metadata declaration.")
    root=ET.fromstring(xml)
    for node in root.iter():node.tag=node.tag.rsplit("}",1)[-1]
    time=root.find("./idinfo/timeperd")
    if time is None or "ground condition" not in (time.findtext("current") or "").casefold():
        raise ValueError("Vendor metadata does not establish ground observation time.")
    spans=[]
    for rng in time.findall("./timeinfo/rngdates"):
        spans.append((_date(rng.findtext("begdate")),_date(rng.findtext("enddate"))))
    for single in time.findall(".//sngdate"):
        day=_date(single.findtext("caldate"));spans.append((day,day))
    if not spans or any(a>b for a,b in spans):
        raise ValueError("Missing or inverted vendor observation interval.")
    return min(a for a,b in spans),max(b for a,b in spans)

def manifest(session,item,bbox,start,end):
    from intelligence.research_discovery import _bbox
    if item.get("format","").upper()!="LAZ":
        raise ValueError("USGS product is not a native LAZ.")
    href=registered_download(item)
    uid=PurePosixPath(urlsplit(href).path).stem
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,220}",uid) or ".." in uid:
        raise ValueError("Invalid USGS point cloud identity.")
    try:
        metadata=trusted_url(item.get("vendorMetaUrl"),METADATA_PREFIXES,".xml")
    except ValueError as error:
        raise ValueError("vendorMetaUrl: "+str(error)+" "+describe_url(item.get("vendorMetaUrl"))) from error
    meta_name=PurePosixPath(urlsplit(metadata).path).stem
    if meta_name not in (uid,uid+"_meta",uid+"_metadata"):
        raise ValueError("Vendor metadata does not identify the selected LAZ tile.")
    b=item["boundingBox"]
    w,s,e,n=_bbox([b["minX"],b["minY"],b["maxX"],b["maxY"]])
    aw,as_,ae,an=_bbox(bbox)
    if not (w<=aw<ae<=e and s<=as_<an<=n):
        raise ValueError("USGS tile metadata does not cover the original AOI.")
    xml=_bytes(session,metadata);lo,hi=observation_interval(xml)
    if not start<=lo<=hi<=end:
        raise ValueError("Vendor observation interval not fully inside approved dates.")
    result={"schema":"geofathom-usgs-tnm-lidar-1","collection":"usgs-tnm-laz",
            "item":uid,"role":"data","href":href,"quantity":"point_cloud",
            "start_datetime":lo.isoformat()+"T00:00:00Z","end_datetime":hi.isoformat()+"T23:59:59Z",
            "metadata_href":metadata,"metadata_sha256":hashlib.sha256(xml).hexdigest(),
            "bbox":[w,s,e,n],"time_semantics":"vendor_ground_condition_observation_interval",
            "qualification":"Vendor metadata and native bytes; independent accuracy not attested."}
    return {**result,"manifest_sha256":canonical_hash(result)}

def discover(session,bbox,start,end):
    from intelligence.research_discovery import _bbox
    w,s,e,n=_bbox(bbox)
    if e-w>3 or n-s>3:raise ValueError("USGS catalog AOI exceeds spatial budget.")
    query={"datasets":"Lidar Point Cloud (LPC)","prodFormats":"LAZ",
           "bbox":",".join(map(str,bbox)),"max":24,"outputFormat":"JSON"}
    doc=json.loads(_bytes(session,API+"?"+urlencode(query)))
    items=doc.get("items") if isinstance(doc,dict) else None
    if not isinstance(items,list) or len(items)>24:raise ValueError("Invalid or unbounded USGS product page.")
    candidates={};rejected=[]
    from .research_acquisition import PublicResponseError
    import httpx
    for item in items:
        try:
            row=manifest(session,item,bbox,start,end)
            candidates[row["item"]]={**row,"id":row["item"]}
        except (ValueError,KeyError,TypeError,AttributeError,ET.ParseError,httpx.HTTPError,PublicResponseError) as error:
            rejected.append({"id":str(item.get("sourceId","unknown"))[:100] if isinstance(item,dict) else None,
                             "reason":str(error)[:1800]})
    return {"candidates":list(candidates.values()),"rejected":rejected,
            "attempt":{"mode":"usgs_tnm_vendor_metadata","catalog_items":len(items),"exhaustive":False}}

def download(session,selected,bbox,start,end,path):
    result=discover(session,bbox,start,end)
    current=next((x for x in result["candidates"] if x["id"]==selected["id"]),None)
    if current!=selected:raise ValueError("USGS source manifest changed or is unavailable.")
    with path.open("xb") as output:
        count,digest=_stream(session,current["href"],128*1024**2,output)
    import laspy
    import numpy as np
    from scripts.research_public_sources import cloud_crs
    with laspy.open(path) as reader:
        h=reader.header
        cloud_crs(h)
        if not h.are_points_compressed or not 0<h.point_count<=100_000_000:
            raise ValueError("Unsupported native USGS point cloud header.")
        total=0
        for points in reader.chunk_iterator(100_000):
            if not all(np.isfinite(np.asarray(getattr(points,k))).all() for k in ("x","y","z")):
                raise ValueError("Nonfinite native USGS point coordinates.")
            total+=len(points)
        if total!=h.point_count:raise ValueError("Incomplete native USGS point cloud.")
    return {**current,"source_sha256":digest,"bytes":count,"native":{"points":total},"research_approval":False}
