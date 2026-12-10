"""Explicit, file-bound CRS reconciliation for historical LiDAR.

This is an operator-reviewed metadata correction, not an automatic CRS
inference. Original coordinates and source bytes must remain unchanged.
The review is never accepted from an LLM or a public source request.
"""
import hashlib
import re
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

from pyproj import CRS
from pyproj.crs import CompoundCRS

MAX_EVIDENCE_BYTES=8*1024**2
KEYS={"source_sha256","evidence_sha256","evidence_url","evidence_locator",
      "horizontal_epsg","vertical_epsg","original_crs_wkt","operator_confirmed"}


def file_digest(path,limit):
    path=Path(path)
    if not path.is_file() or path.is_symlink() or not 0<path.stat().st_size<=limit:
        raise ValueError("CRS review evidence is missing or outside the byte budget.")
    h=hashlib.sha256();size=0
    with path.open("rb") as src:
        while block:=src.read(1024**2):
            size+=len(block)
            if size>limit:raise ValueError("CRS review evidence exceeds byte budget.")
            h.update(block)
    return h.hexdigest()


def reviewed_crs(review,source_sha256,evidence_sha256,header,provider):
    """Validate exact reviewed source, evidence identity and CRS definitions.

    The operator attests that the cited authoritative material describes the
    actual archived file, not simply another survey or a general standard.
    """
    if not isinstance(review,dict) or set(review)!=KEYS or review["operator_confirmed"] is not True:
        raise ValueError("Explicit file-level CRS review and operator confirmation required.")
    for key,expected in (("source_sha256",source_sha256),("evidence_sha256",evidence_sha256)):
        if not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected) or review[key]!=expected:
            raise ValueError("CRS review is not bound to the exact original file and evidence.")
    from .regional_lidar_sources import source_provider
    if source_provider(review["evidence_url"])!=provider:
        raise ValueError("CRS review evidence must identify the registered survey provider.")
    locator=review["evidence_locator"]
    if not isinstance(locator,str) or not 12<=len(locator)<=2000 or not locator.strip():
        raise ValueError("CRS review needs a precise authoritative evidence locator.")
    embedded=header.parse_crs()
    actual=embedded.to_wkt() if embedded else None
    if actual!=review["original_crs_wkt"]:
        raise ValueError("Original embedded CRS changed since review.")
    codes=[review["horizontal_epsg"],review["vertical_epsg"]]
    if any(type(c) is not int or c<=0 for c in codes):
        raise ValueError("Explicit authoritative horizontal and vertical EPSG codes required.")
    h,v=(CRS.from_epsg(c) for c in codes)
    if (not h.is_projected or len(h.axis_info)!=2 or
        {a.direction for a in h.axis_info}!={"east","north"} or not v.is_vertical
        or len(v.axis_info)!=1 or v.axis_info[0].direction!="up"):
        raise ValueError("CRS review requires a projected horizontal and up-positive vertical CRS.")
    return CompoundCRS(name=h.name+" + "+v.name,components=[h,v])


def reconciled_header(header,crs):
    """Create a header view for validation/crop only; never relabel source bytes."""
    import laspy
    from laspy.vlrs.vlrlist import VLRList
    if header.point_format.id in (4,5,9,10):
        raise ValueError("Waveform-bearing files require a separate reconciliation path.")
    # A fresh header avoids retaining conflicting legacy GeoTIFF/WKT records.
    out=laspy.LasHeader(point_format=deepcopy(header.point_format),version="1.4")
    out.scales=header.scales.copy();out.offsets=header.offsets.copy()
    out.mins=header.mins.copy();out.maxs=header.maxs.copy()
    out.point_count=header.point_count
    out.add_crs(crs,keep_compatibility=False)
    return out
