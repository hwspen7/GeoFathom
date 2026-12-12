"""Bounded, deterministic STAC metadata screening; never an asset approval."""

from datetime import date, datetime, timezone
import math

COLLECTIONS = frozenset(
    {
        "sentinel-2-l2a",
        "sentinel-2-l1c",
        "sentinel-1-grd",
        "sentinel-2-c1-l2a",
        "landsat-c2-l2",
    }
)


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _bbox(value):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 4
        or not all(map(_number, value))
    ):
        raise ValueError("Expected four finite WGS84 bounding coordinates.")
    w, s, e, n = value
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("Invalid or antimeridian-crossing WGS84 bounding box.")
    if (e - w) * (n - s) <= 0:
        raise ValueError("Bounding-box area is numerically zero.")
    return w, s, e, n


def _day(value):
    if not isinstance(value, str) or len(value) > 64:
        raise ValueError("Missing acquisition timestamp.")
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.tzinfo is None:
        raise ValueError("Acquisition timestamp must specify its timezone.")
    return instant.astimezone(timezone.utc).date()


def screen(
    items, bbox, collection, start, end, min_coverage=0.95, max_cloud=20.0
):
    """Rank single scenes by bounding-box overlap, then reported cloud cover.

    The overlap is a planar degree-space proxy, not actual AOI coverage.
    No candidate becomes an approved asset, even if all metadata gates pass.
    """
    w, s, e, n = _bbox(bbox)
    if e - w > 3 or n - s > 3 or collection not in COLLECTIONS:
        raise ValueError("Unsupported or unbounded catalog request.")
    if (
        type(start) is not date
        or type(end) is not date
        or start > end
        or (end - start).days > 366
    ):
        raise ValueError(
            "Choose an ordered acquisition interval of at most 366 days."
        )
    if not _number(min_coverage) or not 0 < min_coverage <= 1:
        raise ValueError("Minimum bounding-box coverage must be in (0, 1].")
    if not _number(max_cloud) or not 0 <= max_cloud <= 100:
        raise ValueError("Cloud limit must be between 0 and 100 percent.")
    if not isinstance(items, list) or len(items) > 12:
        raise ValueError("Catalog result exceeds bounded scene count.")
    optical = collection != "sentinel-1-grd"
    counts = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            key = item["id"]
            counts[key] = counts.get(key, 0) + 1
    eligible, rejected = [], []
    for item in items:
        if not isinstance(item, dict):
            rejected.append({"id": None, "reasons": ["malformed_item"]})
            continue
        key = item.get("id")
        reasons = []
        if not isinstance(key, str) or not key.strip() or len(key) > 250:
            key = None
            reasons.append("invalid_id")
        elif counts[key] != 1:
            reasons.append("duplicate_id")
        if item.get("collection") != collection:
            reasons.append("collection_mismatch")
        try:
            acquired = _day(item.get("datetime"))
            if not start <= acquired <= end:
                reasons.append("outside_date_range")
        except (ValueError, OverflowError):
            acquired = None
            reasons.append("invalid_timestamp")
        try:
            a, b, c, d = _bbox(item.get("bbox"))
            overlap = (
                max(0, min(e, c) - max(w, a))
                * max(0, min(n, d) - max(s, b))
                / ((e - w) * (n - s))
            )
            if overlap < min_coverage:
                reasons.append("insufficient_bbox_overlap")
        except ValueError:
            overlap = None
            reasons.append("invalid_bbox")
        cloud = item.get("cloud_cover")
        if not _number(cloud) or not 0 <= cloud <= 100:
            cloud = None
        if optical and cloud is None:
            reasons.append("unknown_cloud_cover")
        elif optical and cloud > max_cloud:
            reasons.append("excessive_cloud_cover")
        row = {
            "id": key,
            "collection": collection,
            "acquisition_day_utc": acquired.isoformat() if acquired else None,
            "bbox_overlap_fraction": overlap,
            "reported_cloud_percent": cloud if optical else None,
        }
        if reasons:
            rejected.append({**row, "reasons": reasons})
        else:
            eligible.append(row)
    eligible.sort(
        key=lambda r: (
            -r["bbox_overlap_fraction"],
            r["reported_cloud_percent"] or 0,
            -date.fromisoformat(r["acquisition_day_utc"]).toordinal(),
            r["id"],
        )
    )
    return {
        "status": "candidates_found" if eligible else "no_qualified_metadata",
        "candidates": eligible,
        "rejected": rejected,
        "scenes_examined": len(items),
        "policy": {
            "collection": collection,
            "bbox": list(bbox),
            "start_utc": start.isoformat(),
            "end_utc": end.isoformat(),
            "min_bbox_overlap": min_coverage,
            "max_reported_cloud_percent": max_cloud if optical else None,
        },
        "asset_approval": False,
        "limitations": [
            "Bounded catalog page, not exhaustive discovery.",
            "Bounding-box overlap is not true footprint or valid pixel coverage.",
            "Scene cloud metadata is not AOI cloud or QA evidence.",
            "Resolution, bands, licensing and source bytes require independent verification.",
        ],
    }
