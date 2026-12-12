"""Independent authoritative project-level topographic LiDAR discovery.

A survey footprint is not a native tile manifest. Inventory hits are
metadata-only diagnostics, including same-date hits, until independently
verified point-cloud files, coverage and coordinate metadata are admitted.
"""

from datetime import datetime, timezone
from io import BytesIO
import json
from urllib.parse import urlencode

import httpx
from .research_acquisition import _stream
from orchestration.reproducibility import canonical_hash
from intelligence.research_discovery import _bbox
from shapely.geometry import shape, box

USGS = "https://index.nationalmap.gov/arcgis/rest/services/3DEPElevationIndex/MapServer/24/query"
NOAA = "https://coast.noaa.gov/arcgis/rest/services/USInteragencyElevationInventory/USIEIv2/MapServer/2/query"
LIMIT = 32
MAX_BYTES = 4 * 1024**2


def _day(value):
    if type(value) not in (int, float):
        return None
    try:
        return datetime.fromtimestamp(value / 1000, timezone.utc).date()
    except (ValueError, OverflowError, OSError):
        return None


def _text(value):
    return value[:300] if isinstance(value, str) else None


def _query(session, endpoint, bounds, fields, order):
    query = {
        "f": "geojson",
        "where": "1=1",
        "geometry": ",".join(map(str, bounds)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "outSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "returnGeometry": "true",
        "outFields": ",".join(fields),
        "orderByFields": order,
        "resultRecordCount": LIMIT,
        "maxAllowableOffset": "0",
    }
    buffer = BytesIO()
    _stream(
        session,
        endpoint + "?" + urlencode(query),
        MAX_BYTES,
        buffer,
        attempt_seconds=40,
    )
    doc = json.loads(buffer.getvalue())
    if (
        not isinstance(doc, dict)
        or doc.get("type") != "FeatureCollection"
        or not isinstance(doc.get("features"), list)
        or len(doc["features"]) > LIMIT
    ):
        raise ValueError("Invalid or oversized survey inventory response.")
    return doc["features"]


def discover(session, bbox, start, end):
    w, s, e, n = _bbox(bbox)
    if e - w > 3 or n - s > 3 or start > end:
        raise ValueError("Unbounded LiDAR inventory request.")
    target = box(w, s, e, n)
    reports = []
    configs = [
        (
            "usgs_3dep_work_units",
            USGS,
            [
                "OBJECTID",
                "project",
                "workunit",
                "collect_start",
                "collect_end",
                "ql",
                "p_method",
                "horiz_crs",
                "vert_crs",
                "lpc_category",
            ],
            "collect_end DESC",
        ),
        (
            "noaa_interagency_elevation_inventory",
            NOAA,
            [
                "OBJECTID",
                "ID",
                "Title",
                "Status",
                "collectiondate",
                "collectionyear",
                "productsavailable",
                "qualitylevel",
                "verticaldatum",
                "horizontaldatum",
                "restrictions",
            ],
            "collectionyear DESC",
        ),
    ]
    for provider, endpoint, fields, order in configs:
        try:
            features = _query(session, endpoint, bbox, fields, order)
            rows = []
            for feature in features:
                try:
                    attrs = feature["properties"]
                    geom = shape(feature["geometry"])
                    if (
                        not isinstance(attrs, dict)
                        or geom.is_empty
                        or not geom.is_valid
                        or geom.geom_type not in ("Polygon", "MultiPolygon")
                        or not geom.intersects(target)
                    ):
                        continue
                    fraction = target.intersection(geom).area / target.area
                    if fraction <= 0:
                        continue
                    if endpoint == USGS:
                        lo, hi = _day(attrs.get("collect_start")), _day(
                            attrs.get("collect_end")
                        )
                        date_match = bool(
                            lo and hi and start <= lo <= hi <= end
                        )
                        dates = {
                            "start": str(lo) if lo else None,
                            "end": str(hi) if hi else None,
                            "interval_inside_request": date_match,
                            "temporal_evidence": "work_unit_collection_dates",
                        }
                        identity = {
                            "project": _text(attrs.get("project")),
                            "workunit": _text(attrs.get("workunit")),
                            "quality_level": _text(attrs.get("ql")),
                            "horizontal_crs": _text(attrs.get("horiz_crs")),
                            "vertical_crs": _text(attrs.get("vert_crs")),
                            "publication_category": _text(
                                attrs.get("lpc_category")
                            ),
                        }
                    else:
                        dates = {
                            "reported_collection_date": _text(
                                attrs.get("collectiondate")
                            ),
                            "reported_collection_year": attrs.get(
                                "collectionyear"
                            )
                            if type(attrs.get("collectionyear")) is int
                            else None,
                            "interval_inside_request": None,
                            "temporal_evidence": "inventory_reported_dates_require_vendor_validation",
                        }
                        identity = {
                            "title": _text(attrs.get("Title")),
                            "inventory_id": attrs.get("ID"),
                            "status": _text(attrs.get("Status")),
                            "products": _text(attrs.get("productsavailable")),
                            "restrictions": _text(attrs.get("restrictions")),
                        }
                    rows.append(
                        {
                            **identity,
                            **dates,
                            "catalog_bbox_coverage_fraction": min(
                                1.0, fraction
                            ),
                            "catalog_covers_aoi_bbox": geom.covers(target),
                            "record_sha256": canonical_hash(feature),
                            "requires_native_tile_verification": True,
                            "execution_authorized": False,
                        }
                    )
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    OverflowError,
                ):
                    continue
            reports.append(
                {
                    "provider": provider,
                    "status": "project_metadata_found"
                    if rows
                    else "no_matching_metadata",
                    "catalog_items": len(features),
                    "projects": rows,
                    "exhaustive": False,
                    "qualification": "Project footprint discovery only; not native point-cloud availability, acquisition approval or independent accuracy.",
                }
            )
        except (
            ValueError,
            OSError,
            TypeError,
            KeyError,
            httpx.HTTPError,
        ) as error:
            reports.append(
                {
                    "provider": provider,
                    "status": "unavailable",
                    "reason": str(error)[:240],
                    "exhaustive": False,
                }
            )
    return reports
