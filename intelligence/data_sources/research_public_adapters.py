"""Bounded operational public-source adapters for arbitrary reviewed AOIs.

Catalog and native data checks are independent of model output. No fixture
coordinates, arbitrary URLs, fabricated dates, or implicit physical substitutions.
"""

from datetime import date, datetime, timedelta, timezone
from contextlib import contextmanager
import re
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlencode, urlsplit

import numpy as np
from shapely.geometry import shape
from shapely.ops import transform
from orchestration.reproducibility import canonical_hash

# Both exact storage accounts are registered; the current public PC
# documentation identifies naipeuwest as the NAIP storage account.
NAIP_HOSTS = {
    "naipblobs.blob.core.windows.net",
    "naipeuwest.blob.core.windows.net",
}
TEMPORAL_TOOLS = {
    "raster_trend",
    "raster_forecast",
    "raster_temporal_inference",
    "raster_temporal_persistence",
    "raster_seasonal_break",
}
BUILDING_TOOLS = {
    "building_extraction",
    "building_statistics",
    "building_terrain",
    "building_sensitivity",
    "building_reference_validation",
}
SINGLE_CLOUD = {
    "lidar_quality",
    "lidar_geometry",
    "lidar_stream_radius",
    "lidar_canopy",
}


class CandidateUnavailable(ValueError):
    """A reviewed source failed before publication; no asset was admitted."""


@contextmanager
def candidate_validation():
    import httpx
    from rasterio.errors import RasterioError
    from pyproj.exceptions import ProjError
    from zipfile import BadZipFile

    try:
        from laspy.errors import LaspyException

        point_errors = (LaspyException,)
    except ImportError:
        point_errors = ()
    try:
        yield
    except httpx.HTTPStatusError as error:
        raise CandidateUnavailable(
            f"Source HTTP {error.response.status_code}."
        ) from error
    except httpx.TransportError as error:
        message = str(error)
        # Only the downloader's explicitly sanitized terminal diagnostic
        # is eligible for publication. Other errors may contain credentials.
        detail = (
            message
            if message.startswith(
                "Native point-cloud transfer exhausted after "
            )
            else type(error).__name__
        )
        raise CandidateUnavailable(
            "Source transport failed: " + detail[:500]
        ) from error
    except (ProjError, BadZipFile) + point_errors as error:
        from imagery.provider_health import classify_failure

        failure = classify_failure(error)
        raise CandidateUnavailable(
            failure["status"] + ": " + failure["reason"]
        ) from error
    except (ValueError, RasterioError) as error:
        reason = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1", str(error))
        raise CandidateUnavailable(reason[:600]) from error


def interval(start, end):
    if not start or not end:
        raise ValueError("Explicit source date interval required.")
    lo, hi = date.fromisoformat(start), date.fromisoformat(end)
    if lo > hi or (hi - lo).days > 366:
        raise ValueError("Use an ordered interval of at most 366 days.")
    return lo, hi


def compatible_models(plan, context):
    from geospatial_vision.semantic import models

    info = models()
    choices = sorted(
        m["id"]
        for m in info["models"]
        if m.get("task") == "building_extraction"
        and m.get("classes") == ["background", "building"]
        and m.get("bands")
        and max(m["bands"]) <= 3
        and m.get("output_type") in ("binary_logits", "binary_probability")
    )
    count = max(
        max(
            2 if s.params["strategy"] == "ensemble" else 1,
            (s.params.get("model_index") or 0) + 1,
        )
        for s in plan.steps
        if s.tool == "building_extraction"
    )
    chosen = list(context.model_ids) or choices[:count]
    if (
        not info["runtime_available"]
        or len(chosen) < count
        or not set(chosen) <= set(choices)
    ):
        raise ValueError(
            "Install or select compatible approved RGB building models."
        )
    return chosen


def naip_manifest(item, area, start, end, *, allow_partial=False):
    from imagery.trusted_sources import IDENTIFIER, instant

    uid = item["id"]
    if (
        item.get("collection") != "naip"
        or not IDENTIFIER.fullmatch(uid)
        or ".." in uid
    ):
        raise ValueError("Unexpected NAIP catalog item.")
    day = instant(item["properties"]["datetime"]).date()
    from imagery.research_source_orchestration import polygon

    if not start <= day <= end:
        raise ValueError("NAIP acquisition date is outside approved interval.")
    footprint = polygon(item["geometry"])
    target = polygon(area)
    if allow_partial:
        if footprint.intersection(target).area <= 0:
            raise ValueError(
                "NAIP footprint does not intersect the approved AOI."
            )
    elif not footprint.covers(target):
        raise ValueError("NAIP footprint does not cover the complete AOI.")
    href = item["assets"]["image"]["href"]
    u = urlsplit(href)
    if (
        u.scheme != "https"
        or u.netloc not in NAIP_HOSTS
        or u.query
        or u.fragment
        or not u.path.startswith("/naip/")
        or not u.path.lower().endswith((".tif", ".tiff"))
        or not re.fullmatch(r"/[A-Za-z0-9_./-]+", u.path)
        or any(p in ("", ".", "..") for p in u.path.split("/")[1:])
    ):
        raise ValueError(
            "NAIP asset outside registered source origin: "
            + str(u.hostname)[:120]
            + u.path[:200]
        )
    result = {
        "collection": "naip",
        "id": uid,
        "href": href,
        "acquisition_day_utc": str(day),
        "quantity": "USDA NAIP native RGB aerial imagery",
        "area_sha256": canonical_hash(area),
        "footprint_sha256": canonical_hash(item["geometry"]),
    }
    return {**result, "manifest_sha256": canonical_hash(result)}


def _naip_catalog(session, bbox, start, end, max_pages=4):
    from imagery.trusted_sources import API, document
    from urllib.parse import urljoin

    params = {
        "collections": "naip",
        "bbox": ",".join(map(str, bbox)),
        "limit": 12,
    }
    if start is not None:
        params["datetime"] = (
            str(start) + "T00:00:00Z/" + str(end) + "T23:59:59Z"
        )
    url = API + "/search?" + urlencode(params)
    origin = urlsplit(API + "/search")
    items = []
    seen = set()
    pages = 0
    continuation = "none"
    for _ in range(max_pages):
        if url in seen:
            continuation = "cycle"
            break
        seen.add(url)
        pages += 1
        raw = document(session, url)
        features = raw.get("features") if isinstance(raw, dict) else None
        if not isinstance(features, list) or len(features) > 12:
            raise ValueError("NAIP catalog page exceeds budget.")
        items.extend(features)
        links = raw.get("links", [])
        nxt = (
            next(
                (
                    r
                    for r in links
                    if isinstance(r, dict) and r.get("rel") == "next"
                ),
                None,
            )
            if isinstance(links, list)
            else None
        )
        if not nxt:
            continuation = "none"
            break
        href = nxt.get("href")
        if not isinstance(href, str) or nxt.get("method", "GET") != "GET":
            continuation = "unsupported"
            break
        target = urlsplit(urljoin(url, href))
        if (target.scheme, target.netloc, target.path, target.fragment) != (
            origin.scheme,
            origin.netloc,
            origin.path,
            "",
        ):
            continuation = "rejected"
            break
        continuation = "available"
        url = target.geturl()
    return items, {
        "pages": pages,
        "catalog_items": len(items),
        "continuation": continuation,
    }


def _screen_naip(items, area, start, end):
    from imagery.research_source_orchestration import cover_candidates

    tiles = {}
    rejected = []
    for item in items:
        try:
            row = naip_manifest(item, area, start, end, allow_partial=True)
            tiles[row["id"]] = (row, item["geometry"])
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            rejected.append(
                {
                    "id": item.get("id") if isinstance(item, dict) else None,
                    "reason": str(error)[:240],
                }
            )
    candidates, coverage = cover_candidates(area, list(tiles.values()))
    return candidates, coverage, rejected


def _earth_search_naip_diagnostic(session, bbox, start, end, area):
    """Independent metadata lookup; AWS Requester Pays is not auto-approved."""
    from imagery.trusted_sources import document, instant, IDENTIFIER
    from imagery.research_source_orchestration import polygon, coverage_fraction

    api = "https://earth-search.aws.element84.com/v1/search"
    params = {
        "collections": "naip",
        "bbox": ",".join(map(str, bbox)),
        "datetime": str(start) + "T00:00:00Z/" + str(end) + "T23:59:59Z",
        "limit": 12,
    }
    doc = document(session, api + "?" + urlencode(params))
    items = doc.get("features") if isinstance(doc, dict) else None
    if not isinstance(items, list) or len(items) > 12:
        raise ValueError("Earth Search NAIP catalog exceeded page budget.")
    rows = []
    footprints = []
    target = polygon(area)
    for item in items:
        try:
            uid = item["id"]
            day = instant(item["properties"]["datetime"]).date()
            if (
                item.get("collection") != "naip"
                or not IDENTIFIER.fullmatch(uid)
                or not start <= day <= end
            ):
                continue
            geom = polygon(item["geometry"])
            if geom.intersection(target).area <= 0:
                continue
            footprints.append(item["geometry"])
            rows.append({"id": uid, "acquisition_day_utc": str(day)})
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return {
        "provider": "earth_search",
        "status": "operator_access_required"
        if rows
        else "no_matching_metadata",
        "catalog_items": len(items),
        "matching_items": rows,
        "catalog_coverage_fraction": coverage_fraction(area, footprints),
        "reason": "AWS NAIP storage uses Requester Pays; no automatic paid access or credentials are authorized.",
        "exhaustive": False,
    }


def discover_naip(area, bbox, start, end):
    """Search exact dates first; mosaics and alternative years remain auditable."""
    from imagery.research_acquisition import client
    from intelligence.research_discovery import _bbox
    import httpx

    w, s, e, n = _bbox(bbox)
    if e - w > 3 or n - s > 3 or start > end or (end - start).days > 366:
        raise ValueError("Unbounded NAIP source discovery.")
    candidates = []
    alternatives = {}
    rejected = []
    attempts = []
    coverage = []
    providers = []
    discovered = {}
    with client() as session:
        queries = [
            ("approved_interval", start, end),
            ("spatial_verify_dates", None, None),
        ]
        for mode, lo, hi in queries:
            try:
                items, stats = _naip_catalog(session, bbox, lo, hi)
            except (ValueError, KeyError, TypeError, httpx.HTTPError) as error:
                attempts.append(
                    {
                        "provider": "planetary_computer",
                        "mode": mode,
                        "status": "unavailable",
                        "reason": str(error)[:240],
                    }
                )
                continue
            attempts.append(
                {"provider": "planetary_computer", "mode": mode, **stats}
            )
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    discovered[item["id"]] = item
            candidates, coverage, errors = _screen_naip(
                list(discovered.values()), area, start, end
            )
            rejected.extend(errors)
            if candidates:
                break
        if not candidates:
            try:
                providers.append(
                    _earth_search_naip_diagnostic(
                        session, bbox, start, end, area
                    )
                )
            except (ValueError, KeyError, TypeError, httpx.HTTPError) as error:
                providers.append(
                    {
                        "provider": "earth_search",
                        "status": "unavailable",
                        "reason": str(error)[:240],
                    }
                )
            for year in sorted({start.year - 1, end.year + 1}):
                if not 2003 <= year <= date.today().year:
                    continue
                lo, hi = date(year, 1, 1), date(year, 12, 31)
                try:
                    items, stats = _naip_catalog(
                        session, bbox, lo, hi, max_pages=2
                    )
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    httpx.HTTPError,
                ) as error:
                    attempts.append(
                        {
                            "provider": "planetary_computer",
                            "mode": "alternative_year",
                            "year": year,
                            "status": "unavailable",
                            "reason": str(error)[:240],
                        }
                    )
                    continue
                attempts.append(
                    {
                        "provider": "planetary_computer",
                        "mode": "alternative_year",
                        "year": year,
                        **stats,
                    }
                )
                rows, partial, errors = _screen_naip(items, area, lo, hi)
                rejected.extend(errors)
                for row in rows:
                    alternatives[row["id"]] = {
                        "id": row["id"],
                        "acquisition_day_utc": row["acquisition_day_utc"],
                        "acquisition_start_day_utc": row.get(
                            "acquisition_start_day_utc",
                            row["acquisition_day_utc"],
                        ),
                        "catalog_covers_aoi": True,
                        "requires_new_date_approval": True,
                    }
                if not rows:
                    for row in partial:
                        key = "partial-" + str(year)
                        alternatives[key] = {
                            "id": key,
                            **row,
                            "requires_new_date_approval": True,
                            "requires_additional_coverage": True,
                        }
    nearby = sorted(
        alternatives.values(),
        key=lambda x: (
            x.get("acquisition_day_utc", str(x.get("year", ""))),
            x["id"],
        ),
        reverse=True,
    )
    return {
        "candidates": candidates[:3],
        "rejected": rejected[:48],
        "attempts": attempts,
        "coverage": coverage,
        "provider_diagnostics": providers,
        "alternative_dates": nearby[:6],
        "exhaustive": False,
        "status": "candidates_found" if candidates else "no_verified_candidate",
    }


def acquire_naip(area, selected, start, end, minimum):
    import rasterio
    from contextlib import ExitStack
    from uuid import uuid4
    from imagery.trusted_sources import API, document, signed_href, IDENTIFIER
    from imagery.research_acquisition import client
    from imagery.fusion_ranges import RangeReader
    from imagery.store import imagery_dir, store_upload, file_sha256
    from imagery.research_source_orchestration import (
        MAX_TILES,
        MAX_RANGE_BYTES,
        assemble_native_rgb,
        mosaic_manifest,
        polygon,
    )
    from shapely.ops import unary_union

    uid = selected["id"]
    if not IDENTIFIER.fullmatch(uid) or ".." in uid:
        raise ValueError("Invalid NAIP item.")
    requested = selected.get("tiles", [selected])
    if not isinstance(requested, list) or not 1 <= len(requested) <= MAX_TILES:
        raise ValueError("Invalid NAIP source set.")
    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    with (
        client() as session,
        TemporaryDirectory(prefix=".mission-naip-", dir=root) as work,
    ):
        with candidate_validation():
            rows = []
            footprints = []
            for row in requested:
                item_id = row["id"]
                if not IDENTIFIER.fullmatch(item_id) or ".." in item_id:
                    raise ValueError("Invalid NAIP tile identity.")
                doc = document(
                    session, API + "/collections/naip/items/" + item_id
                )
                actual = naip_manifest(
                    doc, area, start, end, allow_partial=len(requested) > 1
                )
                if actual != row:
                    raise ValueError("NAIP source manifest changed.")
                rows.append(actual)
                footprints.append(polygon(doc["geometry"]))
            if not unary_union(footprints).covers(polygon(area)):
                raise ValueError(
                    "Reviewed NAIP source set does not cover the AOI."
                )
            current = mosaic_manifest(area, rows) if len(rows) > 1 else rows[0]
            if current != selected:
                raise ValueError("NAIP source-set manifest changed.")
            from imagery.research_source_orchestration import cached_native_rgb

            cached = cached_native_rgb(current, area, minimum)
            if cached is not None:
                return cached
            path = Path(work) / "rgb.tif"
            with ExitStack() as stack:
                datasets = []
                readers = []
                for i, row in enumerate(rows):
                    href = signed_href(session, row["href"])
                    name = "approved-object-" + uuid4().hex + ".tif"
                    reader = stack.enter_context(
                        RangeReader(
                            session,
                            href,
                            Path(work) / ("ranges-" + str(i)),
                            byte_budget=MAX_RANGE_BYTES // len(rows),
                            block_bytes=1048576,
                            object_name=name,
                        )
                    )
                    readers.append(reader)
                    datasets.append(
                        stack.enter_context(
                            rasterio.open(name, opener=reader.opener)
                        )
                    )
                details = assemble_native_rgb(datasets, area, minimum, path)
                ranges = [reader.receipt() for reader in readers]
                receipt = {
                    **current,
                    **details,
                    "output_sha256": file_sha256(path),
                    "assembly_schema": "geofathom-native-rgb-1",
                    "output_bytes": path.stat().st_size,
                    "range_receipts": ranges,
                    "total_transferred_bytes": sum(
                        r["transferred_bytes"] for r in ranges
                    ),
                }
                if len(ranges) == 1:
                    receipt["range_receipt"] = ranges[0]
                if receipt["total_transferred_bytes"] > MAX_RANGE_BYTES:
                    raise ValueError(
                        "NAIP source-set transfer exceeds byte budget."
                    )
        asset = store_upload(
            path,
            "mission-naip-rgb.tif",
            provenance=json.dumps(receipt, allow_nan=False, sort_keys=True),
        )
    return asset, {**receipt, "cache": {"status": "stored_in_imagery_library"}}


def discover_lidar(bbox, start, end):
    from imagery.trusted_sources import search
    from imagery.research_acquisition import client
    from imagery.trusted_sources import instant

    attempts = []
    rejected = []
    candidates = {}
    coverage_tiles = {}
    alternatives = {}
    import httpx
    from imagery.provider_health import classify_failure
    from imagery.research_acquisition import PublicResponseError
    from imagery.research_lidar_mosaic import candidates as mosaic_candidates

    with client() as session:
        for dated in (True, False):
            # A failed provider cannot suppress an independent registered one.
            import httpx

            try:
                result = search(
                    session,
                    "3dep-lidar-copc",
                    bbox,
                    start=str(start) + "T00:00:00Z" if dated else None,
                    end=str(end) + "T23:59:59Z" if dated else None,
                    max_pages=4,
                    require_complete_bbox=True,
                )
            except (
                ValueError,
                KeyError,
                TypeError,
                OSError,
                httpx.HTTPError,
            ) as error:
                attempts.append(
                    {
                        "mode": "date_and_space"
                        if dated
                        else "space_then_verify_dates",
                        "provider": "planetary_computer",
                        **classify_failure(error),
                    }
                )
                continue
            attempts.append(
                {
                    "mode": "date_and_space"
                    if dated
                    else "space_then_verify_dates",
                    "pages": result.get("pages"),
                    "catalog_items": result.get("catalog_items"),
                    "continuation": result.get("continuation"),
                }
            )
            rejected.extend(result["rejected"])
            for row in result.get("coverage_tiles", []):
                m = row["manifest"]
                lo = instant(m["start_datetime"]).date()
                hi = instant(m["end_datetime"]).date()
                if start <= lo <= hi <= end:
                    coverage_tiles[m["id"]] = row
                else:
                    alternatives[m["id"]] = {
                        "id": m["id"],
                        "start": str(lo),
                        "end": str(hi),
                        "bbox": row["bbox"],
                        "requires_new_date_approval": True,
                    }
            for m in result["candidates"]:
                if (
                    not start
                    <= instant(m["start_datetime"]).date()
                    <= instant(m["end_datetime"]).date()
                    <= end
                ):
                    rejected.append(
                        {
                            "id": m["item"],
                            "reason": "Survey interval not fully inside approved dates.",
                        }
                    )
                    continue
                candidates[m["item"]] = {**m, "id": m["item"]}
            if candidates:
                break
        if len(candidates) < 3:
            from imagery.usgs_lidar_sources import discover
            from imagery.research_acquisition import PublicResponseError
            import httpx

            try:
                other = discover(session, bbox, start, end)
                attempts.append(other["attempt"])
                rejected.extend(other["rejected"])
                candidates.update({m["id"]: m for m in other["candidates"]})
                coverage_tiles.update(
                    {
                        row["manifest"]["id"]: row
                        for row in other.get("coverage_tiles", [])
                    }
                )
                alternatives.update(
                    {
                        row["id"]: row
                        for row in other.get("alternative_dates", [])
                    }
                )
            except (
                ValueError,
                KeyError,
                TypeError,
                OSError,
                httpx.HTTPError,
                PublicResponseError,
            ) as error:
                attempts.append(
                    {
                        "mode": "usgs_tnm_vendor_metadata",
                        "provider": "usgs_tnm",
                        **classify_failure(error),
                    }
                )
    try:
        mosaics, coverage = mosaic_candidates(
            bbox, list(coverage_tiles.values())
        )
    except (ValueError, KeyError, TypeError) as error:
        mosaics, coverage = [], []
        attempts.append(
            {"provider": "native_lidar_mosaic", **classify_failure(error)}
        )
    ranked = sorted(
        candidates.values(),
        key=lambda x: (x["start_datetime"], x["id"]),
        reverse=True,
    )
    mosaics.sort(key=lambda x: (len(x["tiles"]), x["id"]))
    # Reserve one alternative for an independently verified tile union where
    # present. Retain at least the best complete singleton.
    chosen = (
        ranked[:2] + mosaics[:1]
        if ranked and mosaics
        else (ranked or mosaics)[:3]
    )
    if len(chosen) < 3:
        chosen.extend(r for r in ranked[2:] if r not in chosen)
    diagnostics = []
    if len(chosen) < 2:
        # A separate project-footprint inventory selects additional public
        # catalogs, but cannot itself authorize native point-cloud data.
        from imagery.lidar_inventory import discover as inventory
        from imagery.noaa_lidar_sources import discover as noaa_discover

        with client() as session:
            try:
                diagnostics = inventory(session, bbox, start, end)
            except (
                ValueError,
                KeyError,
                TypeError,
                OSError,
                httpx.HTTPError,
            ) as error:
                diagnostics = [
                    {"provider": "lidar_inventory", **classify_failure(error)}
                ]
            hints = [m["id"] for m in ranked] + [
                m.get("href", "").rsplit("/", 1)[-1] for m in ranked
            ]
            try:
                noaa, diagnostic = noaa_discover(
                    session, bbox, start, end, diagnostics, hints=hints
                )
            except (
                ValueError,
                KeyError,
                TypeError,
                OSError,
                httpx.HTTPError,
            ) as error:
                noaa, diagnostic = [], {
                    "provider": "noaa_digital_coast",
                    **classify_failure(error),
                }
            diagnostics.append(diagnostic)
            if noaa:
                # Reserve independent provider coverage in the reviewed set.
                chosen = (
                    noaa[:1] + chosen + [r for r in noaa[1:] if r not in chosen]
                )
    # Regional public archive discovery is intentionally separate from reviewed
    # native candidates: a catalog intersection is not a date/CRS/coverage proof.
    from imagery import dnr_lidar_sources as dnr

    if len(chosen) < 2 and dnr.applies(bbox):
        from imagery.dnr_lidar_registration import discover_verified

        with client() as session:
            try:
                diagnostic = dnr.discover(session, bbox, start, end)
                diagnostics.append(diagnostic)
                if (
                    diagnostic.get("status")
                    == "native_archive_discovered_unverified"
                ):
                    verified, metadata_diagnostic = discover_verified(
                        session, diagnostic
                    )
                    diagnostics.append(metadata_diagnostic)
                    if verified:
                        chosen = (
                            chosen[:2] + verified[: max(1, 3 - len(chosen))]
                        )
            except (
                ValueError,
                KeyError,
                TypeError,
                OSError,
                httpx.HTTPError,
            ) as error:
                diagnostics.append(
                    {"provider": "washington_dnr", **classify_failure(error)}
                )
    from imagery.regional_lidar_sources import discover as registered_regional

    try:
        regional = registered_regional(bbox, start, end)
    except (ValueError, KeyError, TypeError, OSError) as error:
        regional = []
        diagnostics.append(
            {"provider": "regional_native_archive", **classify_failure(error)}
        )
    if regional:
        diagnostics.append(
            {
                "provider": "regional_native_archive",
                "status": "candidates_found",
                "source_association": "explicit_operator_attestation",
                "count": len(regional),
            }
        )
        chosen = (chosen[:2] + regional[:1]) if chosen else regional[:3]
    return {
        "candidates": chosen[:3],
        "rejected": rejected,
        "attempts": attempts,
        "coverage": coverage,
        "alternative_dates": list(alternatives.values())[:12],
        "provider_diagnostics": diagnostics,
        "status": "candidates_found" if chosen else "no_verified_candidate",
    }


def crop_lidar(
    source,
    area,
    folder,
    ground=False,
    max_points=100000,
    *,
    normalization_receipt=None,
    reconciliation=None,
):
    import laspy
    from copy import deepcopy
    from pyproj import Transformer
    from shapely import intersects_xy
    from imagery.research_lidar_crs import metric_lattice

    with laspy.open(source) as reader:
        header = reader.header
        if reconciliation is not None:
            from imagery.research_lidar_reconciliation import reconciled_header

            header = reconciled_header(header, reconciliation)
        lattice = metric_lattice(header)
        epsg = lattice.target_horizontal.to_epsg()
        datum = lattice.target_vertical.name
        geom = transform(
            Transformer.from_crs(
                4326, lattice.source_horizontal, always_xy=True
            ).transform,
            shape(area),
        )
        w, s, e, n = geom.bounds
        if not (
            header.mins[0] <= w < e <= header.maxs[0]
            and header.mins[1] <= s < n <= header.maxs[1]
        ):
            raise ValueError(
                "Reviewed AOI is not covered by the native survey bounds."
            )
        if header.point_format.id in (4, 5, 9, 10):
            raise ValueError(
                "Waveform-bearing LiDAR requires a dedicated packet-preserving crop."
            )
        dst = laspy.LasHeader(
            point_format=deepcopy(header.point_format),
            version="1.4" if lattice.changed else str(header.version),
        )
        dst.scales = header.scales * lattice.factors
        dst.offsets = header.offsets * lattice.factors + lattice.translation
        if (
            not np.all(np.isfinite(dst.scales) & (dst.scales > 0))
            or not np.isfinite(dst.offsets).all()
        ):
            raise ValueError("Invalid native point-coordinate lattice.")
        dst.add_crs(
            lattice.output_crs,
            keep_compatibility=not (
                lattice.changed or reconciliation is not None
            ),
        )
        main = folder / "returns.las"
        bare = folder / "ground.las"
        count = ground_count = 0
        with (
            laspy.open(main, mode="w", header=dst) as full,
            laspy.open(bare, mode="w", header=dst) as reference,
        ):
            for rec in reader.chunk_iterator(100000):
                keep = intersects_xy(geom, np.asarray(rec.x), np.asarray(rec.y))
                count += int(keep.sum())
                if count > max_points:
                    raise ValueError(
                        "Exact point crop exceeds tool budget; no thinning permitted."
                    )
                if not keep.any():
                    continue
                selected = rec[keep]
                points = laspy.ScaleAwarePointRecord.zeros(
                    len(selected), header=dst
                )
                if points.array.dtype != selected.array.dtype:
                    raise ValueError(
                        "Native point format cannot be copied exactly."
                    )
                points.array[:] = selected.array
                lattice.verify(selected, points)
                full.write_points(points)
                if ground:
                    g = np.asarray(points.classification) == 2
                    if g.any():
                        reference.write_points(points[g])
                        ground_count += int(g.sum())
        if count < 30 or (ground and not 3 <= ground_count < count):
            raise ValueError(
                "Insufficient native return or class-2 ground support."
            )
        if normalization_receipt is not None:
            normalization_receipt.update(lattice.evidence())
            normalization_receipt["reviewed_crs_reconciliation_applied"] = (
                reconciliation is not None
            )
    return main, bare if ground else None, epsg, datum, count, ground_count


def acquire_lidar(
    project, area, selected, start, end, ground, *, max_points=100000
):
    from imagery.trusted_sources import resolve, download, instant
    from imagery.research_acquisition import client
    from imagery.store import imagery_dir
    from intelligence.research_cloud import upload_stream
    from storage.database import _connect
    from imagery.store import file_sha256

    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    with (
        client() as session,
        TemporaryDirectory(prefix=".mission-lidar-", dir=root) as work,
    ):
        folder = Path(work)
        with candidate_validation():
            if selected.get("collection") == "native-lidar-mosaic":
                from imagery.research_lidar_mosaic import acquire_tiles, crop_tiles

                bbox = list(shape(area).bounds)
                refreshed = discover_lidar(bbox, start, end)
                if selected not in refreshed["candidates"]:
                    raise ValueError(
                        "Reviewed native point-cloud source-set changed; preview again."
                    )
                sources, receipt = acquire_tiles(
                    session, selected, bbox, start, end, folder
                )
                main, bare, epsg, datum, n, g, merge = crop_tiles(
                    sources, area, folder, ground, max_points=max_points
                )
                receipt["native_merge"] = merge
            elif selected.get("collection") == "washington-dnr-native":
                from imagery.dnr_lidar_registration import acquire_verified

                paths, receipt = acquire_verified(
                    session,
                    selected,
                    list(shape(area).bounds),
                    start,
                    end,
                    folder,
                )
                if len(paths) == 1:
                    normalization = {}
                    main, bare, epsg, datum, n, g = crop_lidar(
                        paths[0],
                        area,
                        folder,
                        ground,
                        max_points=max_points,
                        normalization_receipt=normalization,
                    )
                    receipt["coordinate_normalization"] = normalization
                else:
                    from imagery.research_lidar_mosaic import crop_tiles

                    main, bare, epsg, datum, n, g, merge = crop_tiles(
                        paths, area, folder, ground, max_points=max_points
                    )
                    receipt["native_merge"] = merge
            elif selected.get("collection") == "regional-native-lidar":
                from imagery.regional_lidar_sources import acquire as acquire_regional

                paths, receipt = acquire_regional(
                    selected, list(shape(area).bounds), start, end, folder
                )
                from imagery import regional_lidar_sources as regional

                approved = receipt["manifest"]
                resolutions = [
                    regional.tile_resolution(
                        approved, i, path, regional.root() / approved["id"]
                    )
                    for i, path in enumerate(paths)
                ]
                if len(paths) == 1:
                    normalization = {}
                    main, bare, epsg, datum, n, g = crop_lidar(
                        paths[0],
                        area,
                        folder,
                        ground,
                        max_points=max_points,
                        normalization_receipt=normalization,
                        reconciliation=resolutions[0],
                    )
                    receipt["coordinate_normalization"] = normalization
                else:
                    from imagery.research_lidar_mosaic import crop_tiles

                    main, bare, epsg, datum, n, g, merge = crop_tiles(
                        paths,
                        area,
                        folder,
                        ground,
                        max_points=max_points,
                        reconciliations=resolutions,
                    )
                    receipt["native_merge"] = merge
            elif selected.get("collection") == "noaa-digital-coast-copc":
                from imagery.noaa_lidar_sources import download as download_noaa

                raw = folder / "source-noaa.copc.laz"
                receipt = download_noaa(
                    session, selected, list(shape(area).bounds), start, end, raw
                )
            elif selected.get("collection") == "usgs-tnm-laz":
                from imagery.usgs_lidar_sources import download as download_usgs

                raw = folder / "source.laz"
                receipt = download_usgs(
                    session, selected, list(shape(area).bounds), start, end, raw
                )
            else:
                raw = folder / "source.copc.laz"
                import httpx

                try:
                    current = resolve(
                        session, "3dep-lidar-copc", selected["id"], "data"
                    )
                except httpx.TransportError as error:
                    raise ValueError(
                        "LiDAR catalog revalidation transport failed: "
                        + type(error).__name__
                    ) from error
                if {**current, "id": current["item"]} != selected:
                    raise ValueError("LiDAR catalog manifest changed.")
                if (
                    instant(current["start_datetime"]).date() < start
                    or instant(current["end_datetime"]).date() > end
                ):
                    raise ValueError(
                        "LiDAR observation interval not fully inside approved dates."
                    )
                # COPC is native point-cloud data as well; use its bounded
                # transfer class, not the former 128 MiB raster-sized cap.
                receipt = download(session, current, raw, 1024)
            if selected.get("collection") not in (
                "native-lidar-mosaic",
                "regional-native-lidar",
                "washington-dnr-native",
            ):
                normalization = {}
                main, bare, epsg, datum, n, g = crop_lidar(
                    raw,
                    area,
                    folder,
                    ground,
                    max_points=max_points,
                    normalization_receipt=normalization,
                )
                receipt["coordinate_normalization"] = normalization
        results = {}
        for role, path in (("cloud", main), ("reference_cloud", bare)):
            if path is None:
                continue
            checksum = file_sha256(path)
            with path.open("rb") as stream:
                asset = upload_stream(project, stream, path.name, epsg, datum)
            if asset["sha256"] != checksum:
                raise ValueError("Stored cloud digest differs.")
            evidence = {
                "schema": "geofathom-mission-lidar-1",
                "acquisition": receipt,
                "area_sha256": canonical_hash(area),
                "crop_sha256": checksum,
                "source_count": n,
                "class_2_ground_count": g,
                "role": role,
                "qualification": "Exact native point crop; class 2 is provider classification, not independently verified bare ground.",
            }
            with _connect() as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS research_cloud_acquisitions (cloud_id TEXT PRIMARY KEY REFERENCES research_clouds(id) ON DELETE CASCADE, receipt TEXT NOT NULL)"
                )
                conn.execute(
                    "INSERT INTO research_cloud_acquisitions VALUES (?,?)",
                    (
                        asset["id"],
                        json.dumps(evidence, allow_nan=False, sort_keys=True),
                    ),
                )
            results[role] = {"asset": asset, "acquisition": evidence}
    return results


def sst_request(bbox, start, count, interval_days, plan):
    """Derive native coordinate window and fixed actual observation dates."""
    from datetime import timedelta

    if (
        not start
        or type(count) is not int
        or not 4 <= count <= 24
        or type(interval_days) is not int
        or not 1 <= interval_days <= 366
    ):
        raise ValueError("Approve 4–24 explicit regularly spaced OISST dates.")
    days = [
        date.fromisoformat(start) + timedelta(days=i * interval_days)
        for i in range(count)
    ]
    if days[0] < date(1981, 9, 1) or days[-1] >= date.today():
        raise ValueError("OISST dates outside historical observation range.")
    for s in plan.steps:
        if (
            s.tool == "raster_forecast"
            and count < s.params["minimum_observations"] + 2
        ):
            raise ValueError("Insufficient holdout observations.")
        if s.tool == "raster_temporal_inference" and (
            count < 12 or s.params["block_length"] > count // 3
        ):
            raise ValueError("Insufficient temporal blocks.")
        if s.tool == "raster_seasonal_break" and (
            count < 2 * s.params["min_segment"]
            or (days[-1] - days[0]).days < 2 * s.params["period"]
        ):
            raise ValueError("Insufficient full seasonal periods.")
    w, s, e, n = bbox
    if (
        not -179 < w < e < 179
        or not -70 < s < n < 70
        or min(e - w, n - s) < 1
        or max(e - w, n - s) > 6
    ):
        raise ValueError(
            "Use an explicit local open-ocean AOI 1–6 degrees across, away from poles and dateline."
        )

    def bounds(lo, hi):
        return (
            math.floor((lo - 0.125) * 4) / 4 + 0.125 - 0.25,
            math.ceil((hi - 0.125) * 4) / 4 + 0.125 + 0.25,
        )

    x0, x1 = bounds(w, e)
    y0, y1 = bounds(s, n)
    selector = f"[({days[0]}T12:00:00Z):{interval_days}:({days[-1]}T12:00:00Z)][(0)][({y0}):({y1})][({x0}):({x1})]"
    return {
        "dates": [str(d) for d in days],
        "native_bounds": [x0, y0, x1, y1],
        "query": "sst" + selector + ",err" + selector,
        "quantity": "NOAA OISST v2.1 analysed sea surface temperature",
        "unit": "degree_C",
        "native_resolution_degrees": 0.25,
        "derived_cell_m": 28000,
        "resampling": "nearest",
    }


def acquire_sst(area, approved, minimum):
    import httpx
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds, reproject, Resampling
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from tooling.research_public_temporal import DATASET, SERVERS, parse_series
    from tooling.research_public_specialty import fetch, write_grid
    from imagery.store import imagery_dir, store_upload, file_sha256

    days = [date.fromisoformat(d) for d in approved["dates"]]
    from imagery.oisst_archive import acquire_series

    failures = []
    evidence = None
    try:
        (xs, ys), stack, evidence = acquire_series(
            days, approved["native_bounds"]
        )
    except (ValueError, OSError, ImportError, httpx.HTTPError) as error:
        failures.append(
            {
                "provider": "official_final_daily_archive",
                "reason": str(error)[:1200],
            }
        )
        # Preserve the original ERDDAP adapter as a separate transport route.
        for server in SERVERS:
            try:
                with httpx.Client(
                    timeout=httpx.Timeout(45, connect=10),
                    follow_redirects=False,
                ) as session:
                    raw = fetch(
                        session,
                        server
                        + DATASET
                        + ".csv?"
                        + quote(approved["query"], safe=":,"),
                        8_000_000,
                    )
                (xs, ys), stack = parse_series(raw, days)
                if not np.allclose(
                    [xs[0], ys[-1], xs[-1], ys[0]],
                    approved["native_bounds"],
                    rtol=0,
                    atol=1e-9,
                ):
                    raise ValueError("Actual OISST coordinate window differs.")
                evidence = {
                    "dataset": DATASET,
                    "endpoint": server,
                    "csv_sha256": hashlib.sha256(raw).hexdigest(),
                }
                break
            except (ValueError, OSError, httpx.HTTPError) as error:
                failures.append({"server": server, "reason": str(error)[:160]})
        else:
            raise ValueError("No verified OISST source: " + str(failures))
    w, s, e, n = shape(area).bounds
    lon = (w + e) / 2
    lat = (s + n) / 2
    epsg = (32600 if lat >= 0 else 32700) + min(
        60, max(1, math.floor((lon + 180) / 6) + 1)
    )
    crs = f"EPSG:{epsg}"
    x0, y0, x1, y1 = transform_bounds(
        "EPSG:4326", crs, w, s, e, n, densify_pts=21
    )
    cell = approved["derived_cell_m"]
    x0 = math.floor(x0 / cell) * cell
    y1 = math.ceil(y1 / cell) * cell
    width = math.ceil((x1 - x0) / cell)
    height = math.ceil((y1 - y0) / cell)
    if not 3 <= min(width, height) <= max(width, height) <= 40:
        raise ValueError(
            "OISST AOI lacks bounded native-resolution spatial support."
        )
    affine = from_origin(x0, y1, cell, cell)
    native = from_origin(xs[0] - 0.125, ys[0] + 0.125, 0.25, 0.25)
    values = np.full((len(days), height, width), np.nan)
    for i, frame in enumerate(stack):
        reproject(
            frame,
            values[i],
            src_transform=native,
            src_crs="EPSG:4326",
            dst_transform=affine,
            dst_crs=crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
    inside = geometry_mask(
        [transform_geom("EPSG:4326", crs, area)],
        out_shape=(height, width),
        transform=affine,
        invert=True,
    )
    common = np.isfinite(values).all(axis=0) & inside
    if common.sum() < 9 or common.sum() / inside.sum() < minimum:
        raise ValueError(
            "OISST common observed support below approved minimum."
        )
    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mission-sst-", dir=root) as work:
        path = Path(work) / "sst.tif"
        write_grid(path, values, crs, affine, approved["dates"])
        with rasterio.open(path, "r+") as ds:
            for i, day in enumerate(days, 1):
                ds.update_tags(i, date=str(day))
                ds.set_band_unit(i, "degree_C")
        receipt = {
            **approved,
            **evidence,
            "output_sha256": file_sha256(path),
            "common_valid_fraction": float(common.sum() / inside.sum()),
            "failed_requests": failures + evidence.get("failed_requests", []),
            "area_sha256": canonical_hash(area),
            "qualification": "Quality-screened actual OISST analysed values, not direct in situ observations or independent accuracy.",
        }
        asset = store_upload(
            path,
            "mission-oisst-timeseries.tif",
            provenance=json.dumps(receipt, allow_nan=False, sort_keys=True),
        )
    cfg = {
        "mode": "timeseries",
        "bands": list(range(1, len(days) + 1)),
        "unit": "degree_C",
        "semantics_confirmed": True,
        "times_days": [float((d - days[0]).days) for d in days],
    }
    return asset, cfg, receipt
