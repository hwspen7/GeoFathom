"""Same-survey native point-cloud coverage and exact multi-tile assembly.

Only registered, independently verified tile manifests may enter a candidate
set. Catalog boxes are provisional; native metric bounds, CRS and the exact
integer sample lattice must independently pass before publication.
"""

from collections import defaultdict
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from shapely.geometry import box, shape
from shapely.ops import unary_union
from orchestration.reproducibility import canonical_hash
from intelligence.research_discovery import _bbox

MAX_TILES = 4
MAX_AGGREGATE_BYTES = 2 * 1024**3
MAX_NATIVE_POINTS = 200_000_000


def survey_key(row):
    m = row["manifest"]
    path = urlsplit(m["href"])
    # Same registered provider directory, same exact survey interval. A
    # project-level WESM record must be identical when one is present.
    return (
        m["collection"],
        path.netloc,
        str(PurePosixPath(path.path).parent),
        m["start_datetime"],
        m["end_datetime"],
        m.get("metadata_sha256")
        if m.get("metadata_digest_kind") == "canonical_work_unit_record_sha256"
        else None,
    )


def manifest(bbox, tiles):
    bounds = list(_bbox(bbox))
    if not 2 <= len(tiles) <= MAX_TILES:
        raise ValueError("Invalid native point-cloud mosaic size.")
    ordered = sorted(tiles, key=lambda row: row["manifest"]["id"])
    if len({r["manifest"]["id"] for r in ordered}) != len(ordered):
        raise ValueError("Duplicate native point-cloud tile.")
    if len({survey_key(r) for r in ordered}) != 1:
        raise ValueError(
            "Native point-cloud mosaic requires the same verified survey and source directory."
        )
    if not unary_union([box(*_bbox(r["bbox"])) for r in ordered]).covers(
        box(*bounds)
    ):
        raise ValueError(
            "Point-cloud catalog tile union does not cover the original AOI."
        )
    first = ordered[0]["manifest"]
    result = {
        "schema": "geofathom-native-lidar-mosaic-1",
        "collection": "native-lidar-mosaic",
        "source_collection": first["collection"],
        "quantity": "point_cloud",
        "start_datetime": first["start_datetime"],
        "end_datetime": first["end_datetime"],
        "bbox": bounds,
        "tiles": ordered,
        "qualification": "Same-survey catalog union; actual native bounds, CRS and sample lattice require verification.",
    }
    result["id"] = "lidar-mosaic-" + canonical_hash(result)[:40]
    return {**result, "manifest_sha256": canonical_hash(result)}


def candidates(bbox, tiles):
    """Bounded deterministic same-survey covers; not exhaustive enumeration."""
    if len(tiles) > 120:
        raise ValueError("Point-cloud catalog tile budget exceeded.")
    target = box(*_bbox(bbox))
    groups = defaultdict(list)
    result = []
    coverage = []
    for row in tiles:
        geom = box(*_bbox(row["bbox"]))
        if target.intersection(geom).area > 0:
            groups[survey_key(row)].append((row, geom))
    for key, rows in sorted(groups.items(), key=lambda pair: repr(pair[0])):
        by_id = {r["manifest"]["id"]: (r, g) for r, g in rows}
        pool = sorted(
            by_id.values(), key=lambda pair: pair[0]["manifest"]["id"]
        )
        partial = [(r, g) for r, g in pool if not g.covers(target)]
        # A complete singleton is already separately selectable. Prefer a
        # genuine multi-tile cover of partial footprints as an alternative.
        uncovered = target
        selected = []
        while partial and len(selected) < MAX_TILES and not uncovered.is_empty:
            idx = max(
                range(len(partial)),
                key=lambda i: uncovered.intersection(partial[i][1]).area,
            )
            r, g = partial.pop(idx)
            if uncovered.intersection(g).area <= 0:
                break
            selected.append(r)
            uncovered = uncovered.difference(g)
        union = unary_union([g for _, g in pool])
        coverage.append(
            {
                "collection": key[0],
                "survey_start": key[3],
                "survey_end": key[4],
                "tile_count": len(pool),
                "catalog_covers_aoi": union.covers(target),
                "catalog_bbox_coverage_fraction": min(
                    1.0, target.intersection(union).area / target.area
                ),
            }
        )
        if len(selected) >= 2 and unary_union(
            [box(*r["bbox"]) for r in selected]
        ).covers(target):
            result.append(manifest(bbox, selected))
        elif len(pool) >= 2:
            # A catalog rectangle can overstate native coverage. If there
            # is a complete singleton, offer one adjacent same-survey tile as
            # an independently validated alternative rather than assuming
            # that the singleton's actual point bounds cover the AOI.
            full = [(r, g) for r, g in pool if g.covers(target)]
            if full:
                primary, g = full[0]
                adjacent = [
                    (r, h)
                    for r, h in pool
                    if r["manifest"]["id"] != primary["manifest"]["id"]
                ]
                if adjacent:
                    neighbor, _ = max(
                        adjacent,
                        key=lambda pair: (
                            target.intersection(pair[1]).area,
                            pair[0]["manifest"]["id"],
                        ),
                    )
                    result.append(manifest(bbox, [primary, neighbor]))
    return result, coverage


def crop_tiles(
    sources,
    area,
    folder,
    ground=False,
    max_points=100000,
    *,
    reconciliations=None,
):
    """Exact union crop; only identical cross-tile GPS-tagged returns deduped."""
    import laspy
    import numpy as np
    from copy import deepcopy
    from contextlib import ExitStack
    from pyproj import Transformer
    from shapely import intersects_xy
    from shapely.ops import transform
    from imagery.research_lidar_crs import metric_lattice, components

    if not 2 <= len(sources) <= MAX_TILES:
        raise ValueError("Invalid native point-cloud source count.")
    main = folder / "returns.las"
    bare = folder / "ground.las"
    with ExitStack() as stack:
        readers = [stack.enter_context(laspy.open(src)) for src in sources]
        from imagery.research_lidar_reconciliation import reconciled_header

        if reconciliations is None:
            reconciliations = [None] * len(readers)
        if len(reconciliations) != len(readers):
            raise ValueError("Incomplete native tile CRS review set.")
        headers = [
            reconciled_header(r.header, c) if c is not None else r.header
            for r, c in zip(readers, reconciliations)
        ]
        first = headers[0]
        lattice = metric_lattice(first)
        crs = first.parse_crs()
        epsg = lattice.target_horizontal.to_epsg()
        datum = lattice.target_vertical.name
        geom = transform(
            Transformer.from_crs(
                4326, lattice.source_horizontal, always_xy=True
            ).transform,
            shape(area),
        )
        if geom.is_empty or not geom.is_valid:
            raise ValueError("Invalid native point-cloud AOI.")
        scales = np.asarray(first.scales, dtype=float)
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("Invalid native point-coordinate scale.")
        if (
            first.point_format.id in (4, 5, 9, 10)
            or first.point_format.size > 1024
        ):
            raise ValueError(
                "Waveform or oversized native point formats require a dedicated merge protocol."
            )
        offsets = []
        bounds = []
        if sum(r.header.point_count for r in readers) > MAX_NATIVE_POINTS:
            raise ValueError("Aggregate native point count exceeds budget.")
        for h in headers:
            if h.parse_crs() != crs:
                raise ValueError(
                    "Native point-cloud tile CRS or vertical datum differs."
                )
            if (
                h.point_format != first.point_format
                or h.version != first.version
                or not np.array_equal(h.scales, scales)
            ):
                raise ValueError(
                    "Native point-cloud tile format or coordinate lattice differs."
                )
            shift = (np.asarray(h.offsets) - np.asarray(first.offsets)) / scales
            if not np.all(np.isfinite(shift)) or not np.allclose(
                shift, np.rint(shift), atol=1e-5, rtol=0
            ):
                raise ValueError(
                    "Native point-cloud tile offsets do not share an exact coordinate lattice."
                )
            if np.any(np.abs(shift) > 2**40):
                raise ValueError(
                    "Native point-coordinate offset exceeds budget."
                )
            offsets.append(np.rint(shift).astype(np.int64))
            bounds.append(
                box(
                    float(h.mins[0]),
                    float(h.mins[1]),
                    float(h.maxs[0]),
                    float(h.maxs[1]),
                )
            )
        if not unary_union(bounds).covers(geom):
            raise ValueError(
                "Reviewed AOI is not covered by the union of native survey bounds."
            )
        has_gps = "gps_time" in set(first.point_format.dimension_names)
        if not has_gps and any(
            not geom.intersection(bounds[i]).intersection(bounds[j]).is_empty
            for i in range(len(bounds))
            for j in range(i)
        ):
            raise ValueError(
                "Overlapping native tiles without GPS time cannot be safely deduplicated."
            )
        dst = laspy.LasHeader(
            point_format=deepcopy(first.point_format),
            version="1.4" if lattice.changed else str(first.version),
        )
        dst.scales = scales * lattice.factors
        dst.offsets = first.offsets * lattice.factors + lattice.translation
        if (
            not np.all(np.isfinite(dst.scales) & (dst.scales > 0))
            or not np.isfinite(dst.offsets).all()
        ):
            raise ValueError(
                "Invalid normalized native point-coordinate lattice."
            )
        dst.add_crs(
            lattice.output_crs,
            keep_compatibility=not (
                lattice.changed or any(c is not None for c in reconciliations)
            ),
        )
        count = ground_count = duplicates = 0
        seen = set()
        selected_total = 0
        tile_receipts = []
        with (
            laspy.open(main, mode="w", header=dst) as full,
            laspy.open(bare, mode="w", header=dst) as reference,
        ):
            for reader, shift in zip(readers, offsets):
                tile_keys = set()
                tile_count = tile_duplicates = 0
                for rec in reader.chunk_iterator(100000):
                    keep = intersects_xy(
                        geom, np.asarray(rec.x), np.asarray(rec.y)
                    )
                    if not keep.any():
                        continue
                    selected = rec[keep]
                    selected_total += len(selected)
                    if selected_total > max_points * len(sources):
                        raise ValueError(
                            "Aggregate selected point records exceed budget."
                        )
                    points = laspy.ScaleAwarePointRecord.zeros(
                        len(selected), header=dst
                    )
                    if points.array.dtype != selected.array.dtype:
                        raise ValueError(
                            "Native point format cannot be copied exactly."
                        )
                    points.array[:] = selected.array
                    for i, name in enumerate(("X", "Y", "Z")):
                        v = (
                            np.asarray(selected[name], dtype=np.int64)
                            + shift[i]
                        )
                        if np.any(v < np.iinfo(np.int32).min) or np.any(
                            v > np.iinfo(np.int32).max
                        ):
                            raise ValueError(
                                "Native point-coordinate union exceeds integer lattice."
                            )
                        points[name] = v.astype(np.int32)
                        if not lattice.changed and not np.allclose(
                            np.asarray(getattr(points, name.lower())),
                            np.asarray(getattr(selected, name.lower())),
                            rtol=0,
                            atol=scales[i] * 1e-5,
                        ):
                            raise ValueError(
                                "Native point-coordinate union changes physical samples."
                            )
                    lattice.verify(selected, points)
                    unique = np.ones(len(points), dtype=bool)
                    for i, row in enumerate(points.array):
                        key = row.tobytes()
                        if key in seen:
                            if (
                                not has_gps
                                or not np.isfinite(points.gps_time[i])
                                or points.gps_time[i] == 0
                            ):
                                raise ValueError(
                                    "Coincident returns lack reliable native pulse identity."
                                )
                            unique[i] = False
                            tile_duplicates += 1
                        else:
                            tile_keys.add(key)
                    points = points[unique]
                    count += len(points)
                    tile_count += len(points)
                    if count > max_points:
                        raise ValueError(
                            "Exact point crop exceeds tool budget; no thinning permitted."
                        )
                    if len(points):
                        full.write_points(points)
                        if ground:
                            g = np.asarray(points.classification) == 2
                            if g.any():
                                reference.write_points(points[g])
                                ground_count += int(g.sum())
                seen.update(tile_keys)
                duplicates += tile_duplicates
                tile_receipts.append(
                    {
                        "retained_points": tile_count,
                        "cross_tile_exact_duplicates": tile_duplicates,
                    }
                )
        if count < 30 or (ground and not 3 <= ground_count < count):
            raise ValueError(
                "Insufficient native return or class-2 ground support."
            )
    return (
        main,
        bare if ground else None,
        epsg,
        datum,
        count,
        ground_count,
        {
            "tile_count": len(sources),
            "tile_returns": tile_receipts,
            "cross_tile_exact_duplicates": duplicates,
            "input_aoi_returns": selected_total,
            "retained_aoi_returns": count,
            "resampling": "none",
            "coordinate_normalization": {
                **lattice.evidence(),
                "integer_point_records_preserved": False,
                "integer_lattice_rebased": True,
                "sample_positions_preserved": True,
                "reviewed_crs_reconciliation_applied": any(
                    c is not None for c in reconciliations
                ),
            },
            "duplicate_policy": "Only byte-identical normalized GPS-tagged records across verified same-survey tiles; within-tile multiplicity retained.",
        },
    )


def acquire_tiles(session, selected, bbox, start, end, folder):
    """Validate a source set, fetch each native file under shared resource caps."""
    import time
    from imagery import trusted_sources as trusted
    from imagery import usgs_lidar_sources as usgs

    if manifest(bbox, selected["tiles"]) != selected:
        raise ValueError("Point-cloud source-set manifest changed.")
    deadline = time.monotonic() + usgs.NATIVE_LAZ_TOTAL_SECONDS
    remaining = MAX_AGGREGATE_BYTES
    paths = []
    receipts = []
    for i, row in enumerate(selected["tiles"]):
        m = row["manifest"]
        if (
            not start
            <= trusted.instant(m["start_datetime"]).date()
            <= trusted.instant(m["end_datetime"]).date()
            <= end
        ):
            raise ValueError(
                "Native point-cloud tile is outside approved dates."
            )
        if time.monotonic() >= deadline or remaining < 16 * 1024**2:
            raise ValueError(
                "Aggregate native point-cloud transfer budget exhausted."
            )
        path = folder / ("tile-" + str(i) + ".laz")
        if m["collection"] == "usgs-tnm-laz":
            receipt = usgs.download(
                session,
                m,
                bbox,
                start,
                end,
                path,
                allow_partial=True,
                max_bytes=min(remaining, usgs.NATIVE_LAZ_MAX_BYTES),
                deadline=deadline,
            )
        elif m["collection"] == "3dep-lidar-copc":
            approved = {k: v for k, v in m.items() if k != "id"}
            receipt = trusted.download(
                session,
                approved,
                path,
                min(1024, remaining // 1024**2),
                transfer_deadline=deadline,
            )
        else:
            raise ValueError("Unregistered point-cloud mosaic source.")
        remaining -= receipt["bytes"]
        if remaining < 0:
            raise ValueError(
                "Aggregate native point-cloud byte budget exceeded."
            )
        paths.append(path)
        receipts.append(receipt)
    return paths, {
        "manifest": selected,
        "tile_acquisitions": receipts,
        "aggregate_bytes": MAX_AGGREGATE_BYTES - remaining,
        "research_approval": False,
    }
