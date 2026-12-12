"""Additional scientific adapters. All inputs are previously approved and bounded."""

from orchestration.reproducibility import canonical_hash


def terrain_analysis(path, payload, check):
    from terrain.engine import analyze_area, _check_dem

    area = payload["geometry"]
    check()
    if payload["operation"] == "terrain_sensitivity":
        horn = analyze_area(path, area, "meter", "horn")
        check()
        zt = analyze_area(path, area, "meter", "zevenbergen_thorne")
        if horn["valid_pixels"] != zt["valid_pixels"]:
            raise ValueError(
                "Slope methods did not use identical valid elevation support."
            )
        return {
            "horn_mean_slope_deg": horn["mean_slope_deg"],
            "zt_mean_slope_deg": zt["mean_slope_deg"],
            "absolute_mean_slope_difference_deg": abs(
                horn["mean_slope_deg"] - zt["mean_slope_deg"]
            ),
            "valid_pixels": horn["valid_pixels"],
            "horn": horn,
            "zevenbergen_thorne": zt,
            "warning": "Method sensitivity on a common DEM; not independent elevation accuracy.",
        }
    import rasterio
    import numpy as np
    from rasterio.features import geometry_window, geometry_mask
    from rasterio.warp import transform_geom
    from analysis.science_raster import permutation_stat

    with rasterio.open(path) as src:
        _check_dem(src)
        local = transform_geom("EPSG:4326", src.crs, area)
        window = geometry_window(src, [local])
        if window.width * window.height > 250000:
            raise ValueError(
                "Autocorrelation supports up to 250,000 native AOI window cells; select a smaller AOI."
            )
        z = (
            src.read(1, window=window, masked=True)
            .astype(np.float64)
            .filled(np.nan)
        )
        inside = geometry_mask(
            [local],
            out_shape=z.shape,
            transform=src.window_transform(window),
            invert=True,
        )
        z[~inside | ~np.isfinite(z)] = np.nan
    check()
    options = payload["options"]
    metrics, null = permutation_stat(
        z,
        "global_moran",
        options["permutations"],
        options["seed"],
        options["neighborhood"],
        work_budget=125_000_000,
        check=check,
        return_null=True,
    )
    check()
    return {
        **metrics,
        "permutation_null": null.tolist(),
        "moran_i": metrics["observed"],
        "valid_pixels": metrics["valid_cells"],
        "seed": options["seed"],
        "warning": "Global Moran I tests spatial association under a random-label permutation null; not causal evidence.",
    }


def network_topology(project, payload, check):
    from analysis.selection import select_features
    from analysis.network_routes import NetworkInput
    from analysis.network_science import execute

    selected = select_features(
        project,
        payload["geometry"],
        "intersects",
        [payload["layer_id"]],
        limit=500,
        visible_only=False,
    )
    if not selected["results"] or selected["total"] != len(selected["results"]):
        raise ValueError("Network AOI requires 1–500 complete selected edges.")
    features = []
    for item in selected["results"]:
        check()
        if item["geometry"]["type"] != "LineString":
            raise ValueError(
                "Network layer requires pre-noded LineString edges only."
            )
        props = item["properties"]
        features.append(
            {
                "type": "Feature",
                "geometry": item["geometry"],
                "properties": {**props, "edge_id": item["id"]},
            }
        )
    network = {"type": "FeatureCollection", "features": features}
    result = execute(
        NetworkInput(
            operation="topology", network=network, cost_field="length_m"
        )
    )
    receipt = result["receipt"]
    check()
    return {
        "nodes": receipt["nodes"],
        "edges": receipt["edges"],
        "directed_arcs": receipt["directed_arcs"],
        **receipt["metrics"],
        "total_edge_length_m": sum(
            f["properties"]["length_m"] for f in result["features"]["features"]
        ),
        "features": result["features"]["features"],
        "receipt": receipt,
        "figures": result["figures"],
        "warning": "Whole intersecting pre-noded edges; no automatic crossing junctions or clipping. Missing direction means both directions by the approved network convention.",
    }


def building_sensitivity(project, payload, source, check):
    from orchestration.queue import get_job
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from .research_tools import _area

    other = get_job(project, payload["comparison_job_id"])
    if (
        other["kind"] != "building_extraction"
        or other["status"] != "completed"
        or canonical_hash(other["result"])
        != payload["comparison_output_sha256"]
    ):
        raise ValueError("Comparison dependency unavailable or altered.")
    second = other["result"]
    if source["truncated"] or second["truncated"]:
        raise ValueError(
            "Truncated predictions cannot support complete footprint sensitivity."
        )
    if (
        source["provenance"]["source_sha256"]
        != second["provenance"]["source_sha256"]
    ):
        raise ValueError("Sensitivity requires identical source image bytes.")
    aoi = shape(payload["geometry"])

    def union(data):
        geometries = []
        for f in data["features"]:
            check()
            geometries.append(shape(f["geometry"]).intersection(aoi))
        return unary_union(geometries)

    a, b = union(source), union(second)
    union_area = _area(a.union(b))
    overlap = _area(a.intersection(b))
    n, m = len(source["features"]), len(second["features"])
    return {
        "first_candidates": n,
        "second_candidates": m,
        "candidate_count_difference": abs(n - m),
        "first_union_area_m2": _area(a),
        "second_union_area_m2": _area(b),
        "union_area_difference_m2": abs(_area(a) - _area(b)),
        "union_iou": min(1.0, overlap / union_area) if union_area > 0 else None,
        "comparison_job_id": other["id"],
        "comparison_output_sha256": payload["comparison_output_sha256"],
        "warning": "Agreement between model/parameter variants on the same image is sensitivity, not accuracy.",
    }
