"""Adapters to existing GIS workers, with explicit input identities and evidence."""

from orchestration.reproducibility import canonical_hash
from .research_plan import route_models, vector_fingerprint


def payload_for(step, context, state):
    tool, args = step.tool, step.params
    area = context["area"]
    assets = context["assets"]
    if tool == "measure":
        return "research_measure", {"geometry": area}
    if tool in ("spatial_select", "topology_qa"):
        return "research_vector", {
            "operation": tool,
            "geometry": area,
            "options": args,
            "vector_sha256": context["vector_sha256"],
        }
    from .research_fusion import TOOLS as FUSION_TOOLS

    if tool in FUSION_TOOLS:
        other = (
            "dem" if tool == "terrain_optical_association" else "after_image"
        )
        payload = {
            "operation": tool,
            "geometry": area,
            "image_id": assets["image"]["id"],
            "after_image_id": assets[other]["id"],
            "source_sha256": {
                assets[role]["id"]: assets[role]["sha256"]
                for role in ("image", other)
            },
            "optical_config": context["optical_config"],
            "options": args,
            "full_resolution": True,
            "max_pixels": context["max_pixels"],
            "memory_mb": context["memory_mb"],
        }
        if tool == "landcover_classification":
            payload["raster_config"] = context["raster_config"]
        return "research_optical", payload
    from .research_cloud import TOOLS as CLOUD_TOOLS, PAIRED as CLOUD_PAIRED

    if tool in CLOUD_TOOLS:
        payload = {
            "operation": tool,
            "geometry": area,
            "cloud": context["cloud_assets"]["cloud"],
            "options": args,
            "full_resolution": True,
        }
        if tool in CLOUD_PAIRED:
            payload["reference_cloud"] = context["cloud_assets"][
                "reference_cloud"
            ]
        return "research_lidar", payload
    from .research_raster import MODES, PAIRED

    if tool in MODES:
        payload = {
            "operation": tool,
            "geometry": area,
            "image_id": assets["image"]["id"],
            "source_sha256": {assets["image"]["id"]: assets["image"]["sha256"]},
            "raster_config": context["raster_config"],
            "options": args,
            "full_resolution": True,
            "max_pixels": context["max_pixels"],
            "memory_mb": context["memory_mb"],
        }
        if tool in PAIRED:
            payload["after_image_id"] = assets["after_image"]["id"]
            payload["source_sha256"][assets["after_image"]["id"]] = assets[
                "after_image"
            ]["sha256"]
        return "research_raster", payload
    if tool in ("optical_profile", "optical_change"):
        payload = {
            "operation": tool,
            "geometry": area,
            "image_id": assets["image"]["id"],
            "source_sha256": {assets["image"]["id"]: assets["image"]["sha256"]},
            "optical_config": context["optical_config"],
            "options": args,
            "full_resolution": True,
            "max_pixels": context["max_pixels"],
            "memory_mb": context["memory_mb"],
        }
        if tool == "optical_change":
            payload["after_image_id"] = assets["after_image"]["id"]
            payload["source_sha256"][assets["after_image"]["id"]] = assets[
                "after_image"
            ]["sha256"]
        return "research_optical", payload
    from .research_nature import OPERATIONS

    if tool in OPERATIONS:
        return "research_terrain", {
            "operation": tool,
            "image_id": assets["dem"]["id"],
            "geometry": area,
            "source_sha256": assets["dem"]["sha256"],
            "full_resolution": True,
            "options": args,
            "max_pixels": context["max_pixels"],
            "memory_mb": context["memory_mb"],
        }
    if tool in ("terrain_sensitivity", "terrain_autocorrelation"):
        return "research_terrain", {
            "operation": tool,
            "image_id": assets["dem"]["id"],
            "geometry": area,
            "source_sha256": assets["dem"]["sha256"],
            "full_resolution": True,
            "options": args,
        }
    if tool == "network_topology":
        return "research_vector", {
            "operation": tool,
            "geometry": area,
            "layer_id": context["network_layer"]["id"],
            "vector_sha256": context["vector_sha256"],
        }
    if tool == "terrain_summary":
        return "research_terrain", {
            "image_id": assets["dem"]["id"],
            "geometry": area,
            "gradient_method": args["gradient_method"],
            "source_sha256": assets["dem"]["sha256"],
            "full_resolution": True,
        }
    if tool in ("spectral_index", "spectral_change"):
        p = {
            "image_id": assets["image"]["id"],
            "full_resolution": True,
            "max_pixels": context["max_pixels"],
            "memory_mb": context["memory_mb"],
            "tile_size": 256,
            **context["spectral_bands"],
            **args,
        }
        if tool == "spectral_change":
            p.pop("index")
            p["after_image_id"] = assets["after_image"]["id"]
        return tool, p
    if tool == "building_extraction":
        primary, secondary = route_models(
            context["models"],
            args["strategy"],
            context["memory_mb"],
            args.get("model_index"),
        )
        p = {
            k: v
            for k, v in args.items()
            if k not in ("strategy", "model_index")
        }
        role = "building_image" if "building_image" in assets else "image"
        return tool, {
            **p,
            "image_id": assets[role]["id"],
            "aoi": area,
            "model_id": primary["id"],
            "secondary_model_id": secondary["id"] if secondary else None,
            "full_resolution": True,
            "max_pixels": context["max_pixels"],
            "memory_mb": context["memory_mb"],
        }
    if tool in (
        "building_statistics",
        "spatial_statistics",
        "building_terrain",
        "building_reference_validation",
        "building_sensitivity",
    ):
        source = state[args["source_step"]]
        p = {
            "operation": tool,
            "source_job_id": source["job_id"],
            "source_output_sha256": source["output_sha256"],
            "geometry": area,
            "area_m2": context["area_m2"],
        }
        if tool == "building_terrain":
            return "research_terrain", {
                **p,
                "image_id": assets["dem"]["id"],
                "source_sha256": assets["dem"]["sha256"],
                "full_resolution": True,
                "buffer_m": args["buffer_m"],
                "limit": args["limit"],
            }
        if tool == "building_sensitivity":
            other = state[args["comparison_step"]]
            p.update(
                comparison_job_id=other["job_id"],
                comparison_output_sha256=other["output_sha256"],
            )
        if tool == "building_reference_validation":
            p.update(
                reference_layer_id=context["reference_layer"]["id"],
                vector_sha256=context["vector_sha256"],
                iou_threshold=args["iou_threshold"],
            )
        return "research_statistics", p
    raise ValueError("Unknown research tool.")


def execute_internal(kind, project_id, payload, check):
    from geometry.measure import measure_geometry

    check()
    if kind == "research_measure":
        result = measure_geometry(payload["geometry"])
    elif kind == "research_vector":
        expected = payload["vector_sha256"]
        if vector_fingerprint(project_id) != expected:
            raise ValueError(
                "Project vector inputs changed after plan approval."
            )
        if payload["operation"] == "spatial_select":
            from analysis.selection import select_features

            result = select_features(
                project_id, payload["geometry"], **payload["options"]
            )
        elif payload["operation"] == "topology_qa":
            from analysis.topology_qa import review_topology

            result = review_topology(
                project_id, study_area=payload["geometry"], **payload["options"]
            )
        elif payload["operation"] == "network_topology":
            from .research_science import network_topology

            result = network_topology(project_id, payload, check)
        else:
            raise ValueError("Invalid research vector operation.")
        if vector_fingerprint(project_id) != expected:
            raise ValueError("Project vector inputs changed during execution.")
        result["vector_sha256"] = expected
    elif kind == "research_lidar":
        from .research_cloud import execute

        result = execute(project_id, payload, check)
    elif kind == "research_raster":
        from storage.snapshots import analysis_snapshot
        from imagery.store import image_file
        from .research_raster import execute

        with analysis_snapshot(kind, payload) as provenance:
            if provenance["source_sha256"] != payload["source_sha256"]:
                raise ValueError("Native raster source changed after approval.")
            result = execute(
                image_file(payload["image_id"]),
                image_file(payload["after_image_id"])
                if payload.get("after_image_id")
                else None,
                payload,
                check,
            )
            result["provenance"] = provenance
    elif kind == "research_optical":
        from storage.snapshots import analysis_snapshot
        from imagery.store import image_file
        from .research_optical import execute
        from .research_fusion import TOOLS as FUSION_TOOLS, execute as fusion

        if payload["operation"] in FUSION_TOOLS:
            execute = fusion
        with analysis_snapshot(kind, payload) as provenance:
            if provenance["source_sha256"] != payload["source_sha256"]:
                raise ValueError(
                    "Optical source bytes changed after plan approval."
                )
            result = execute(
                image_file(payload["image_id"]),
                image_file(payload["after_image_id"])
                if payload.get("after_image_id")
                else None,
                payload,
                check,
            )
            result["provenance"] = provenance
    elif kind == "research_terrain":
        from storage.snapshots import analysis_snapshot
        from imagery.store import image_file
        from terrain.engine import analyze_area
        from terrain.cancellation import runtime_guard

        with analysis_snapshot(kind, payload) as provenance:
            if (
                provenance["source_sha256"].get(payload["image_id"])
                != payload["source_sha256"]
            ):
                raise ValueError("DEM changed after plan approval.")
            token = runtime_guard.set(check)
            try:
                if payload.get("operation") == "building_terrain":
                    result = building_zones(
                        project_id,
                        payload,
                        image_file(payload["image_id"]),
                        check,
                    )
                elif payload.get("operation") in (
                    "terrain_sensitivity",
                    "terrain_autocorrelation",
                ):
                    from .research_science import terrain_analysis

                    result = terrain_analysis(
                        image_file(payload["image_id"]), payload, check
                    )
                elif payload.get("operation") in (
                    "terrain_morphology",
                    "hydrology_conditioning",
                    "hydrology_flow",
                    "hydrology_network",
                    "terrain_multiscale",
                    "terrain_uncertainty",
                    "hydrology_sensitivity",
                    "hydrology_runoff_scenario",
                    "hydrology_hand",
                    "hydrology_diffusive_wave",
                    "terrain_surface_geometry",
                    "terrain_horizon",
                ):
                    from .research_nature import execute

                    result = execute(
                        image_file(payload["image_id"]), payload, check
                    )
                else:
                    result = analyze_area(
                        image_file(payload["image_id"]),
                        payload["geometry"],
                        "meter",
                        payload["gradient_method"],
                    )
            finally:
                runtime_guard.reset(token)
            result["provenance"] = provenance
    elif kind == "research_statistics":
        from orchestration.queue import get_job

        job = get_job(project_id, payload["source_job_id"])
        if (
            job["status"] != "completed"
            or canonical_hash(job["result"]) != payload["source_output_sha256"]
        ):
            raise ValueError(
                "Upstream scientific evidence is unavailable or changed."
            )
        source = job["result"]
        if (
            payload["operation"] == "spatial_statistics"
            and job["kind"] == "research_vector"
        ):
            from collections import Counter

            result = {
                "matching_features": source["total"],
                "inspected_features": len(source["results"]),
                "sample_geometry_types": dict(
                    Counter(f["geometry"]["type"] for f in source["results"])
                ),
                "truncated": source["total"] > len(source["results"]),
                "warning": "Geometry type counts describe returned features only; not an exhaustive inventory.",
            }
        elif (
            payload["operation"] == "building_statistics"
            and job["kind"] == "building_extraction"
        ):
            from shapely.geometry import shape, mapping
            from shapely.ops import unary_union

            area = shape(payload["geometry"])
            retained = []
            for feature in source["features"]:
                check()
                measure_geometry(feature["geometry"])
                clipped = shape(feature["geometry"]).intersection(area)
                if not clipped.is_empty:
                    retained.append(clipped)
            union = unary_union(retained)

            def polygon_area(geometry):
                if geometry.is_empty:
                    return 0.0
                if geometry.geom_type in ("Polygon", "MultiPolygon"):
                    return measure_geometry(mapping(geometry))["area_m2"]
                if geometry.geom_type == "GeometryCollection":
                    return sum(polygon_area(g) for g in geometry.geoms)
                return 0.0

            union_area = polygon_area(union)
            denominator = payload["area_m2"]
            if union_area > denominator * 1.001:
                raise ValueError(
                    "Candidate coverage is inconsistent with the study area."
                )
            result = {
                "retained_candidates": len(source["features"]),
                "candidate_union_area_m2": union_area,
                "aoi_area_m2": denominator,
                "retained_candidate_coverage_fraction": min(
                    1.0, union_area / denominator
                ),
                "retained_candidates_per_km2": len(source["features"])
                * 1_000_000
                / denominator,
                "truncated": bool(source["truncated"]),
                "confidence_calibrated": False,
                "warning": "Retained image-derived candidates, not a verified building census. "
                "Coverage and density use the entire AOI and may be incomplete, especially with partial imagery or truncated candidates.",
            }
        elif (
            payload["operation"] == "building_reference_validation"
            and job["kind"] == "building_extraction"
        ):
            result = reference_comparison(project_id, payload, source, check)
        elif (
            payload["operation"] == "building_sensitivity"
            and job["kind"] == "building_extraction"
        ):
            from .research_science import building_sensitivity

            result = building_sensitivity(project_id, payload, source, check)
        else:
            raise ValueError(
                "Statistics input does not match its scientific operation."
            )
        result["source_job_id"] = job["id"]
        result["source_output_sha256"] = payload["source_output_sha256"]
    else:
        raise ValueError("Unknown internal research job.")
    check()
    return result


def verify_result(step, context, job):
    """Verify contracts and actual snapshot hashes, then expose only grounded evidence."""
    from math import isfinite

    result = job.get("result")
    if job.get("status") != "completed" or not isinstance(result, dict):
        raise ValueError("Missing successful scientific result.")
    tool = step.tool
    receipt = result.get("research_execution", {})
    submitted = job["payload"].get("_research_receipt")
    clean = {
        k: v for k, v in job["payload"].items() if k != "_research_receipt"
    }
    if (
        not isinstance(submitted, dict)
        or receipt != {**submitted, "payload_sha256": canonical_hash(clean)}
        or receipt.get("software") != context["software"]
        or receipt.get("step_id") != step.id
    ):
        raise ValueError(
            "Execution software, parameters or step identity differs from the approved plan."
        )
    if tool in (
        "building_statistics",
        "spatial_statistics",
        "building_terrain",
        "building_reference_validation",
        "building_sensitivity",
    ):
        if any(
            result.get(key) != clean.get(key)
            for key in ("source_job_id", "source_output_sha256")
        ):
            raise ValueError(
                "Upstream scientific result identity differs from the submitted dependency."
            )
    if tool == "building_sensitivity" and any(
        result.get(k) != clean.get(k)
        for k in ("comparison_job_id", "comparison_output_sha256")
    ):
        raise ValueError(
            "Sensitivity comparison result identity differs from the submitted dependency."
        )
    warnings = []

    def number(name, minimum=None, maximum=None):
        v = result.get(name)
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not isfinite(v)
        ):
            raise ValueError("Missing or nonfinite scientific metric: " + name)
        if (minimum is not None and v < minimum) or (
            maximum is not None and v > maximum
        ):
            raise ValueError(
                "Scientific metric outside its valid range: " + name
            )
        return v

    from .research_nature import OPERATIONS

    if tool in OPERATIONS or tool in (
        "terrain_summary",
        "building_terrain",
        "terrain_sensitivity",
        "terrain_autocorrelation",
        "spectral_index",
        "spectral_change",
        "building_extraction",
    ):
        provenance = result.get("provenance", {})
        expected_roles = (
            ["dem"]
            if tool in OPERATIONS
            or tool
            in (
                "terrain_summary",
                "building_terrain",
                "terrain_sensitivity",
                "terrain_autocorrelation",
            )
            else ["image", "after_image"]
            if tool == "spectral_change"
            else ["image"]
        )
        if (
            tool == "building_extraction"
            and "building_image" in context["assets"]
        ):
            expected_roles = ["building_image"]
        expected = {
            context["assets"][role]["id"]: context["assets"][role]["sha256"]
            for role in expected_roles
        }
        if provenance.get("source_sha256") != expected:
            raise ValueError(
                "Scientific result source bytes do not match approved inputs."
            )
        if tool == "building_extraction":
            primary, secondary = route_models(
                context["models"],
                step.params["strategy"],
                context["memory_mb"],
                step.params.get("model_index"),
            )
            model_hashes = {}
            for model in (primary, secondary):
                if model:
                    model_hashes[model["id"] + ".onnx"] = model[
                        "weights_sha256"
                    ]
                    model_hashes[model["id"] + ".json"] = model[
                        "manifest_sha256"
                    ]
            if provenance.get("model_files_sha256") != model_hashes:
                raise ValueError(
                    "Executed model bytes do not match approved model route."
                )
        for role in expected_roles:
            if not context["assets"][role]["covers_aoi"]:
                warnings.append(
                    role + " footprint does not cover the entire AOI."
                )
        if tool != "building_terrain":
            number("valid_pixels", 1)
    from .research_fusion import TOOLS as FUSION_TOOLS
    from .research_cloud import TOOLS as CLOUD_TOOLS, PAIRED as CLOUD_PAIRED
    from .research_raster import MODES, PAIRED

    if tool in FUSION_TOOLS:
        from .research_fusion_verify import verify

        other = (
            "dem" if tool == "terrain_optical_association" else "after_image"
        )
        expected = {
            context["assets"][role]["id"]: context["assets"][role]["sha256"]
            for role in ("image", other)
        }
        if result.get("provenance", {}).get("source_sha256") != expected:
            raise ValueError("Cross-domain source identity mismatch.")
        metrics = verify(tool, step.params, context, result, number)
    elif tool in CLOUD_TOOLS:
        cloud = context["cloud_assets"]["cloud"]
        if (
            result.get("source_sha256") != cloud["sha256"]
            or result.get("horizontal_epsg") != cloud["epsg"]
            or result.get("vertical_datum") != cloud["datum"]
        ):
            raise ValueError("Point cloud source identity mismatch.")
        n = number("input_points", 1, cloud["points"])
        total = number("source_points", cloud["points"], cloud["points"])
        if type(n) is not int or type(total) is not int:
            raise ValueError("Invalid cloud count.")
        metrics = {"input_points": n, "source_points": total}
        if tool in CLOUD_PAIRED:
            reference = context["cloud_assets"]["reference_cloud"]
            if result.get("reference_sha256") != reference["sha256"]:
                raise ValueError("Reference point cloud identity mismatch.")
            metrics["reference_points"] = number(
                "reference_points", 1, reference["points"]
            )
            metrics["reference_source_points"] = number(
                "reference_source_points",
                reference["points"],
                reference["points"],
            )
        if tool == "lidar_quality":
            low = number("minimum_z_m")
            high = number("maximum_z_m", low)
            metrics.update(
                unique_points=number("unique_points", 1, n),
                minimum_z_m=low,
                maximum_z_m=high,
                median_z_m=number("median_z_m", low, high),
            )
        elif tool == "lidar_geometry":
            metrics.update(
                valid_neighborhoods=number("valid_neighborhoods", 1, n),
                mean_roughness_m=number("mean_roughness_m", 0),
                mean_planarity=number("mean_planarity", 0, 1),
            )
        elif tool == "lidar_stream_radius":
            tiles = number("occupied_tiles", 1, min(n, 100000))
            pairs = number("directed_neighbor_pairs", 0, n * (n - 1))
            mean = number("mean_neighbors", 0, n - 1)
            if (
                type(tiles) is not int
                or type(pairs) is not int
                or pairs % 2
                or abs(mean - pairs / n) > 1e-9
            ):
                raise ValueError("Invalid symmetric neighborhood accounting.")
            metrics.update(
                occupied_tiles=tiles,
                directed_neighbor_pairs=pairs,
                mean_neighbors=mean,
                halo_point_visits=number("halo_point_visits", n, 50_000_000),
            )
        elif tool == "lidar_registration":
            import numpy as np

            rot = np.asarray(result["rotation_matrix"], float)
            shift = np.asarray(result["translation_m"], float)
            if (
                rot.shape != (3, 3)
                or shift.shape != (3,)
                or not np.isfinite(rot).all()
                or not np.isfinite(shift).all()
                or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-8)
                or abs(np.linalg.det(rot) - 1) > 1e-8
            ):
                raise ValueError(
                    "Registration is not a proper rigid transform."
                )
            count = number("inlier_points", 1, n)
            fraction = number("inlier_fraction", 0, 1)
            if abs(fraction - count / n) > 1e-12:
                raise ValueError("Registration inlier arithmetic mismatch.")
            if type(result["converged"]) is not bool:
                raise ValueError("Invalid convergence flag.")
            metrics.update(
                inlier_points=count,
                inlier_fraction=fraction,
                inlier_rmse_m=number(
                    "inlier_rmse_m", 0, step.params["max_distance_m"] + 1e-8
                ),
                before_rmse_m=number("before_rmse_m", 0),
                after_rmse_m=number("after_rmse_m", 0),
                iterations=number(
                    "iterations", 1, step.params["max_iterations"]
                ),
                converged=int(result["converged"]),
            )
            if not result["converged"]:
                warnings.append("ICP iteration tolerance was not reached.")
        elif tool == "lidar_covariance_change":
            cores = number("core_count", 1, metrics["reference_points"])
            tested = number("tested_cores", 1, cores)
            unknown = number("unsupported_cores", 0, cores)
            significant = number("fdr_significant_cores", 0, tested)
            if tested + unknown != cores:
                raise ValueError("Covariance core partition mismatch.")
            for k in (
                "horizontal_sigma_m",
                "vertical_sigma_m",
                "registration_sigma_m",
            ):
                if number(k, 0) != step.params[k]:
                    raise ValueError(
                        "Covariance uncertainty differs from approval."
                    )
            metrics.update(
                core_count=cores,
                tested_cores=tested,
                unsupported_cores=unknown,
                fdr_significant_cores=significant,
            )
        elif tool == "lidar_canopy":
            valid = number("supported_returns", 1, n)
            unknown = number("unsupported_returns", 0, n)
            if valid + unknown != n:
                raise ValueError("Canopy return support mismatch.")
            metrics.update(
                supported_returns=valid,
                unsupported_returns=unknown,
                negative_height_returns=number(
                    "negative_height_returns", 0, valid
                ),
                occupied_cells=number("occupied_cells", 1, valid),
                return_fraction_above_threshold=number(
                    "return_fraction_above_threshold", 0, 1
                ),
            )
        else:
            count = number(
                "shared_cells", 1, min(n, metrics["reference_points"])
            )
            area = number("common_area_m2", 0)
            gain = number("gain_volume_m3", 0)
            loss = number("loss_volume_m3", 0)
            net = number("net_volume_m3")
            if abs(area - count * step.params["cell_size_m"] ** 2) > max(
                1e-8, area * 1e-12
            ) or abs(net - (gain - loss)) > max(1e-8, (gain + loss) * 1e-12):
                raise ValueError(
                    "Point-cloud surface volume arithmetic mismatch."
                )
            metrics.update(
                shared_cells=count,
                common_area_m2=area,
                gain_volume_m3=gain,
                loss_volume_m3=loss,
                net_volume_m3=net,
            )
    elif tool in MODES:
        from .research_raster_verify import verify

        expected = {
            context["assets"][role]["id"]: context["assets"][role]["sha256"]
            for role in (
                ("image", "after_image") if tool in PAIRED else ("image",)
            )
        }
        if result.get("provenance", {}).get("source_sha256") != expected:
            raise ValueError("Native raster source identity mismatch.")
        metrics = verify(tool, step.params, context, result, number)
    elif tool in ("optical_profile", "optical_change"):
        expected_roles = (
            ("image", "after_image") if tool == "optical_change" else ("image",)
        )
        expected = {
            context["assets"][role]["id"]: context["assets"][role]["sha256"]
            for role in expected_roles
        }
        if (
            result.get("provenance", {}).get("source_sha256") != expected
            or result.get("index") != step.params["index"]
        ):
            raise ValueError(
                "Optical result source or index differs from approval."
            )
        n = number("valid_pixels", 1)
        covered = number("covered_pixels", n)
        from geometry.research_grid import grid_cap

        cap = grid_cap(tool, context["max_pixels"], context["memory_mb"])
        window = number("window_pixels", covered, cap)
        before = number("before_valid_pixels", n, covered)
        qa = number("qa_valid_pixels", before, covered)
        cell = number("cell_area_m2", 1e-12)
        if any(type(x) is not int for x in (n, covered, window, before, qa)):
            raise ValueError("Optical support counts must be integers.")
        digest = result.get("support_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Missing optical support identity.")
        fraction = number("valid_fraction", 0, 1)
        if abs(fraction - n / covered) > 1e-12:
            raise ValueError("Optical support fraction mismatch.")
        metrics = {
            "valid_pixels": n,
            "covered_pixels": covered,
            "window_pixels": window,
            "qa_valid_pixels": qa,
            "before_valid_pixels": before,
            "cell_area_m2": cell,
            "valid_fraction": fraction,
        }
        if tool == "optical_profile":
            lo = number("index_min")
            hi = number("index_max", lo)
            metrics.update(
                index_min=lo,
                index_max=hi,
                index_mean=number("index_mean", lo, hi),
                index_sd=number("index_sd", 0),
            )
            q = [
                number(k, lo, hi)
                for k in ("index_p05", "index_median", "index_p95")
            ]
            if q != sorted(q) or n != before:
                raise ValueError(
                    "Optical profile support or quantiles inconsistent."
                )
            metrics.update(zip(("index_p05", "index_median", "index_p95"), q))
            selected = number("selected_pixels", 0, n)
            area = number("selected_area_m2", 0)
            ratio = number("selected_fraction", 0, 1)
            if (
                type(selected) is not int
                or abs(area - selected * cell) > max(1e-8, area * 1e-12)
                or abs(ratio - selected / n) > 1e-12
            ):
                raise ValueError("Optical threshold area mismatch.")
            metrics.update(
                selected_pixels=selected,
                selected_area_m2=area,
                selected_fraction=ratio,
            )
        else:
            after = number("after_valid_pixels", n, covered)
            after_qa = number("after_qa_valid_pixels", after, covered)
            counts = {
                k: number(k, 0, n)
                for k in ("gain_pixels", "loss_pixels", "stable_pixels")
            }
            if (
                any(
                    type(x) is not int
                    for x in (after, after_qa, *counts.values())
                )
                or sum(counts.values()) != n
            ):
                raise ValueError("Optical transition counts mismatch.")
            b = number("before_mean")
            a = number("after_mean")
            delta = number("mean_change")
            absolute = number("mean_absolute_change", 0)
            if (
                abs(a - b - delta) > max(1e-9, abs(delta) * 1e-12)
                or abs(delta) > absolute + 1e-9
            ):
                raise ValueError("Optical paired change arithmetic mismatch.")
            metrics.update(
                after_valid_pixels=after,
                after_qa_valid_pixels=after_qa,
                before_mean=b,
                after_mean=a,
                mean_change=delta,
                mean_absolute_change=absolute,
                **counts,
            )
    elif tool == "measure":
        area = number("area_m2", 0)
        if abs(area - context["area_m2"]) > max(
            0.001, context["area_m2"] * 1e-9
        ):
            raise ValueError("AOI area differs from approved geometry.")
        metrics = {"area_m2": area, "perimeter_m": number("perimeter_m", 0)}
    elif tool == "terrain_summary":
        low = number("elevation_min_m")
        high = number("elevation_max_m")
        metrics = {
            "elevation_min_m": low,
            "elevation_max_m": high,
            "elevation_mean_m": number("elevation_mean_m", low, high),
            "mean_slope_deg": number("mean_slope_deg", 0, 90),
            "maximum_slope_deg": number("maximum_slope_deg", 0, 90),
            "valid_pixels": number("valid_pixels", 1),
        }
        if metrics["mean_slope_deg"] > metrics["maximum_slope_deg"]:
            raise ValueError("Mean slope exceeds maximum slope.")
    elif tool in OPERATIONS:
        n = number("valid_pixels", 1)
        covered = number("covered_pixels", n)
        from geometry.research_grid import grid_cap

        window = number(
            "window_pixels",
            covered,
            grid_cap(tool, context["max_pixels"], context["memory_mb"]),
        )
        if any(type(x) is not int for x in (n, covered, window)):
            raise ValueError("Native support counts must be integers.")
        cell = number("cell_area_m2", 1e-12)
        metrics = {
            "valid_pixels": n,
            "covered_pixels": covered,
            "window_pixels": window,
            "cell_area_m2": cell,
            "source_overlap_pct": number("source_overlap_pct", 0, 100),
            "valid_fraction": number("valid_fraction", 0, 1),
        }
        digest = result.get("support_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Missing native spatial support identity.")
        if abs(metrics["valid_fraction"] - n / covered) > 1e-12:
            raise ValueError("Native support arithmetic mismatch.")
        if tool in ("terrain_surface_geometry", "terrain_horizon"):
            from .research_spatial_extensions import verify

            metrics = verify(
                tool, step.params, result, number, metrics, n, cell
            )
        elif tool == "hydrology_diffusive_wave":
            from .research_hazards import curve_number_depth

            expected = (
                curve_number_depth(
                    step.params["rainfall_mm"], step.params["curve_number"]
                )
                / 1000
                * n
                * cell
            )
            for k in ("generated_volume_m3", "stored_volume_m3"):
                metrics[k] = number(k, 0)
                if abs(metrics[k] - expected) > max(1e-8, expected * 1e-9):
                    raise ValueError("Diffusive-wave volume mismatch.")
            residual = number("mass_residual_m3", 0, max(1e-8, expected * 1e-9))
            if (
                abs(
                    residual
                    - abs(
                        metrics["generated_volume_m3"]
                        - metrics["stored_volume_m3"]
                    )
                )
                > 1e-8
            ):
                raise ValueError("Mass residual mismatch.")
            mean = number("mean_final_depth_m", 0)
            maximum = number("maximum_final_depth_m", mean - 1e-12)
            peak = number("peak_depth_m", maximum)
            wet = number("wet_pixels", 0, n)
            area = number("wet_area_m2", 0)
            err = number("refinement_mean_absolute_depth_m", 0)
            met = number("refinement_target_met", 0, 1)
            steps = number(
                "fine_steps", 2 * step.params["steps"], 2 * step.params["steps"]
            )
            limited = number("limited_cell_steps", 0, n * steps)
            if (
                abs(mean * n * cell - expected) > max(1e-8, expected * 1e-9)
                or abs(wet * cell - area) > 1e-8
                or met != int(err <= step.params["refinement_tolerance_m"])
            ):
                raise ValueError(
                    "Diffusive-wave support or refinement mismatch."
                )
            metrics.update(
                mass_residual_m3=residual,
                mean_final_depth_m=mean,
                maximum_final_depth_m=maximum,
                peak_depth_m=peak,
                wet_pixels=wet,
                wet_area_m2=area,
                refinement_mean_absolute_depth_m=err,
                refinement_target_met=met,
                fine_steps=steps,
                limited_cell_steps=limited,
            )
            ledger = result.get('water_budget_timeseries')
            timing = step.params.get('runoff_timing', 'uniform_effective')
            weights = step.params.get('rainfall_weights') or [1.0]
            if (
                result.get('runoff_timing') != timing
                or result.get('rainfall_weights') != weights
                or not isinstance(ledger, list)
                or not 1 <= len(ledger) <= 201
            ):
                raise ValueError(
                    'Storm timing or bounded water budget differs from approval.'
                )
            import numpy as np

            duration = step.params['duration_s']
            breaks = np.linspace(0, duration, len(weights) + 1)
            cumulative = np.r_[0.0, np.cumsum(weights) / sum(weights)]
            previous = 0.0
            for entry in ledger:
                t = entry.get('time_s')
                if (
                    type(t) not in (float, int)
                    or not previous < t <= duration
                    or any(
                        type(entry.get(k)) not in (float, int)
                        or not isfinite(entry[k])
                        or entry[k] < 0
                        for k in [
                            'cumulative_runoff_mm',
                            'stored_volume_m3',
                            'input_volume_m3',
                            'maximum_depth_m',
                        ]
                    )
                ):
                    raise ValueError('Invalid storm water-budget record.')
                target = (
                    expected * t / duration
                    if timing == 'uniform_effective'
                    else curve_number_depth(
                        step.params['rainfall_mm']
                        * float(np.interp(t, breaks, cumulative)),
                        step.params['curve_number'],
                    )
                    / 1000
                    * n
                    * cell
                )
                if (
                    abs(entry['input_volume_m3'] - target)
                    > max(1e-8, target * 1e-9)
                    or abs(entry['stored_volume_m3'] - target)
                    > max(1e-8, target * 1e-9)
                    or abs(
                        entry['cumulative_runoff_mm'] / 1000 * n * cell - target
                    )
                    > max(1e-8, target * 1e-9)
                ):
                    raise ValueError(
                        'Temporal water budget differs from approved rainfall.'
                    )
                previous = t
            if abs(previous - duration) > 1e-9:
                raise ValueError('Storm ledger does not reach the final time.')
            if not met:
                warnings.append(
                    "Coarse/fine depth tolerance not met; numerical scenario remains inconclusive."
                )
        elif tool == "hydrology_runoff_scenario":
            from .research_hazards import curve_number_depth

            rain = step.params["rainfall_mm"]
            depth = curve_number_depth(rain, step.params["curve_number"])
            expected = {
                "rainfall_volume_m3": rain / 1000 * cell * n,
                "runoff_depth_mm": depth,
                "generated_runoff_volume_m3": depth / 1000 * cell * n,
                "terminal_runoff_volume_m3": depth / 1000 * cell * n,
                "runoff_fraction": depth / rain if rain else 0.0,
            }
            for key, value in expected.items():
                metrics[key] = number(key, 0)
                if abs(metrics[key] - value) > max(1e-8, abs(value) * 1e-9):
                    raise ValueError("Runoff volume arithmetic mismatch.")
            metrics["runoff_volume_residual_m3"] = number(
                "runoff_volume_residual_m3",
                0,
                max(1e-8, expected["generated_runoff_volume_m3"] * 1e-9),
            )
            metrics["terminal_cells"] = number("terminal_cells", 1, n)
        elif tool == "hydrology_hand":
            supported = number("supported_pixels", 1, n)
            unknown = number("unsupported_pixels", 0, n)
            low = number("low_relative_height_pixels", 0, supported)
            channels = number("channel_cells", 1, supported)
            area = number("low_relative_height_area_m2", 0)
            fraction = number("low_relative_height_fraction", 0, 1)
            if (
                any(
                    type(x) is not int
                    for x in (supported, unknown, low, channels)
                )
                or supported + unknown != n
                or low < channels
                or abs(area - low * cell) > max(1e-8, area * 1e-12)
                or abs(fraction - low / supported) > 1e-12
            ):
                raise ValueError(
                    "Drainage height support or area arithmetic mismatch."
                )
            metrics.update(
                supported_pixels=supported,
                unsupported_pixels=unknown,
                channel_cells=channels,
                low_relative_height_pixels=low,
                low_relative_height_area_m2=area,
                low_relative_height_fraction=fraction,
                height_mean_m=number("height_mean_m", 0),
                height_p95_m=number("height_p95_m", 0),
            )
        elif tool == "terrain_multiscale":
            common = number("common_pixels", 1, n)
            rows = result["scales"]
            if [row["radius"] for row in rows] != step.params["radii"]:
                raise ValueError("Terrain scale sequence differs.")
            import math

            for row in rows:
                if (
                    any(
                        isinstance(row[k], bool)
                        or not isinstance(row[k], (int, float))
                        or not math.isfinite(row[k])
                        for k in (
                            "tri_mean_m",
                            "tpi_mean_m",
                            "tpi_sd_m",
                            "radius_east_m",
                            "radius_north_m",
                        )
                    )
                    or min(row["tri_mean_m"], row["tpi_sd_m"]) < 0
                    or min(row["radius_east_m"], row["radius_north_m"]) <= 0
                ):
                    raise ValueError("Invalid multiscale terrain evidence.")
                for k in ("tri_mean_m", "tpi_mean_m", "tpi_sd_m"):
                    metrics[f"{k}_r{row['radius']}"] = row[k]
            metrics.update(
                common_pixels=common,
                tri_scale_difference_m=number("tri_scale_difference_m"),
            )
            if (
                abs(
                    metrics["tri_scale_difference_m"]
                    - (rows[-1]["tri_mean_m"] - rows[0]["tri_mean_m"])
                )
                > 1e-9
            ):
                raise ValueError("TRI scale difference mismatch.")
        elif tool == "terrain_uncertainty":
            import numpy as np

            values = result["realizations"]
            if (
                not isinstance(values, list)
                or len(values) != step.params["samples"]
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not 0 <= v <= 90
                    for v in values
                )
            ):
                raise ValueError("Invalid uncertainty realizations.")
            metrics["common_pixels"] = number("common_pixels", 1, n)
            metrics["baseline_slope_deg"] = number("baseline_slope_deg", 0, 90)
            low, high = np.quantile(values, [0.025, 0.975])
            sd = float(np.std(values, ddof=1))
            for key, expected in (
                ("mean_slope_deg", np.mean(values)),
                ("slope_sd_deg", sd),
                ("slope_low_deg", low),
                ("slope_high_deg", high),
                ("mean_mc_standard_error_deg", sd / len(values) ** 0.5),
            ):
                metrics[key] = number(key, 0, 90)
                if abs(metrics[key] - expected) > 1e-10:
                    raise ValueError("DEM uncertainty statistic mismatch.")
        elif tool == "hydrology_sensitivity":
            rows = result["pairs"]
            if [(row["a"], row["b"]) for row in rows] != [
                ("d8", "dinf"),
                ("d8", "mfd"),
                ("dinf", "mfd"),
            ]:
                raise ValueError("Routing comparison pair mismatch.")
            differences = []
            ious = []
            for row in rows:
                a, b = row["a"], row["b"]
                union = row["threshold_union_cells"]
                hit = row["threshold_intersection_cells"]
                value = row["threshold_iou"]
                difference = row["mean_absolute_log1p_difference"]
                if (
                    type(union) is not int
                    or type(hit) is not int
                    or not 0 <= hit <= union <= n
                    or isinstance(difference, bool)
                    or not isinstance(difference, (int, float))
                    or not isfinite(difference)
                    or difference < 0
                ):
                    raise ValueError("Invalid routing comparison counts.")
                if (union == 0 and value is not None) or (
                    union
                    and (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not isfinite(value)
                        or abs(value - hit / union) > 1e-12
                    )
                ):
                    raise ValueError("Routing mask IoU mismatch.")
                differences.append(difference)
                metrics[f"log1p_difference_{a}_{b}"] = difference
                if value is not None:
                    ious.append(value)
                    metrics[f"threshold_iou_{a}_{b}"] = value
            metrics["maximum_log1p_difference"] = number(
                "maximum_log1p_difference", 0
            )
            if metrics["maximum_log1p_difference"] != max(differences):
                raise ValueError("Maximum routing difference mismatch.")
            if ious:
                metrics["minimum_threshold_iou"] = number(
                    "minimum_threshold_iou", 0, 1
                )
                if metrics["minimum_threshold_iou"] != min(ious):
                    raise ValueError("Minimum routing IoU mismatch.")
            elif "minimum_threshold_iou" in result:
                raise ValueError("Undefined routing IoU reported.")
        elif tool == "terrain_morphology":
            for k, lo, hi in (
                ("gradient_pixels", 1, n),
                ("directional_pixels", 0, n),
                ("mean_slope_deg", 0, 90),
                ("maximum_slope_deg", 0, 90),
                ("mean_tri_m", 0, None),
                ("mean_tpi_m", None, None),
                ("mean_laplacian_per_m", None, None),
                ("aspect_resultant", 0, 1),
            ):
                metrics[k] = number(k, lo, hi)
            if (
                metrics["directional_pixels"] > metrics["gradient_pixels"]
                or metrics["mean_slope_deg"] > metrics["maximum_slope_deg"]
            ):
                raise ValueError(
                    "Morphology support or slope range inconsistent."
                )
            if "circular_mean_aspect_deg" in result:
                metrics["circular_mean_aspect_deg"] = number(
                    "circular_mean_aspect_deg", 0, 360
                )
        elif tool == "hydrology_conditioning":
            for k in ("before_terminal_cells", "after_terminal_cells"):
                metrics[k] = number(k, 1, n)
        else:
            if result.get("routing") != step.params.get("routing", "d8"):
                raise ValueError("Routing method mismatch.")
            for k, lo, hi in (
                ("terminal_cells", 1, n),
                ("terminal_contribution_cells", 0, None),
                ("conservation_error_cells", 0, max(1e-7, n * 1e-9)),
                ("maximum_contributing_cells", 1, n + 1e-7),
                ("maximum_contributing_area_m2", cell, None),
                ("mean_contributing_cells", 1, n + 1e-7),
            ):
                metrics[k] = number(k, lo, hi)
            if (
                abs(
                    abs(metrics["terminal_contribution_cells"] - n)
                    - metrics["conservation_error_cells"]
                )
                > 1e-10
                or abs(
                    metrics["maximum_contributing_area_m2"]
                    - metrics["maximum_contributing_cells"] * cell
                )
                > max(1e-8, metrics["maximum_contributing_area_m2"] * 1e-12)
                or metrics["mean_contributing_cells"]
                > metrics["maximum_contributing_cells"] + 1e-9
            ):
                raise ValueError(
                    "Contributing area conservation or arithmetic mismatch."
                )
            if tool == "hydrology_network":
                for k, lo, hi in (
                    ("channel_cells", 0, n),
                    ("channel_edges", 0, n),
                    ("channel_length_m", 0, None),
                    ("drainage_density_m_per_km2", 0, None),
                    ("maximum_channel_order", 0, n),
                    ("dominant_basin_cells", 1, n),
                    ("dominant_basin_area_m2", cell, None),
                    ("dominant_basin_fraction", 0, 1),
                ):
                    metrics[k] = number(k, lo, hi)
                if (
                    metrics["channel_edges"] > metrics["channel_cells"]
                    or metrics["maximum_channel_order"]
                    > metrics["channel_cells"]
                    or abs(
                        metrics["dominant_basin_fraction"]
                        - metrics["dominant_basin_cells"] / n
                    )
                    > 1e-12
                    or abs(
                        metrics["dominant_basin_area_m2"]
                        - metrics["dominant_basin_cells"] * cell
                    )
                    > max(1e-8, n * cell * 1e-12)
                    or abs(
                        metrics["drainage_density_m_per_km2"]
                        - metrics["channel_length_m"] / (n * cell / 1e6)
                    )
                    > max(1e-8, metrics["drainage_density_m_per_km2"] * 1e-12)
                ):
                    raise ValueError(
                        "Drainage network or watershed arithmetic mismatch."
                    )
        if tool in (
            "hydrology_conditioning",
            "hydrology_flow",
            "hydrology_network",
        ):
            method = step.params["conditioning"]
            if result.get("conditioning_method") != method:
                raise ValueError(
                    "DEM conditioning method differs from the approved plan."
                )
            if method == "fill":
                count = number("conditioned_cells", 0, n)
                flat = number("flat_routing_cells", 0, n)
                depth = number("maximum_fill_depth_m", 0)
                total = number("total_fill_depth_m", 0)
                volume = number("fill_volume_m3", 0)
                if (
                    any(type(x) is not int for x in (count, flat))
                    or depth > total + 1e-9
                    or total > count * depth + max(1e-8, total * 1e-12)
                    or abs(volume - total * cell) > max(1e-8, volume * 1e-12)
                ):
                    raise ValueError(
                        "Depression fill volume or count inconsistent."
                    )
                metrics.update(
                    conditioned_cells=count,
                    flat_routing_cells=flat,
                    maximum_fill_depth_m=depth,
                    fill_volume_m3=volume,
                )
            elif method == "breach":
                completed = number("breached_pits", 0, 64)
                unresolved = number("unresolved_pits", 0, 64)
                carved = number("breach_carved_cells", 0, n)
                depth = number("breach_maximum_cut_m", 0)
                total = number("breach_total_excavation_depth_m", 0)
                volume = number("excavation_volume_m3", 0)
                if (
                    any(
                        type(x) is not int
                        for x in (completed, unresolved, carved)
                    )
                    or completed + unresolved > 64
                    or depth > total + 1e-9
                    or abs(volume - total * cell) > max(1e-8, volume * 1e-12)
                ):
                    raise ValueError(
                        "Depression breach volume or count inconsistent."
                    )
                metrics.update(
                    breached_pits=completed,
                    unresolved_pits=unresolved,
                    breach_carved_cells=carved,
                    breach_maximum_cut_m=depth,
                    excavation_volume_m3=volume,
                )
                if unresolved:
                    warnings.append(
                        "Bounded breaching left unresolved pits; drainage is not fully conditioned."
                    )
    elif tool == "terrain_sensitivity":
        metrics = {
            k: number(k, 0, 90)
            for k in (
                "horn_mean_slope_deg",
                "zt_mean_slope_deg",
                "absolute_mean_slope_difference_deg",
            )
        }
        metrics["valid_pixels"] = number("valid_pixels", 1)
        if (
            abs(
                abs(
                    metrics["horn_mean_slope_deg"]
                    - metrics["zt_mean_slope_deg"]
                )
                - metrics["absolute_mean_slope_difference_deg"]
            )
            > 1e-9
        ):
            raise ValueError("Slope sensitivity arithmetic mismatch.")
    elif tool == "terrain_autocorrelation":
        metrics = {
            "moran_i": number("moran_i"),
            "p_two_sided": number("p_two_sided", 0, 1),
            "valid_pixels": number("valid_pixels", 3),
            "undirected_edges": number("undirected_edges", 1),
        }
    elif tool == "network_topology":
        metrics = {
            k: number(k, 0)
            for k in (
                "nodes",
                "edges",
                "directed_arcs",
                "weak_components",
                "isolated_nodes",
                "total_edge_length_m",
            )
        }
        if (
            result.get("vector_sha256") != context["vector_sha256"]
            or metrics["weak_components"] > metrics["nodes"]
            or metrics["directed_arcs"] > 2 * metrics["edges"]
        ):
            raise ValueError("Network evidence inconsistent.")
    elif tool == "building_sensitivity":
        metrics = {
            k: number(k, 0)
            for k in (
                "first_candidates",
                "second_candidates",
                "candidate_count_difference",
                "union_area_difference_m2",
            )
        }
        if result.get("union_iou") is not None:
            metrics["union_iou"] = number("union_iou", 0, 1)
    elif tool == "building_terrain":
        metrics = {
            "sampled_candidates": number("sampled_candidates", 0),
            "valid_zones": number("valid_zones", 0),
            "unavailable_zones": number("unavailable_zones", 0),
        }
        if (
            metrics["valid_zones"] + metrics["unavailable_zones"]
            != metrics["sampled_candidates"]
        ):
            raise ValueError("Terrain sampling counts are inconsistent.")
        if metrics["valid_zones"]:
            metrics["mean_of_zone_mean_slopes_deg"] = number(
                "mean_of_zone_mean_slopes_deg", 0, 90
            )
        else:
            warnings.append(
                "No candidate zone contained usable DEM slope neighborhoods."
            )
    elif tool in ("building_extraction", "spectral_index", "spectral_change"):
        valid = number("valid_pixels", 1)
        metrics = {
            "valid_pixels": valid,
            "returned_candidates": len(result.get("features", [])),
        }
        if tool == "spectral_change":
            metrics.update(
                gain_pixels=number("gain_pixels", 0, valid),
                loss_pixels=number("loss_pixels", 0, valid),
            )
            if metrics["gain_pixels"] + metrics["loss_pixels"] > valid:
                raise ValueError("Change categories exceed valid support.")
        else:
            metrics["classified_pixels"] = number("classified_pixels", 0, valid)
        if tool == "building_extraction":
            summary = result.get("summary", {})
            if summary.get("candidate_count") != metrics["returned_candidates"]:
                raise ValueError("Building candidate count is inconsistent.")
            metrics["candidate_count"] = summary["candidate_count"]
            if result.get("ensemble"):
                uncertainty = result["ensemble"]["uncertainty"]
                for key in (
                    "mean_disagreement",
                    "mean_binary_entropy",
                    "high_disagreement_fraction",
                ):
                    v = uncertainty[key]
                    if (
                        isinstance(v, bool)
                        or not isinstance(v, (int, float))
                        or not isfinite(v)
                        or not 0 <= v <= 1
                    ):
                        raise ValueError("Invalid ensemble uncertainty field.")
                    metrics[key] = v
                warnings.append(
                    "Model disagreement and entropy are not calibrated error probabilities."
                )
            warnings.append(
                "Uncalibrated image-derived candidate footprints; independent reference accuracy not established."
            )
        else:
            warnings.append(
                "Spectral statistics use full-image support, not an AOI clip."
            )
    elif tool == "spatial_select":
        metrics = {
            "matching_features": number("total", 0),
            "returned_features": len(result["results"]),
        }
        if (
            result.get("vector_sha256") != context["vector_sha256"]
            or metrics["returned_features"] > metrics["matching_features"]
        ):
            raise ValueError("Spatial selection evidence is inconsistent.")
        if metrics["returned_features"] < metrics["matching_features"]:
            warnings.append("Returned feature page is incomplete.")
    elif tool == "topology_qa":
        metrics = {
            "checked_features": number("checked_features", 0),
            "issue_count": number("issue_count", 0),
        }
        if (
            result.get("vector_sha256") != context["vector_sha256"]
            or sum(result["counts"].values()) != metrics["issue_count"]
        ):
            raise ValueError("Topology evidence is inconsistent.")
    elif tool == "building_reference_validation":
        metrics = {
            k: number(k, 0)
            for k in (
                "predictions",
                "references",
                "matched",
                "false_positives",
                "false_negatives",
            )
        }
        if (
            metrics["matched"] + metrics["false_positives"]
            != metrics["predictions"]
            or metrics["matched"] + metrics["false_negatives"]
            != metrics["references"]
        ):
            raise ValueError("Reference matching counts are inconsistent.")
        if result.get("vector_sha256") != context["vector_sha256"]:
            raise ValueError("Reference layer differs from approved source.")
        tp = metrics["matched"]
        n = metrics["predictions"]
        m = metrics["references"]
        for key, expected in (
            ("precision", tp / n if n else None),
            ("recall", tp / m if m else None),
            ("f1", 2 * tp / (n + m) if n + m else None),
        ):
            if expected is None:
                if result.get(key) is not None:
                    raise ValueError(
                        "Undefined reference metric was reported as a number."
                    )
            else:
                metrics[key] = number(key, 0, 1)
                if abs(metrics[key] - expected) > 1e-12:
                    raise ValueError(
                        "Reference metric arithmetic is inconsistent."
                    )
        if result.get("comparison_evidence") is not None:
            from .research_statistics import validate_cohort

            validate_cohort(
                result["comparison_evidence"],
                metrics,
                step.params["iou_threshold"],
            )
        warnings.append(
            "Reference comparison uses the operator-designated reference, not an independently certified accuracy benchmark."
        )
    elif tool == "building_statistics":
        metrics = {
            k: number(
                k, 0, 1 if k == "retained_candidate_coverage_fraction" else None
            )
            for k in (
                "retained_candidates",
                "candidate_union_area_m2",
                "aoi_area_m2",
                "retained_candidate_coverage_fraction",
                "retained_candidates_per_km2",
            )
        }
    else:
        metrics = {
            "matching_features": number("matching_features", 0),
            "inspected_features": number("inspected_features", 0),
        }
        if metrics["inspected_features"] > metrics["matching_features"]:
            raise ValueError(
                "Spatial statistics exceed the matching population."
            )
    if "preview" in result:
        from .research_preview import validate_preview

        validate_preview(result["preview"], metrics["valid_pixels"])
    if result.get("truncated"):
        warnings.append(
            "Output is truncated; do not generalize to the full population."
        )
    for name in ("warning", "note"):
        if isinstance(result.get(name), str):
            warnings.append(result[name][:1000])
    return {
        "metrics": metrics,
        "limitations": warnings,
        "output_sha256": canonical_hash(result),
        "verification": "contract_and_input_identity_checked",
        "accuracy_validation": "not independently established",
        "artifacts": sorted(result.get("artifacts", {})),
    }


def _area(geometry):
    from shapely.geometry import mapping
    from geometry.measure import measure_geometry

    if geometry.is_empty:
        return 0.0
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return measure_geometry(mapping(geometry))["area_m2"]
    if geometry.geom_type == "GeometryCollection":
        return sum(_area(g) for g in geometry.geoms)
    return 0.0


def _source(project, payload):
    from orchestration.queue import get_job

    job = get_job(project, payload["source_job_id"])
    if (
        job["kind"] != "building_extraction"
        or job["status"] != "completed"
        or canonical_hash(job["result"]) != payload["source_output_sha256"]
    ):
        raise ValueError("Building dependency is unavailable or changed.")
    return job["result"]


def building_zones(project, payload, dem_path, check):
    """Per-candidate metric ring, clipped to AOI; overlapping rings are not
    treated as independent area or merged into an area-weighted slope."""
    import math
    import rasterio
    from pyproj import Transformer
    from shapely.geometry import shape, mapping
    from shapely.ops import transform
    from terrain.engine import analyze_area, _check_dem
    from imagery.raster import RasterError
    from geometry.measure import GeometryError

    source = _source(project, payload)
    with rasterio.open(dem_path) as src:
        _check_dem(src)
        forward = Transformer.from_crs(
            "EPSG:4326", src.crs, always_xy=True
        ).transform
        inverse = Transformer.from_crs(
            src.crs, "EPSG:4326", always_xy=True
        ).transform
    aoi = transform(forward, shape(payload["geometry"]))
    rows = []
    for f in source["features"][: payload["limit"]]:
        check()
        geom = transform(forward, shape(f["geometry"]))
        zone = (
            geom.buffer(payload["buffer_m"]).difference(geom).intersection(aoi)
        )
        row = {"candidate_id": f["id"]}
        try:
            if zone.is_empty or zone.geom_type not in (
                "Polygon",
                "MultiPolygon",
            ):
                raise ValueError("No polygonal surrounding zone inside AOI.")
            data = analyze_area(
                dem_path, mapping(transform(inverse, zone)), "meter", "horn"
            )
            row.update(
                status="valid",
                mean_slope_deg=data["mean_slope_deg"],
                valid_pixels=data["valid_pixels"],
                zone_area_m2=_area(transform(inverse, zone)),
            )
        except (RasterError, GeometryError, ValueError) as error:
            row.update(status="unavailable", reason=str(error)[:250])
        rows.append(row)
    valid = [r["mean_slope_deg"] for r in rows if r["status"] == "valid"]
    return {
        "sampled_candidates": len(rows),
        "valid_zones": len(valid),
        "unavailable_zones": len(rows) - len(valid),
        "mean_of_zone_mean_slopes_deg": math.fsum(valid) / len(valid)
        if valid
        else None,
        "zones": rows,
        "truncated": len(source["features"]) > len(rows)
        or bool(source["truncated"]),
        "source_job_id": payload["source_job_id"],
        "source_output_sha256": payload["source_output_sha256"],
        "warning": "Each slope statistic describes usable DEM cells in the surrounding ring, not building roof slope. "
        "Rings may overlap; the reported mean is unweighted across valid zones, not a citywide average.",
    }


def reference_comparison(project, payload, source, check):
    from analysis.selection import select_features
    from scipy.optimize import linear_sum_assignment
    from shapely.geometry import shape
    import numpy as np

    if source["truncated"]:
        raise ValueError(
            "Truncated building output cannot establish reference precision or recall."
        )
    expected = payload["vector_sha256"]
    if vector_fingerprint(project) != expected:
        raise ValueError("Reference project changed after plan approval.")
    selected = select_features(
        project,
        payload["geometry"],
        "intersects",
        [payload["reference_layer_id"]],
        limit=500,
        visible_only=False,
    )
    if selected["total"] > len(selected["results"]):
        raise ValueError("Reference exceeds 500 objects; narrow the AOI.")
    aoi = shape(payload["geometry"])

    def polygons(features):
        result = []
        for item in features:
            check()
            g = shape(item["geometry"])
            if not g.is_valid or g.geom_type not in ("Polygon", "MultiPolygon"):
                raise ValueError(
                    "Reference comparison needs valid polygon footprints."
                )
            clipped = g.intersection(aoi)
            if _area(clipped) > 0:
                result.append(clipped)
        return result

    candidates = polygons(source["features"])
    # Retain a stable, geometry-bound reference cohort for paired comparisons.
    # Digest identifiers are internal evidence, not coordinates sent to the LLM.
    from shapely.geometry import mapping

    cohort = []
    for item in sorted(selected["results"], key=lambda item: item["id"]):
        for clipped in polygons([item]):
            cohort.append(
                (
                    canonical_hash(
                        {"id": item["id"], "geometry": mapping(clipped)}
                    ),
                    clipped,
                )
            )
    references = [g for _, g in cohort]
    n, m = len(candidates), len(references)
    if n > 5000 or n * m > 2_500_000:
        raise ValueError(
            "Reference matching exceeds the bounded comparison budget; narrow the AOI."
        )
    scores = np.zeros((n, m), dtype=float)
    # The maximum matching cardinality has priority over total IoU; each
    # accepted match receives a bonus greater than the possible IoU sum.
    if n and m:
        candidate_areas = [_area(g) for g in candidates]
        ref_areas = [_area(g) for g in references]
        for i, a in enumerate(candidates):
            check()
            for j, b in enumerate(references):
                if a.intersects(b):
                    intersection = _area(a.intersection(b))
                    denominator = (
                        candidate_areas[i] + ref_areas[j] - intersection
                    )
                    if denominator > 0:
                        scores[i, j] = min(1.0, intersection / denominator)
        qualified = scores >= payload["iou_threshold"]
        ii, jj = linear_sum_assignment(
            -(qualified * (min(n, m) + 1) + scores * qualified)
        )
        pairs = [
            (int(j), float(scores[i, j]))
            for i, j in zip(ii, jj)
            if qualified[i, j]
        ]
    else:
        pairs = []
    matched = [score for _, score in pairs]
    hit = {j: score for j, score in pairs}
    observations = [
        {
            "reference_sha256": identity,
            "area_m2": _area(g),
            "matched_iou": hit.get(j),
        }
        for j, (identity, g) in enumerate(cohort)
    ]
    from .research_spatial_statistics import memberships, PROTOCOL, SCALES

    for row, blocks in zip(observations, memberships(aoi, references)):
        row["block_ids"] = blocks
    comparison_evidence = {
        "cohort_sha256": canonical_hash(
            [r["reference_sha256"] for r in observations]
        ),
        "spatial_blocks": {
            "protocol": PROTOCOL,
            "scales_m": list(SCALES),
            "membership_sha256": canonical_hash(
                [[r["reference_sha256"], r["block_ids"]] for r in observations]
            ),
        },
        "observations": observations,
        "support": source.get("evaluation_support"),
        "source_sha256": source.get("provenance", {}).get("source_sha256"),
        "iou_threshold": payload["iou_threshold"],
    }
    tp = len(matched)
    fp = n - tp
    fn = m - tp
    if vector_fingerprint(project) != expected:
        raise ValueError("Reference project changed during comparison.")
    return {
        "predictions": n,
        "references": m,
        "matched": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": tp / n if n else None,
        "recall": tp / m if m else None,
        "f1": 2 * tp / (n + m) if n + m else None,
        "mean_matched_iou": float(np.mean(matched)) if matched else None,
        "iou_threshold": payload["iou_threshold"],
        "vector_sha256": expected,
        "comparison_evidence": comparison_evidence,
        "warning": "One-to-one geodesic IoU against the operator-designated reference inside the AOI. "
        "Reference completeness and image NoData are not independently certified; this is not a held-out benchmark.",
    }
