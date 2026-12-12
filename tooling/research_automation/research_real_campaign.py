"""Execute reviewed real-data protocols across independently scoped geographic sites."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import UUID
from time import monotonic

import httpx
from shapely.geometry import shape
from intelligence.research_plan import TOOLS, ResearchContext, research_software
from intelligence.research_real_protocols import PROFILES, catalog, plan_for, positive_metrics
from intelligence.research_collection import verified_collection
from tooling.atlas_render_runtime import atomic, digest_file
from tooling.qualify_real_tool_coverage import audit
from tooling.research_area_publication import Study
from tooling.research_campaign_inputs import stack_rasters, validate_stack

ROLES = {
    "area": (),
    "dem": ("dem",),
    "optical": ("image",),
    "optical_pair": ("image", "after_image"),
    "spectral": ("image",),
    "spectral_pair": ("image", "after_image"),
    "terrain_optical": ("image", "dem"),
    "building": ("image",),
    "building_dem": ("image", "dem"),
    "building_reference": ("image", "reference_layer"),
    "vector": ("vector",),
    "network": ("network_layer",),
    "cloud": ("cloud",),
    "cloud_stream": ("cloud",),
    "cloud_ground": ("cloud", "reference_cloud"),
    "cloud_pair": ("cloud", "reference_cloud"),
    "categorical": ("image",),
    "categorical_pair": ("image", "after_image"),
    "categorical_reference": ("image", "after_image"),
    "landcover_training": ("image", "after_image"),
    "continuous": ("image",),
    "continuous_pair": ("image",),
    "temporal": ("image",),
    "seasonal": ("image",),
    "rainfall_cn": ("image",),
    "sar_complex": ("image",),
    "hyperspectral": ("image",),
    "fusion_uncertainty": ("image",),
    "kriging_observations": ("image",),
    "spatial_regression": ("image",),
}
RASTER = {"image", "dem", "after_image"}
CLOUD = {"cloud", "reference_cloud"}
VECTOR = {"vector", "reference_layer", "network_layer"}
ROLE_FIELDS = {
    k: k + "_id" for k in RASTER | CLOUD | {"reference_layer", "network_layer"}
}
ASSET_LIMIT = {
    "raster": 64_000_000,
    "cloud": 128 * 1024**2,
    "vector": 16_000_000,
}
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
HEX = re.compile(r"^[a-f0-9]{64}$")


def save(path, obj):
    atomic(path, json.dumps(obj, indent=2, allow_nan=False).encode())


def load_manifest(path):
    path = Path(path)
    if path.stat().st_size > 2_000_000:
        raise ValueError("Campaign manifest exceeds byte budget")
    doc = json.loads(path.read_bytes())
    if (
        not isinstance(doc, dict)
        or set(doc) != {"schema", "cases"}
        or doc["schema"] != "geofathom-real-campaign-1"
    ):
        raise ValueError("Invalid real campaign schema")
    return validate_cases(doc["cases"])


def validate_cases(cases):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 128:
        raise ValueError("Expected 1-128 geographic cases")
    seen = set()
    for case in cases:
        if (
            not isinstance(case, dict)
            or not {"name", "profile", "area", "sources", "context"}
            <= set(case)
            or set(case)
            - {
                "name",
                "profile",
                "area",
                "sources",
                "context",
                "parameters",
                "tools",
            }
        ):
            raise ValueError("Invalid campaign case")
        name = case["name"]
        profile = case["profile"]
        if (
            not isinstance(name, str)
            or not NAME.fullmatch(name)
            or name in seen
        ):
            raise ValueError("Invalid or duplicate case name")
        seen.add(name)
        if profile not in PROFILES:
            raise ValueError("Unknown real input profile")
        area = case["area"]
        geom = shape(area)
        if (
            geom.geom_type not in ("Polygon", "MultiPolygon")
            or not geom.is_valid
            or geom.is_empty
        ):
            raise ValueError("A real polygon AOI is required")
        if set(case["sources"]) != set(ROLES[profile]):
            raise ValueError("Source roles differ from profile: " + profile)
        for role, source in case["sources"].items():
            validate_source(role, source)
        context = case["context"]
        if not isinstance(context, dict) or set(context) & (
            {"area", "feature_id"} | set(ROLE_FIELDS.values())
        ):
            raise ValueError(
                "Context cannot replace approved AOI or source bindings"
            )
        tools = case.get("tools", list(PROFILES[profile]))
        if (
            not isinstance(tools, list)
            or not tools
            or len(tools) != len(set(tools))
            or not set(tools) <= set(PROFILES[profile])
        ):
            raise ValueError("Tool selection differs from reviewed profile")
        params = case.get("parameters", {})
        if not isinstance(params, dict) or not set(params) <= set(tools):
            raise ValueError("Unexpected scientific parameters")
        # Validate scientific configuration and DAGs before touching any service.
        ctx = {
            **context,
            "area": area,
            **{
                field: ("00000000-0000-4000-8000-" + str(i + 1).zfill(12))
                for i, field in enumerate(ROLE_FIELDS.values())
                if field[:-3] in case["sources"]
            },
        }
        ResearchContext.model_validate(ctx)
        for tool in tools:
            plan_for(tool, ctx, params.get(tool))
    return cases


def validate_source(role, s):
    kind = (
        "raster" if role in RASTER else "cloud" if role in CLOUD else "vector"
    )
    if not isinstance(s, dict) or s.get("kind") != kind:
        raise ValueError("Wrong asset kind: " + role)
    if "alignment" in s:
        if (
            kind != "raster"
            or set(s) != {"kind", "alignment", "provenance"}
            or not isinstance(s["provenance"], str)
            or not 8 <= len(s["provenance"]) <= 2000
        ):
            raise ValueError("Invalid real raster alignment declaration")
        a = s["alignment"]
        if not isinstance(a, dict) or set(a) != {
            "source",
            "template",
            "kind",
            "method",
            "minimum_valid_fraction",
        }:
            raise ValueError("Invalid real raster alignment roles")
        for key in ("source", "template"):
            if not isinstance(a[key], dict) or "asset_id" not in a[key]:
                raise ValueError(
                    "Alignment requires approved registered raster inputs"
                )
            validate_source(role, a[key])
        if (
            a["kind"] not in ("continuous", "categorical")
            or a["method"] not in ("nearest", "bilinear")
            or (a["kind"] == "categorical" and a["method"] != "nearest")
        ):
            raise ValueError("Incompatible real raster alignment method")
        if (
            type(a["minimum_valid_fraction"]) not in (float, int)
            or not 0 < a["minimum_valid_fraction"] <= 1
        ):
            raise ValueError("Invalid real raster alignment coverage")
        return
    if "stack" in s:
        if (
            kind != "raster"
            or set(s) != {"kind", "stack", "provenance"}
            or not isinstance(s["provenance"], str)
            or not 8 <= len(s["provenance"]) <= 2000
        ):
            raise ValueError("Invalid derived raster stack declaration")
        validate_stack(s["stack"])
        for band in s["stack"]:
            validate_source(role, band["source"])
        return
    allowed = {"kind", "path", "url", "sha256", "provenance", "filename"}
    if kind == "cloud":
        allowed |= {"epsg", "vertical_datum"}
    if kind == "raster":
        allowed |= {"asset_id"}
    if (
        set(s) - allowed
        or sum(k in s for k in ("path", "url", "asset_id")) != 1
    ):
        raise ValueError(
            "Choose exactly one local file, pinned HTTPS URL or registered raster"
        )
    if not isinstance(s.get("sha256"), str) or not HEX.fullmatch(s["sha256"]):
        raise ValueError("Reviewed SHA-256 is required")
    if (
        not isinstance(s.get("provenance"), str)
        or not 8 <= len(s["provenance"]) <= 2000
    ):
        raise ValueError(
            "Document real dataset origin and acquisition semantics"
        )
    if "asset_id" in s and str(UUID(s["asset_id"])) != s["asset_id"]:
        raise ValueError("Use canonical raster asset identity")
    if "url" in s:
        u = urlsplit(s["url"])
        if (
            u.scheme != "https"
            or not u.hostname
            or u.username
            or u.password
            or u.fragment
        ):
            raise ValueError("Use an explicit HTTPS data URL")
        if (
            not isinstance(s.get("filename"), str)
            or Path(s["filename"]).name != s["filename"]
        ):
            raise ValueError("Supply a safe original data filename")
    if kind == "cloud" and (
        type(s.get("epsg")) is not int
        or not 1 <= s["epsg"] <= 999999
        or not s.get("vertical_datum")
    ):
        raise ValueError("Cloud CRS and vertical datum are required")


def capture_source(s, base, work):
    limit = ASSET_LIMIT[s["kind"]]
    if "path" in s:
        path = (base / s["path"]).resolve()
        if not path.is_file() or not 0 < path.stat().st_size <= limit:
            raise ValueError("Local source file missing or oversized")
        name = path.name
        with path.open("rb") as f:
            return copy_stream(
                iter(lambda: f.read(1024 * 1024), b""),
                work / name,
                s["sha256"],
                limit,
            )
    name = s["filename"]
    if (
        not name
        or Path(name).name != name
        or "\\" in name
        or ":" in name
        or name in (".", "..")
    ):
        raise ValueError("Unsafe data filename")
    # No redirects, implicit credential forwarding or unbounded acquisition.
    with httpx.Client(
        timeout=httpx.Timeout(120, connect=20), follow_redirects=False
    ) as client:
        with client.stream("GET", s["url"]) as response:
            response.raise_for_status()
            return copy_stream(
                response.iter_bytes(), work / name, s["sha256"], limit
            )


def copy_stream(chunks, path, expected, limit):
    h = sha256()
    n = 0
    deadline = monotonic() + 300
    with path.open("xb") as target:
        for chunk in chunks:
            if monotonic() > deadline:
                raise ValueError("Real source acquisition deadline exceeded")
            n += len(chunk)
            if n > limit:
                raise ValueError("Real source acquisition exceeds byte budget")
            target.write(chunk)
            h.update(chunk)
    if not n or h.hexdigest() != expected:
        raise ValueError("Real source SHA-256 mismatch")
    return path


def register(study, project, role, source, base, work):
    if "alignment" in source:
        validate_source(role, source)
        a = source["alignment"]
        response = study.post(
            study.root + "/data/align",
            {
                "source_id": a["source"]["asset_id"],
                "template_id": a["template"]["asset_id"],
                "source_sha256": a["source"]["sha256"],
                "template_sha256": a["template"]["sha256"],
                "kind": a["kind"],
                "method": a["method"],
                "minimum_valid_fraction": a["minimum_valid_fraction"],
                "confirm_derived_grid": True,
            },
        )
        receipt = response["alignment"]
        asset = response["asset"]
        if (
            receipt["source_sha256"] != a["source"]["sha256"]
            or receipt["template_sha256"] != a["template"]["sha256"]
            or receipt["output_sha256"] != asset["sha256"]
            or receipt["method"] != a["method"]
            or receipt["kind"] != a["kind"]
            or receipt["valid_fraction"] < a["minimum_valid_fraction"]
        ):
            raise ValueError(
                "Derived alignment evidence differs from approved inputs"
            )
        save(study.out / ("derived-" + role + ".json"), receipt)
        return asset["id"], asset["sha256"]
    if "asset_id" in source:
        result = study.call("GET", "/imagery/" + source["asset_id"]).json()
        if result.get("sha256") != source["sha256"]:
            raise ValueError("Registered raster identity differs")
        return result["id"], source["sha256"]
    if "stack" in source:
        path, stack_receipt = stack_rasters(
            source["stack"], base, work, capture_source
        )
        expected = stack_receipt["output_sha256"]
        save(study.out / ("derived-" + role + ".json"), stack_receipt)
    else:
        path = capture_source(source, base, work)
        expected = source["sha256"]
    kind = source["kind"]
    if kind in ("raster", "cloud"):
        with path.open("rb") as f:
            if kind == "raster":
                response = study.call(
                    "POST",
                    "/imagery/upload",
                    files={"file": (path.name, f, "application/octet-stream")},
                )
            else:
                response = study.call(
                    "POST",
                    study.root + "/clouds",
                    params={
                        "epsg": source["epsg"],
                        "vertical_datum": source["vertical_datum"],
                    },
                    files={"cloud": (path.name, f, "application/octet-stream")},
                )
            value = response.json()
        if value.get("sha256") != expected:
            raise ValueError("Registered source differs from approved bytes")
        return value["id"], expected
    doc = json.loads(path.read_bytes())
    if (
        doc.get("type") != "FeatureCollection"
        or not isinstance(doc.get("features"), list)
        or not 1 <= len(doc["features"]) <= 10000
    ):
        raise ValueError(
            "Require nonempty WGS84 GeoJSON FeatureCollection, at most 10000 features"
        )
    rows = []
    for f in doc["features"]:
        if f.get("type") != "Feature":
            raise ValueError("Expected GeoJSON feature")
        g = shape(f["geometry"])
        if (
            g.is_empty
            or not g.is_valid
            or not (
                -180 <= g.bounds[0] <= g.bounds[2] <= 180
                and -90 <= g.bounds[1] <= g.bounds[3] <= 90
            )
        ):
            raise ValueError("Invalid WGS84 source geometry")
        if role == "network_layer" and g.geom_type != "LineString":
            raise ValueError("Network must contain pre-noded line edges")
        if role == "reference_layer" and g.geom_type not in (
            "Polygon",
            "MultiPolygon",
        ):
            raise ValueError("Reference must contain footprints")
        props = f.get("properties") or {}
        if not isinstance(props, dict):
            raise ValueError("Invalid source properties")
        rows.append(
            {
                "name": str(props.get("name") or role)[:200],
                "geometry": f["geometry"],
                "properties": props,
                "source": ("SHA256:" + source["sha256"])[:200],
            }
        )
    if not any(
        shape(r["geometry"]).intersects(shape(study.area)) for r in rows
    ):
        raise ValueError("No real vector support in AOI")
    layer = study.post("/projects/" + project + "/layers", {"name": role})["id"]
    for i in range(0, len(rows), 512):
        result = study.post(
            "/projects/" + project + "/features/batch",
            {"features": rows[i : i + 512], "layer_id": layer},
        )
        if len(result["results"]) != len(rows[i : i + 512]):
            raise ValueError("Incomplete vector asset registration")
    return layer, source["sha256"]


def execute_case(client, case, base, out, identity):
    out.mkdir()
    tools = case.get("tools", list(PROFILES[case["profile"]]))
    project = client.post(
        "/projects", json={"name": "Real qualification: " + case["name"]}
    )
    project.raise_for_status()
    project = project.json()["id"]
    ctx = {**case["context"], "area": case["area"]}
    ctx.setdefault("memory_mb", 256)
    ctx.setdefault("max_pixels", 2_000_000)
    study = Study(
        client, project, case["area"], out, ctx["memory_mb"], identity
    )
    bound = {}
    receipt = {}
    try:
        actual = study.call(
            "GET", study.root + "/copilot/qualification-identity"
        ).json()["software"]
        if actual != identity:
            raise ValueError("API and candidate software identities differ")
        for role, source in case["sources"].items():
            with TemporaryDirectory(prefix="real-source-") as folder:
                identifier, digest = register(
                    study, project, role, source, base, Path(folder)
                )
            receipt[role] = {
                "id": identifier,
                "sha256": digest,
                "provenance": source["provenance"],
            }
            save(out / "source-receipts.json", receipt)
            if role in ROLE_FIELDS:
                ctx[ROLE_FIELDS[role]] = identifier
            if role in RASTER | CLOUD:
                bound[role] = digest
        if (
            "image" in bound
            and "after_image" in bound
            and bound["image"] == bound["after_image"]
            or "cloud" in bound
            and "reference_cloud" in bound
            and bound["cloud"] == bound["reference_cloud"]
        ):
            raise ValueError(
                "Distinct observations or references require distinct source bytes"
            )
        study.contexts.append(ctx)
        for tool in tools:
            try:
                plan = plan_for(tool, ctx, case.get("parameters", {}).get(tool))
                study.run_plan(
                    "protocol-" + tool.replace("_", "-"),
                    plan.title,
                    ctx,
                    [s.model_dump(mode="json") for s in plan.steps],
                    expected_sources=bound,
                    positive_metrics=positive_metrics(plan),
                    figure_policy=plan.figure_policy,
                    figures=[f.model_dump(mode="json") for f in plan.figures],
                )
            except Exception as e:
                study.record(
                    {
                        "tool": tool,
                        "status": "FAILED_OR_BLOCKED",
                        "detail": str(e),
                    }
                )
    except Exception as e:
        attempted = {r["tool"] for r in study.events}
        for tool in tools:
            if tool not in attempted:
                study.record(
                    {
                        "tool": tool,
                        "status": "FAILED_OR_BLOCKED",
                        "detail": str(e),
                    }
                )
    # The verified collection is independent for each AOI and project.
    archive = out / "research.zip"
    verified_collection(
        archive,
        case["name"],
        case["area"],
        study.rows,
        study.coverage(),
        identity=identity,
    )
    result = audit(archive)
    save(out / "real-tool-coverage.json", result)
    return result


def aggregate(cases, acquisition=()):
    rows = []
    for tool in sorted(TOOLS):
        attempts = [
            {
                "case": name,
                **next(r for r in report["coverage"] if r["tool"] == tool),
            }
            for name, report in cases
        ]
        attempted = [r for r in attempts if r["status"] != "NOT_EXECUTED"]
        passed = [r for r in attempted if r["status"] == "PASS"]
        status = (
            "NOT_EXECUTED"
            if not attempted
            else "PASS"
            if len(passed) == len(attempted)
            else "PARTIAL"
            if passed or any(r["status"] == "PARTIAL" for r in attempted)
            else "FAILED_OR_BLOCKED"
        )
        source_events = [e for e in acquisition if tool in e.get("tools", [])]
        rows.append(
            {
                "tool": tool,
                "status": status,
                "attempts": attempted,
                "source_events": source_events,
            }
        )
    passed = sum(r["status"] == "PASS" for r in rows)
    return {
        "schema": "geofathom-real-campaign-result-1",
        "complete": passed == len(TOOLS),
        "registered_tools": len(TOOLS),
        "verified_tools": passed,
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "coverage": rows,
        "remaining": [r for r in rows if r["status"] != "PASS"],
        "public_acquisition": list(acquisition),
        "scope": "Verified current-candidate execution on operator-reviewed real inputs; no independent field accuracy claim.",
    }


def archived_cases(archive, client):
    """Re-use only previously verified and still registered geographic inputs."""
    from tooling.research_atlas_export import load_collection
    from shapely.geometry import mapping, box
    from shapely.ops import transform
    from pyproj import CRS, Transformer

    dem = None
    optical = None
    area = None
    optical_candidates = []
    for label, report, _ in load_collection(archive):
        ctx = report["context"]
        area = area or ctx["area"]
        assets = ctx.get("assets", {})
        if dem is None and "dem" in assets:
            dem = (ctx["area"], assets["dem"])
        if {"image", "after_image"} <= set(assets) and any(
            q["tool"] == "optical_change" for q in report["sections"]
        ):
            cfg = ctx.get("optical_config", {})
            if {"red", "nir"} <= set(cfg.get("bands", {})):
                candidate = (
                    ctx["area"],
                    assets["image"],
                    assets["after_image"],
                    cfg,
                )
                if optical is None:
                    optical = candidate
                if not any(
                    c[2]["id"] == candidate[2]["id"] for c in optical_candidates
                ):
                    optical_candidates.append(candidate)
    if area is None:
        raise ValueError("No verified geographic sections in archive")

    def source(a):
        return {
            "kind": "raster",
            "asset_id": a["id"],
            "sha256": a["sha256"],
            "provenance": "Verified original asset in archived geographic scientific run",
        }

    def case(name, profile, geom, sources, context, **kwargs):
        return dict(
            name=name,
            profile=profile,
            area=geom,
            sources=sources,
            context=context,
            **kwargs,
        )

    result = [case("archive-area", "area", area, {}, {})]
    if dem:
        geom, asset = dem
        result.append(
            case(
                "archive-dem",
                "dem",
                geom,
                {"dem": source(asset)},
                {"dem_meters_confirmed": True},
            )
        )
        crs = CRS.from_user_input(asset["crs"])
        if crs.is_projected and all(
            abs(x.unit_conversion_factor - 1) < 1e-10 for x in crs.axis_info[:2]
        ):
            f = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
            b = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
            region = transform(f, shape(geom))
            point = region.representative_point()
            clipped = region.intersection(
                box(point.x - 600, point.y - 600, point.x + 600, point.y + 600)
            )
            if (
                clipped.geom_type in ("Polygon", "MultiPolygon")
                and not clipped.is_empty
            ):
                result.append(
                    case(
                        "archive-dem-spatial",
                        "continuous",
                        mapping(transform(b, clipped)),
                        {"image": source(asset)},
                        {
                            "raster_config": {
                                "mode": "continuous",
                                "bands": [1],
                                "unit": "m",
                                "semantics_confirmed": True,
                            }
                        },
                        parameters={
                            "raster_local_hotspots": {"permutations": 99},
                            "raster_variogram": {"max_lag": 4},
                        },
                    )
                )
    if optical:
        geom, first, second, cfg = optical
        result.extend(
            [
                case(
                    "archive-optical",
                    "optical",
                    geom,
                    {"image": source(second)},
                    {"optical_config": cfg},
                ),
                case(
                    "archive-optical-pair",
                    "optical_pair",
                    geom,
                    {"image": source(first), "after_image": source(second)},
                    {"optical_config": cfg},
                ),
            ]
        )

        # Require the original production QA assembly receipt before using
        # a full-image spectral operation without a separate QA band.
        def screened(a, config):
            response = client.get("/imagery/" + a["id"])
            if response.is_error:
                return False
            meta = response.json()
            try:
                receipt = json.loads(meta.get("provenance") or "null")
            except (TypeError, ValueError):
                return False
            return (
                meta.get("sha256") == a["sha256"]
                and isinstance(receipt, dict)
                and receipt.get("schema") == "geofathom-optical-assembly-1"
                and receipt.get("output_sha256") == a["sha256"]
                and receipt.get("band_roles") == config["bands"]
            )

        if screened(first, cfg) and screened(second, cfg):
            spectral = {
                "spectral_bands": {
                    "index": "ndvi",
                    "first_band": cfg["bands"]["nir"],
                    "second_band": cfg["bands"]["red"],
                },
                "full_image_spectral_confirmed": True,
            }
            result.extend(
                [
                    case(
                        "archive-spectral",
                        "spectral",
                        geom,
                        {"image": source(second)},
                        spectral,
                    ),
                    case(
                        "archive-spectral-pair",
                        "spectral_pair",
                        geom,
                        {"image": source(first), "after_image": source(second)},
                        spectral,
                    ),
                ]
            )
        # Select a bounded native-grid study before evaluating any results.
        # Prefer the smallest registered raster for the full-grid alignment
        # budget; this is a resource decision, not a metric-based selection.
        for region, _, image, config in sorted(
            optical_candidates,
            key=lambda v: (v[2]["width"] * v[2]["height"], v[2]["id"]),
        ):
            if not screened(image, config):
                continue
            meta = client.get("/imagery/" + image["id"])
            if meta.is_error:
                continue
            meta = meta.json()
            crs = CRS.from_user_input(image["crs"])
            if not crs.is_projected or not all(
                abs(a.unit_conversion_factor - 1) < 1e-10
                for a in crs.axis_info[:2]
            ):
                continue
            dx, dy = meta["resolution"]
            if not 0 < dx <= 1000 or not 0 < dy <= 1000:
                continue
            forward = Transformer.from_crs(
                "EPSG:4326", crs, always_xy=True
            ).transform
            reverse = Transformer.from_crs(
                crs, "EPSG:4326", always_xy=True
            ).transform
            projected = transform(forward, shape(region))
            point = projected.representative_point()

            def subset(side):
                clipped = projected.intersection(
                    box(
                        point.x - dx * side / 2,
                        point.y - dy * side / 2,
                        point.x + dx * side / 2,
                        point.y + dy * side / 2,
                    )
                )
                if (
                    clipped.geom_type not in ("Polygon", "MultiPolygon")
                    or clipped.is_empty
                ):
                    raise ValueError("No polygonal archive study subset")
                return mapping(transform(reverse, clipped))

            roles = config["bands"]
            continuous = {
                "mode": "continuous",
                "bands": [roles["red"], roles["nir"]],
                "unit": "reflectance",
                "semantics_confirmed": True,
            }
            result.append(
                case(
                    "archive-optical-association",
                    "continuous_pair",
                    subset(64),
                    {"image": source(image)},
                    {"raster_config": continuous},
                )
            )
            result.append(
                case(
                    "archive-optical-spatial-error",
                    "spatial_regression",
                    subset(20),
                    {"image": source(image)},
                    {"raster_config": {**continuous, "mode": "multiband"}},
                )
            )
            if (
                dem
                and image["width"] * image["height"] <= 1_000_000
                and dem[1]["width"] * dem[1]["height"] <= 1_000_000
            ):
                derived = {
                    "kind": "raster",
                    "alignment": {
                        "source": source(dem[1]),
                        "template": source(image),
                        "kind": "continuous",
                        "method": "bilinear",
                        "minimum_valid_fraction": 0.85,
                    },
                    "provenance": "Archive DEM aligned to the calibrated optical grid; derived horizontal resolution, no new elevation observations",
                }
                result.append(
                    case(
                        "archive-terrain-optical",
                        "terrain_optical",
                        subset(64),
                        {"image": source(image), "dem": derived},
                        {
                            "optical_config": config,
                            "dem_meters_confirmed": True,
                        },
                        parameters={
                            "terrain_optical_association": {
                                "block_cells": 8,
                                "common_terrain_support": True,
                            }
                        },
                    )
                )
            break
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", action="store_true")
    p.add_argument("--source-catalog", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--archive",
        type=Path,
        help="Bootstrap current execution from verified existing DEM and optical assets",
    )
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--tools",
        nargs="+",
        choices=sorted(TOOLS),
        help="Run only selected target tools; upstream dependencies still execute",
    )
    p.add_argument(
        "--public-sources",
        action="store_true",
        help="Acquire bounded real public sources for additional independent cases",
    )
    p.add_argument(
        "--public-groups",
        nargs="+",
        choices=[
            "buildings",
            "roads",
            "lidar",
            "landcover",
            "landcover-training",
            "temporal",
            "kriging",
            "lidar-pair",
            "runoff",
            "fusion",
            "hyperspectral",
            "sar",
        ],
    )
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if a.source_catalog:
        from tooling.research_public_sources import public_catalog

        print(json.dumps(public_catalog(), indent=2))
        return 0
    if a.catalog:
        print(
            json.dumps(
                [{**r, "roles": list(ROLES[r["profile"]])} for r in catalog()],
                indent=2,
            )
        )
        return 0
    if (
        not (a.manifest or a.archive or a.public_sources)
        or not a.output
        or not a.execute
    ):
        p.error(
            "Supply --manifest, --archive or --public-sources, --output and explicit --execute"
        )
    if a.public_groups and not a.public_sources:
        p.error("--public-groups requires --public-sources")
    cases = load_manifest(a.manifest) if a.manifest else []
    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    if not token:
        p.error("Missing model administrator token")
    a.output.mkdir(parents=True, exist_ok=False)
    identity = research_software()
    done = []
    events = []
    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=httpx.Timeout(1800, connect=30),
    ) as client:
        if a.archive:
            cases = archived_cases(a.archive, client) + cases
        if a.public_sources:
            from tooling.research_public_sources import prepare, public_catalog

            groups = public_catalog()
            chosen = a.public_groups or list(groups)
            if a.tools:
                chosen = [
                    g for g in chosen if set(groups[g]).intersection(a.tools)
                ]
            public, events = prepare(
                client, a.output / "public-sources", identity, chosen
            )
            cases += public
            save(a.output / "public-acquisition.json", events)
        if a.tools:
            selected = set(a.tools)
            cases = [
                {
                    **case,
                    "tools": [
                        t
                        for t in case.get("tools", PROFILES[case["profile"]])
                        if t in selected
                    ],
                    "parameters": {
                        t: v
                        for t, v in case.get("parameters", {}).items()
                        if t in selected
                    },
                }
                for case in cases
                if selected.intersection(
                    case.get("tools", PROFILES[case["profile"]])
                )
            ]
            available = {t for case in cases for t in case["tools"]}
            missing = selected - available
            if missing and not a.public_sources:
                raise ValueError(
                    "No reviewed source case for selected tools: "
                    + ", ".join(sorted(missing))
                )
            if missing:
                print("SOURCE BLOCKED:", ", ".join(sorted(missing)), flush=True)
        if len({c["name"] for c in cases}) != len(cases):
            raise ValueError("Duplicate campaign case names")
        save(
            a.output / "campaign-manifest.json",
            {
                "software": identity,
                "manifest_sha256": digest_file(a.manifest)
                if a.manifest
                else None,
                "bootstrap_archive_sha256": digest_file(a.archive)
                if a.archive
                else None,
                "cases": cases,
            },
        )
        base = a.manifest.resolve().parent if a.manifest else Path.cwd()
        for case in cases:
            try:
                result = execute_case(
                    client, case, base, a.output / case["name"], identity
                )
            except Exception as e:
                targets = set(case.get("tools", PROFILES[case["profile"]]))
                result = {
                    "coverage": [
                        {
                            "tool": t,
                            "status": "FAILED_OR_BLOCKED"
                            if t in targets
                            else "NOT_EXECUTED",
                            "detail": str(e) if t in targets else "",
                        }
                        for t in TOOLS
                    ]
                }
            done.append((case["name"], result))
            save(a.output / "coverage.json", aggregate(done, events))
    report = aggregate(done, events)
    save(a.output / "coverage.json", report)
    print(
        "REAL SCIENTIFIC CAMPAIGN:",
        report["verified_tools"],
        "/",
        report["registered_tools"],
        "PASS" if report["complete"] else "INCOMPLETE",
        flush=True,
    )
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
