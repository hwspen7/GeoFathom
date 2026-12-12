"""Automatic cross-task composition from immutable, verified geographic collections."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

from hashlib import sha256
import json
from pathlib import Path
import re
from collections import defaultdict
import numpy as np

from orchestration.reproducibility import canonical_hash
from intelligence import research_atlas as atlas
from intelligence.research_atlas_collection import Layer, render_plate, PRODUCTS, automatic_vertices
from intelligence.research_collection import MAX_COLLECTION_BYTES

MAX_LAYER_BYTES = 256 * 1024**2


def collect_layers(records):
    """Keep a bounded set of useful native fields and their complete source identity."""
    selected = {}
    blocked = []
    temporal = {}
    bytes_used = 0
    area = None
    project = None
    for label, report, evidence in records:
        ctx = report["context"]
        if area is None:
            area = ctx["area"]
            project = report["project_id"]
        if project != report["project_id"] or canonical_hash(
            area
        ) != canonical_hash(ctx["area"]):
            raise ValueError(
                "Cross-task atlas requires one approved project and AOI"
            )
        plan = {s["id"]: s for s in report["plan"]["steps"]}
        for section in report["sections"]:
            tool = section["tool"]
            step = section["step"]
            result = evidence[step]
            metrics = section["metrics"]
            p = plan[step].get("params", {})
            if tool not in (
                "terrain_morphology",
                "hydrology_flow",
                "hydrology_network",
                "hydrology_hand",
                "optical_profile",
                "optical_change",
                "raster_forecast",
            ):
                continue
            source = {
                "report_sha256": report["report_sha256"],
                "plan_sha256": report["plan_sha256"],
                "output_sha256": section["output_sha256"],
                "run_id": report["run_id"],
                "step": step,
                "tool": tool,
                "label": label,
                "params": p,
                "assets": {
                    k: v["sha256"] for k, v in ctx.get("assets", {}).items()
                },
                "software": ctx["software"],
            }
            if tool in ("optical_change", "raster_forecast"):
                if tool not in temporal and result.get("atlas_frames"):
                    temporal[tool] = (result, metrics, source)
                continue
            try:
                fields = []
                if tool == "terrain_morphology":
                    z, slope, g, method = atlas._terrain(
                        result, metrics, report, step, {}
                    )
                    fields = [
                        ("elevation", z, g, "Elevation", "m"),
                        (
                            "slope:" + method,
                            slope,
                            g,
                            method + " slope",
                            "degrees",
                        ),
                    ]
                elif tool == "hydrology_flow":
                    from intelligence.research_atlas_composition import _preview

                    a, g, _, u = _preview(result, metrics)
                    fields = [
                        (
                            "flow:" + p["routing"],
                            a,
                            g,
                            p["routing"] + " contributing area",
                            u,
                        )
                    ]
                elif tool == "hydrology_network":
                    from intelligence.research_atlas_composition import _preview

                    a, g, q, u = _preview(result, metrics)
                    fields = [("basin", a, g, q, u)]
                    if "stream_order" in result.get("figure_fields", {}):
                        a, g, q, u = _preview(result, metrics, "stream_order")
                        fields.append(("streams", a, g, q, u))
                    if "channel_direction" in result.get("figure_fields", {}):
                        a, g, q, u = _preview(
                            result, metrics, "channel_direction"
                        )
                        fields.append(("channel_direction", a, g, q, u))
                        source = {
                            **source,
                            "channel_edges": metrics["channel_edges"],
                            "channel_length_m": metrics["channel_length_m"],
                        }
                elif tool == "hydrology_hand":
                    from intelligence.research_atlas_composition import _preview

                    a, g, q, u = _preview(result, metrics)
                    fields = [("hand", a, g, q, u)]
                else:
                    # Prioritize the NDVI physical variable for the automatic
                    # overview; any other calibrated index is a labelled fallback.
                    from intelligence.research_atlas_composition import _preview

                    a, g, q, u = _preview(result, metrics)
                    fields = [
                        ("optical:" + str(p.get("index", "index")), a, g, q, u)
                    ]
                for key, a, g, q, u in fields:
                    if key in selected:
                        continue
                    if bytes_used + a.nbytes > MAX_LAYER_BYTES:
                        blocked.append(
                            {
                                "label": label,
                                "field": key,
                                "reason": "Bounded composition cache exhausted",
                            }
                        )
                        continue
                    layer = Layer(a, g, q, u, source)
                    selected[key] = layer
                    bytes_used += a.nbytes
            except atlas.SpatialSupportError as error:
                blocked.append(
                    {"label": label, "tool": tool, "reason": str(error)}
                )
            except Exception as error:
                blocked.append(
                    {"label": label, "tool": tool, "error": str(error)}
                )
    return selected, area, blocked, temporal


def comparable(layers, method):
    """Only methods may vary in quantitative algorithm comparisons."""
    keys = []
    for l in layers:
        s = l.source
        if not s["assets"].get("dem"):
            return False
        params = {k: v for k, v in s["params"].items() if k != method}
        # MFD-only tuning is part of the declared comparison, not a hidden DEM change.
        if method == "routing":
            params.pop("mfd_exponent", None)
        keys.append(
            canonical_hash(
                {
                    "dem": s["assets"]["dem"],
                    "params": params,
                    "software": s["software"],
                }
            )
        )
    return len(set(keys)) == 1


def export(records, output, *, vertices_wgs84=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    layers, area, blocked, temporal = collect_layers(records)
    receipts = []
    omitted = []
    errors = [row for row in blocked if "error" in row]
    manifest = {}
    total = 0
    animations = []

    def attempt(kind, fields, *, compare=None, vertices=None):
        nonlocal total
        if any(f not in layers for f in fields):
            omitted.append(
                {
                    "kind": kind,
                    "reason": "Required verified layers unavailable",
                    "fields": fields,
                }
            )
            return
        src = [layers[f] for f in fields]
        if compare and not comparable(src, compare):
            omitted.append(
                {
                    "kind": kind,
                    "reason": "Source DEM, software or non-method parameters differ",
                }
            )
            return
        try:
            png, svg, row = render_plate(kind, src, area, vertices=vertices)
            total += len(png) + len(svg)
            if total > MAX_COLLECTION_BYTES:
                raise ValueError("Composition package byte limit exceeded")
            for ext, blob in (("png", png), ("svg", svg)):
                name = kind + "." + ext
                (output / name).write_bytes(blob)
                manifest[name] = sha256(blob).hexdigest()
                row[ext] = name
            receipts.append(row)
        except atlas.SpatialSupportError as e:
            omitted.append({"kind": kind, "reason": str(e)})
        except Exception as e:
            errors.append({"kind": kind, "error": str(e)})

    attempt(
        "slope_method_plate",
        ["slope:horn", "slope:zevenbergen_thorne"],
        compare="gradient_method",
    )
    attempt(
        "routing_method_plate",
        ["flow:d8", "flow:dinf", "flow:mfd"],
        compare="routing",
    )
    attempt("directed_channel_network", ["basin", "channel_direction"])
    hydro = [k for k in ("flow:d8", "streams", "basin", "hand") if k in layers]
    if hydro:
        attempt("terrain_hydrology_plate", ["elevation", *hydro[:3]])
    else:
        omitted.append(
            {
                "kind": "terrain_hydrology_plate",
                "reason": "No verified drainage fields",
            }
        )
    optical = next(
        (
            k
            for k in ("optical:ndvi", *sorted(layers))
            if k.startswith("optical:") and k in layers
        ),
        None,
    )
    for kind in (
        "terrain_optical_plate",
        "terrain_optical_drape",
        "terrain_optical_bivariate",
    ):
        if optical:
            attempt(kind, ["elevation", optical])
        else:
            omitted.append(
                {"kind": kind, "reason": "No verified optical field"}
            )
    if vertices_wgs84 is not None:
        if "elevation" not in layers:
            omitted.append(
                {
                    "kind": "native_path_profile",
                    "reason": "No native terrain source",
                }
            )
        else:
            from pyproj import Transformer

            t = Transformer.from_crs(
                "EPSG:4326", layers["elevation"].grid["crs"], always_xy=True
            )
            v = np.asarray(vertices_wgs84, dtype=float)
            if (
                v.ndim != 2
                or v.shape[1] != 2
                or not 2 <= len(v) <= 256
                or not np.isfinite(v).all()
                or np.any(abs(v[:, 0]) > 180)
                or np.any(abs(v[:, 1]) > 90)
            ):
                raise ValueError("Invalid WGS84 transect")
            x, y = t.transform(v[:, 0], v[:, 1])
            attempt(
                "native_path_profile",
                ["elevation"],
                vertices=np.column_stack((x, y)),
            )
    elif "elevation" in layers:
        try:
            attempt(
                "native_path_profile",
                ["elevation"],
                vertices=automatic_vertices(layers["elevation"]),
            )
        except atlas.SpatialSupportError as e:
            omitted.append({"kind": "native_path_profile", "reason": str(e)})
    else:
        omitted.append(
            {
                "kind": "native_path_profile",
                "reason": "No native terrain source",
            }
        )
    from intelligence.research_atlas_animation import render_animation

    for tool in ("optical_change", "raster_forecast"):
        if tool not in temporal:
            omitted.append(
                {
                    "kind": tool + "_animation",
                    "reason": "Verified original temporal frames unavailable",
                }
            )
            continue
        result, metrics, source = temporal[tool]
        try:
            blob, receipt = render_animation(result, metrics, area, tool)
            total += len(blob)
            if total > MAX_COLLECTION_BYTES:
                raise ValueError("Composition package byte limit exceeded")
            name = tool + ".gif"
            (output / name).write_bytes(blob)
            manifest[name] = sha256(blob).hexdigest()
            animations.append({**receipt, "gif": name, "source": source})
        except atlas.SpatialSupportError as e:
            omitted.append({"kind": tool + "_animation", "reason": str(e)})
        except Exception as e:
            errors.append({"kind": tool + "_animation", "error": str(e)})
    scenes = []
    if "elevation" in layers:
        try:
            from intelligence.research_atlas_scene import render_scene

            blob, receipt = render_scene(
                layers["elevation"], layers.get(optical)
            )
            total += len(blob)
            if total > MAX_COLLECTION_BYTES:
                raise ValueError("Composition package byte limit exceeded")
            name = "terrain-scene.html"
            (output / name).write_bytes(blob)
            manifest[name] = sha256(blob).hexdigest()
            scenes.append({**receipt, "html": name})
        except atlas.SpatialSupportError as e:
            omitted.append(
                {"kind": "interactive_terrain_scene", "reason": str(e)}
            )
        except Exception as e:
            errors.append(
                {"kind": "interactive_terrain_scene", "error": str(e)}
            )
    else:
        omitted.append(
            {
                "kind": "interactive_terrain_scene",
                "reason": "No native elevation evidence",
            }
        )
    summary = {
        "schema": "geofathom-collection-cartography-1",
        "products": len(PRODUCTS),
        "rendered": len(receipts),
        "omitted": omitted,
        "failed": errors,
        "source_blockers": blocked,
        "registered_products": PRODUCTS,
        "animations": len(animations),
        "interactive_scenes": len(scenes),
        "qualification": "Cross-task supplemental cartography, not an independent source-tool or field-accuracy validation.",
    }
    lines = [
        "# Cross-task scientific cartography",
        "",
        summary["qualification"],
        "",
    ]
    for r in receipts:
        lines.extend(
            [
                "## " + r["title"],
                "",
                r["caption"],
                "",
                "![](" + r["png"] + ")",
                "",
                "[SVG](" + r["svg"] + ")",
                "",
            ]
        )
    for r in animations:
        lines.extend(
            [
                "## " + r["source"]["tool"] + " temporal animation",
                "",
                r["qualification"],
                "",
                "![](" + r["gif"] + ")",
                "",
            ]
        )
    for scene in scenes:
        lines.extend(
            [
                "## Interactive scientific terrain",
                "",
                "[Open offline scene](" + scene["html"] + ")",
                "",
                scene["qualification"],
                "",
            ]
        )
    lines.extend(
        ["## Unavailable products", ""]
        + [f"- {x['kind']}: {x['reason']}" for x in omitted]
    )
    for name, data in (
        ("report.md", "\n".join(lines).encode()),
        (
            "receipts.json",
            json.dumps(
                receipts, ensure_ascii=False, indent=2, allow_nan=False
            ).encode(),
        ),
        (
            "animation-receipts.json",
            json.dumps(
                animations, ensure_ascii=False, indent=2, allow_nan=False
            ).encode(),
        ),
        (
            "scene-receipts.json",
            json.dumps(
                scenes, ensure_ascii=False, indent=2, allow_nan=False
            ).encode(),
        ),
        (
            "summary.json",
            json.dumps(
                summary, ensure_ascii=False, indent=2, allow_nan=False
            ).encode(),
        ),
    ):
        (output / name).write_bytes(data)
        manifest[name] = sha256(data).hexdigest()
    for name, digest in manifest.items():
        if sha256((output / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Composition artifact digest mismatch")
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary
