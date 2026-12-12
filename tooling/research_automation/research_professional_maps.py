"""Export real-context professional map sheets from a verified scientific collection.

Public OSM access is explicit. Existing source reports, evidence, and native
grids are immutable. Local snapshots permit offline deterministic replay.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from orchestration.reproducibility import canonical_hash
from intelligence import research_atlas as atlas
from intelligence.research_atlas_catalog import FIELDS
from intelligence.research_atlas_collection import Layer
from intelligence.research_collection import MAX_COLLECTION_BYTES, safe_member
from intelligence.research_preview import native_preview_values
from intelligence.research_basemap import fetch, load
from intelligence.research_professional_maps import RGBSource, LAYOUTS, render_sheet, file_digest
from tooling.research_atlas_export import load_collection


def assembly_rgb(study_dir):
    """Select the latest successful calibrated 10 m assembly if still local."""
    from imagery.store import image_file

    candidates = sorted(
        Path(study_dir).glob("assembly-*-10m.json"), reverse=True
    )
    for path in candidates:
        with path.open("rb") as f:
            raw = f.read(1_000_001)
        if len(raw) > 1_000_000:
            raise ValueError("Assembly receipt too large")
        d = json.loads(raw)
        a = d["assembly"]
        asset = d["asset"]
        if (
            a["output_sha256"] != asset["sha256"]
            or not a.get("calibration_attested")
            or not a.get("catalog_items")
        ):
            raise ValueError("Assembly RGB provenance differs")
        bands = {
            k: v
            for k, v in a["band_roles"].items()
            if k in ("red", "green", "blue", "nir", "swir1", "swir2")
        }
        if not {"red", "green", "blue"} <= set(bands):
            continue
        f = image_file(asset["id"])
        if file_digest(f) != asset["sha256"]:
            raise ValueError("Assembly RGB bytes changed")
        if f.stat().st_size > 256 * 1024**2:
            raise ValueError("Assembly RGB exceeds source byte cap")
        return RGBSource(
            f,
            asset["sha256"],
            bands,
            "Contains modified Copernicus Sentinel-2 data (calibrated L2A)",
            a["acquisition_date"],
        )
    return None


def _export(
    source,
    output,
    *,
    basemap_file=None,
    fetch_osm=False,
    rgb=None,
    layout="a4-landscape",
):
    from intelligence.research_plan import TOOLS

    output = Path(output)
    if bool(basemap_file) == bool(fetch_osm):
        raise ValueError(
            "Select exactly one saved context or explicit public acquisition"
        )
    output.mkdir(parents=True, exist_ok=False)
    records = iter(load_collection(source))
    first = next(records, None)
    if first is None:
        raise ValueError("Collection has no verified records")
    from itertools import chain

    area = first[1]["context"]["area"]
    area_hash = canonical_hash(area)
    project = first[1]["project_id"]
    rows = []
    blocked = []
    errors = []
    manifest = {}
    total = 0
    tools = {
        t: {"source_runs": 0, "rendered": 0, "blocked": 0, "failed": 0}
        for t in TOOLS
    }

    def save(name, blob):
        nonlocal total
        safe_member(name)
        if name in manifest:
            raise ValueError("Duplicate professional map member")
        if total + len(blob) > MAX_COLLECTION_BYTES:
            raise RuntimeError("Professional map output byte cap exceeded")
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        manifest[name] = sha256(blob).hexdigest()
        total += len(blob)

    try:
        if fetch_osm:
            context = fetch(area, output / "osm-context.json")
        else:
            context = load(basemap_file, area)
            raw = Path(basemap_file).read_bytes()
            if sha256(raw).hexdigest() != context.receipt["snapshot_sha256"]:
                raise ValueError("Context source changed")
            save("osm-context.json", raw)
        if fetch_osm:
            blob = (output / "osm-context.json").read_bytes()
            manifest["osm-context.json"] = sha256(blob).hexdigest()
            total += len(blob)
    except Exception as e:
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "passed": False,
                    "rendered": 0,
                    "failed": [{"stage": "basemap", "error": str(e)}],
                    "qualification": "No fallback context was substituted.",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return 2

    def attempt(label, step, key, title, identity, **kwargs):
        tool = identity.get("tool")
        try:
            png, svg, r = render_sheet(
                area, context, title=title, layout=layout, **kwargs
            )
            stem = "maps/" + label + "/" + step + "/" + key
            if total + len(png) + len(svg) > MAX_COLLECTION_BYTES:
                raise RuntimeError("Professional map output byte cap exceeded")
            save(stem + ".png", png)
            save(stem + ".svg", svg)
            rows.append(
                {
                    **r,
                    "kind": key,
                    "source": identity,
                    "png": stem + ".png",
                    "svg": stem + ".svg",
                }
            )
            if tool in tools:
                tools[tool]["rendered"] += 1
        except atlas.SpatialSupportError as e:
            blocked.append(
                {
                    "label": label,
                    "step": step,
                    "kind": key,
                    "tool": tool,
                    "reason": str(e),
                }
            )
            if tool in tools:
                tools[tool]["blocked"] += 1
        except Exception as e:
            errors.append(
                {
                    "label": label,
                    "step": step,
                    "kind": key,
                    "tool": tool,
                    "error": str(e),
                }
            )
            if tool in tools:
                tools[tool]["failed"] += 1

    attempt(
        "context",
        "reference",
        "reference_map",
        "Study area · geographic reference",
        {"area_sha256": area_hash},
    )
    if rgb is None:
        blocked.append(
            {
                "kind": "spectral_composites",
                "reason": "No verified local calibrated RGB source; no satellite image substituted.",
            }
        )
    else:
        for key, roles, title in (
            ("true_color", ("red", "green", "blue"), "True-color reflectance"),
            (
                "vegetation_false_color",
                ("nir", "red", "green"),
                "Near-infrared vegetation composite",
            ),
            (
                "swir_false_color",
                ("swir2", "nir", "red"),
                "SWIR / NIR / red composite",
            ),
        ):
            if not set(roles) <= set(rgb.bands):
                blocked.append(
                    {
                        "kind": key,
                        "reason": "Required calibrated bands unavailable",
                    }
                )
                continue
            attempt(
                "context",
                "imagery",
                key,
                title,
                {"rgb_source_sha256": rgb.digest},
                rgb=rgb,
                rgb_roles=roles,
            )
    for label, report, evidence in chain([first], records):
        if (
            canonical_hash(report["context"]["area"]) != area_hash
            or report["project_id"] != project
        ):
            raise ValueError(
                "Professional map collection crosses AOI or project identities"
            )
        for section in report["sections"]:
            tool = section["tool"]
            step = section["step"]
            result = evidence[step]
            m = section["metrics"]
            cache = {}
            identity = {
                "tool": tool,
                "output_sha256": section["output_sha256"],
                "report_sha256": report["report_sha256"],
                "plan_sha256": report["plan_sha256"],
                "run_id": report["run_id"],
                "source_label": label,
                "source_step": step,
            }
            tools[tool]["source_runs"] += 1
            found = 0
            handled = set()
            for key, (t, _, selector, _) in FIELDS.items():
                if t != tool:
                    continue
                found += 1
                handled.add(selector)
                try:
                    a, g, q, u = atlas.field_values(
                        key, result, m, report, step, cache
                    )
                    layer = Layer(
                        a,
                        g,
                        q,
                        u,
                        {
                            **identity,
                            "field": key,
                            "evidence_selector": selector,
                        },
                    )
                    attempt(label, step, key, q, identity, layer=layer)
                    if key == "elevation":
                        # The terrain relief sheet uses the same verified
                        # elevation and approved slope/aspect kernel.
                        slope, _ = atlas._terrain_field(
                            "slope", result, m, report, step, cache
                        )
                        aspect, _ = atlas._terrain_field(
                            "aspect_map", result, m, report, step, cache
                        )
                        relief = np.mean(
                            [
                                atlas._shade(slope, aspect, z)
                                for z in (45, 135, 225, 315)
                            ],
                            axis=0,
                        )
                        attempt(
                            label,
                            step,
                            "relief_contours",
                            "Shaded terrain and elevation contours",
                            identity,
                            layer=layer,
                            relief=relief,
                        )
                except atlas.SpatialSupportError as e:
                    blocked.append(
                        {
                            "label": label,
                            "step": step,
                            "tool": tool,
                            "kind": key,
                            "reason": str(e),
                        }
                    )
                    tools[tool]["blocked"] += 1
                except Exception as e:
                    errors.append(
                        {
                            "label": label,
                            "step": step,
                            "tool": tool,
                            "kind": key,
                            "error": str(e),
                        }
                    )
                    tools[tool]["failed"] += 1
            extras = {
                **{
                    k: ("field:" + k, v)
                    for k, v in result.get("figure_fields", {}).items()
                }
            }
            if "preview" in result:
                extras["result_preview"] = ("preview", result["preview"])
            for key, (selector, p) in extras.items():
                if selector in handled:
                    continue
                found += 1
                try:
                    if not isinstance(p, dict) or "native_values" not in p:
                        raise atlas.SpatialSupportError(
                            "Exact native field unavailable; no block interpolation used"
                        )
                    a = native_preview_values(p, m["valid_pixels"])
                    g = p["grid"]
                    if key == "channel_direction":
                        from intelligence.research_atlas_routing import graph
                        from pyproj import Transformer

                        start, end, path, info = graph(
                            a,
                            g,
                            expected_edges=m["channel_edges"],
                            expected_length=m["channel_length_m"],
                        )
                        if not len(start):
                            raise atlas.SpatialSupportError(
                                "No verified channel edges"
                            )
                        if len(start) > 50000:
                            raise atlas.SpatialSupportError(
                                "Directed channel edge display budget exceeded"
                            )
                        tr = Transformer.from_crs(
                            g["crs"], "EPSG:4326", always_xy=True
                        )
                        x, y = tr.transform(start[:, 0], start[:, 1])
                        xx, yy = tr.transform(end[:, 0], end[:, 1])
                        feats = [
                            {
                                "geometry": {
                                    "type": "LineString",
                                    "coordinates": [
                                        [float(a), float(b)],
                                        [float(c), float(d)],
                                    ],
                                }
                            }
                            for a, b, c, d in zip(x, y, xx, yy)
                        ]
                        attempt(
                            label,
                            step,
                            "directed_channel_context",
                            "Verified D8 channel network on geographic context",
                            {**identity, "channel_graph": info},
                            features=feats,
                        )
                        continue
                    layer = Layer(
                        a,
                        g,
                        p["quantity"],
                        p["unit"],
                        {
                            **identity,
                            "field": key,
                            "evidence_selector": selector,
                        },
                    )
                    attempt(
                        label, step, key, p["quantity"], identity, layer=layer
                    )
                except atlas.SpatialSupportError as e:
                    blocked.append(
                        {
                            "label": label,
                            "step": step,
                            "tool": tool,
                            "kind": key,
                            "reason": str(e),
                        }
                    )
                    tools[tool]["blocked"] += 1
                except Exception as e:
                    errors.append(
                        {
                            "label": label,
                            "step": step,
                            "tool": tool,
                            "kind": key,
                            "error": str(e),
                        }
                    )
                    tools[tool]["failed"] += 1
            if tool in (
                "spatial_select",
                "building_extraction",
                "network_topology",
            ):
                key = "results" if tool == "spatial_select" else "features"
                feats = result[key]
                if isinstance(feats, dict):
                    feats = feats["features"]
                found += 1
                attempt(
                    label,
                    step,
                    "returned_geometry",
                    "Verified returned geometry",
                    identity,
                    features=feats,
                )
                if rgb is not None and tool == "building_extraction":
                    attempt(
                        label,
                        step,
                        "imagery_footprint_overlay",
                        "Candidate footprints on calibrated imagery",
                        identity,
                        features=feats,
                        rgb=rgb,
                    )
            cloud = result.get("cloud_figure_data", {}).get("point_map")
            if cloud:
                found += 1
                attempt(
                    label,
                    step,
                    "point_sample",
                    "Recorded LiDAR sample on geographic context",
                    identity,
                    cloud=cloud,
                )
            if tool == "measure":
                found += 1
                attempt(
                    label,
                    step,
                    "approved_area",
                    "Approved measurement boundary",
                    identity,
                )
            if not found:
                blocked.append(
                    {
                        "label": label,
                        "step": step,
                        "tool": tool,
                        "reason": "No verified spatial field or geometry in this result; numerical figure only.",
                    }
                )
                tools[tool]["blocked"] += 1
        print(label, "professional maps:", len(rows), flush=True)
    missing = [t for t, v in tools.items() if not v["rendered"]]
    passed = bool(rows) and not errors
    summary = {
        "passed": passed,
        "rendered": len(rows),
        "failed": errors,
        "blocked": blocked,
        "coverage_by_tool": tools,
        "tools_without_rendered_maps": missing,
        "native_raster_color_calls": sum(
            r["render_quality"].get("native_raster_color_calls", 0)
            for r in rows
        ),
        "native_raster_color_pixels": sum(
            r["render_quality"].get("native_raster_color_pixels", 0)
            for r in rows
        ),
        "basemap": context.receipt,
        "rgb_source_sha256": rgb.digest if rgb else None,
        "qualification": "Real geographic context is display-only. Missing modalities, numerical-only results, or unsupported products are not qualified as maps. No independent survey accuracy implied.",
        "complete_registered_tool_coverage": not missing,
    }
    lines = [
        "# Professional scientific map atlas",
        "",
        summary["qualification"],
        "",
        context.receipt["attribution"],
        "",
    ]
    for row in rows:
        lines.extend(
            [
                "## " + row["title"],
                "",
                "![](" + row["png"] + ")",
                "",
                "[SVG](" + row["svg"] + ")",
                "",
            ]
        )
    # Keep metadata writable even when the image budget is exhausted.
    for name, obj in (("receipts.json", rows), ("summary.json", summary)):
        blob = json.dumps(
            obj, indent=2, ensure_ascii=False, allow_nan=False
        ).encode()
        (output / name).write_bytes(blob)
        manifest[name] = sha256(blob).hexdigest()
    blob = "\n".join(lines).encode()
    (output / "report.md").write_bytes(blob)
    manifest["report.md"] = sha256(blob).hexdigest()
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        "PROFESSIONAL MAPS:",
        len(rows),
        "failed:",
        len(errors),
        "blocked:",
        len(blocked),
        flush=True,
    )
    return 0 if passed else 2


def export(source, output, *, backend="cpu", **kwargs):
    import os

    if backend not in ("cpu", "cuda", "cpp", "cpp-cuda"):
        raise ValueError("Unknown professional map backend")
    if backend in ("cpp", "cpp-cuda"):
        from geometry.figure_native import identity

        identity(backend)
    key = "GEOFATHOM_ATLAS_NUMERIC_BACKEND"
    previous = os.environ.get(key)
    os.environ[key] = backend
    try:
        return _export(source, output, **kwargs)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch-osm", action="store_true")
    group.add_argument("--basemap-file", type=Path)
    rgb = p.add_mutually_exclusive_group()
    rgb.add_argument("--rgb-manifest", type=Path)
    rgb.add_argument("--assembly-dir", type=Path)
    p.add_argument("--layout", choices=tuple(LAYOUTS), default="a4-landscape")
    p.add_argument(
        "--numeric-backend",
        choices=("cpu", "cuda", "cpp", "cpp-cuda"),
        default="cpu",
    )
    a = p.parse_args()
    source = (
        RGBSource.load(a.rgb_manifest)
        if a.rgb_manifest
        else assembly_rgb(a.assembly_dir)
        if a.assembly_dir
        else None
    )
    return export(
        a.input,
        a.output,
        basemap_file=a.basemap_file,
        fetch_osm=a.fetch_osm,
        rgb=source,
        layout=a.layout,
        backend=a.numeric_backend,
    )


if __name__ == "__main__":
    sys.exit(main())
