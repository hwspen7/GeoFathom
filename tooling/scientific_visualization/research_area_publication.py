"""Run a geographic scientific result collection using automatically acquired public data.

The command is explicit operator authorization for reviewed protocols, not a
blind LLM planning benchmark. Missing input modalities remain in coverage.json.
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
from datetime import date
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid
import zipfile

import httpx
import psutil
from shapely.geometry import box, shape, mapping
from core.config import get_settings
from geometry.measure import measure_geometry
from intelligence.research_plan import Plan, TOOLS, research_software, ResearchContext
from intelligence.research_intelligence import capabilities, input_requirements
from intelligence.research_optical import ROLES
from intelligence.research_collection import verified_collection, safe_member
from orchestration.reproducibility import canonical_hash
from tooling.research_live_acceptance import check_publication, source_hashes


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


class Study:

    def __init__(self, c, project, area, out, memory, identity):
        self.c = c
        self.root = "/projects/" + project + "/research"
        self.area = area
        self.out = out
        self.identity = identity
        self.base = {"area": area, "max_pixels": 8_000_000, "memory_mb": memory}
        self.rows = []
        self.events = []
        self.scenes = {}
        self.contexts = [self.base]

    def call(self, method, path, **kwargs):
        r = self.c.request(method, path, **kwargs)
        if r.is_error:
            raise RuntimeError(
                "HTTP " + str(r.status_code) + " " + path + ": " + r.text[:4000]
            )
        return r

    def post(self, path, body):
        return self.call("POST", path, json=body).json()

    def record(self, row):
        self.events.append(row)
        save(self.out / "progress.json", self.events)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def dem(self, bbox):
        d = self.post("/imagery/dem/fetch", {"bbox": bbox, "resolution_m": 30})
        save(self.out / "dem-acquisition.json", d)
        require(
            d["valid_cells"] > 0
            and d["valid_coverage_pct"] >= 95
            and not d.get("missing_tiles"),
            "Public DSM source coverage incomplete",
        )
        ctx = {
            **self.base,
            "dem_id": d["asset"]["id"],
            "dem_meters_confirmed": True,
        }
        self.contexts.append(ctx)
        return ctx

    def candidates(self, bbox, year):
        import calendar

        result = []
        for collection in ("sentinel-2-c1-l2a", "sentinel-2-l2a"):
            for month in range(1, 13):
                a = f"{month:02d}-01"
                b = f"{month:02d}-{calendar.monthrange(year,month)[1]:02d}"
                try:
                    d = self.post(
                        self.root + "/data/discover",
                        {
                            "bbox": bbox,
                            "collection": collection,
                            "start_date": f"{year}-{a}",
                            "end_date": f"{year}-{b}",
                            "max_cloud_percent": 35,
                            "min_bbox_overlap": 0.99,
                            "limit": 12,
                        },
                    )
                    save(
                        self.out / f"discovery-{collection}-{year}-{a}.json", d
                    )
                    result.extend(d["candidates"])
                except Exception as e:
                    self.record(
                        {
                            "tool": "sentinel_discovery",
                            "status": "FAILED_OR_BLOCKED",
                            "collection": collection,
                            "year": year,
                            "month": month,
                            "detail": str(e),
                        }
                    )
            if result:
                break
        unique = {r["id"]: r for r in result}
        ranked = sorted(
            unique.values(),
            key=lambda r: (
                r["reported_cloud_percent"],
                -date.fromisoformat(r["acquisition_day_utc"]).toordinal(),
                r["id"],
            ),
        )
        # Diversify the bounded trial set by acquisition month before retrying
        # multiple scenes from a single month. QA acceptance remains 85%.
        first = []
        rest = []
        months = set()
        for row in ranked:
            month = row["acquisition_day_utc"][:7]
            (rest if month in months else first).append(row)
            months.add(month)
        save(self.out / f"candidate-ranking-{year}.json", first + rest)
        return first + rest

    def acquire(self, scene, role):
        key = (scene["id"], role)
        if key in self.scenes:
            return self.scenes[key]
        request = {"item": scene["id"], "role": role}
        m = self.post(self.root + "/data/acquisition/resolve", request)
        if role != "scl":
            require(
                m.get("catalog_calibration"),
                "Catalog reflectance calibration missing",
            )
        d = self.post(
            self.root + "/data/acquisition/download",
            {
                **request,
                "manifest_sha256": m["manifest_sha256"],
                "confirm_download": True,
            },
        )
        folder = self.out / "acquisitions"
        folder.mkdir(exist_ok=True)
        save(
            folder / (scene["id"] + "-" + role + ".json"),
            {"manifest": m, "download": d},
        )
        a = d["asset"]
        b = {"image_id": a["id"], "sha256": a["sha256"], "band": 1}
        if role != "scl":
            b.update(encoding="explicit", **m["catalog_calibration"])
        self.scenes[key] = b
        return b

    def optical(self, bbox, scene, roles, template, label):
        bindings = {r: self.acquire(scene, r) for r in roles}
        qa = {**self.acquire(scene, "scl"), "scheme": "sentinel_clear"}
        t = bindings[template]
        a = self.post(
            self.root + "/data/assemble",
            {
                "template_id": t["image_id"],
                "template_sha256": t["sha256"],
                "bbox": bbox,
                "area": self.area,
                "bindings": bindings,
                "qa": qa,
                "minimum_valid_fraction": 0.85,
                "acquisition_date": scene["acquisition_day_utc"],
                "confirm_same_acquisition_and_calibration": True,
            },
        )
        save(self.out / ("assembly-" + label + ".json"), a)
        ctx = {
            **self.base,
            "image_id": a["asset"]["id"],
            "optical_config": {
                **a["suggested_optical_config"],
                "reflectance_confirmed": True,
            },
        }
        self.contexts.append(ctx)
        return ctx

    def run(self, label, title, ctx, tool, params=None):
        return self.run_plan(
            label,
            title,
            ctx,
            [{"id": "result", "tool": tool, "params": params or {}}],
        )

    def run_plan(
        self,
        label,
        title,
        ctx,
        steps,
        *,
        expected_sources=None,
        positive_metrics=None,
        figure_policy="professional",
        figures=None,
    ):
        folder = self.out / "runs" / label
        folder.mkdir(parents=True)
        expected = [
            {"step": step["id"], "tool": step["tool"]} for step in steps
        ]
        try:
            plan = Plan.model_validate(
                {
                    "title": title,
                    "steps": steps,
                    "figure_policy": figure_policy,
                    "figures": figures or [],
                }
            ).model_dump(mode="json")
            question = (
                title
                + ". Execute this explicitly authorized scientific protocol and produce evidence-bound results."
            )
            body = {
                "question": question,
                "context": ctx,
                "plan": plan,
                "prepare": True,
            }
            save(folder / "request.json", body)
            review = self.post(self.root + "/design/assess", body)
            save(folder / "assessment.json", review)
            proposal = review.get("proposal")
            require(proposal is not None, str(review.get("assessment")))
            require(
                proposal["context"]["software"] == self.identity
                and proposal["plan"] == plan,
                "Scientific candidate changed",
            )
            if expected_sources is not None:
                require(
                    source_hashes(proposal["context"]) == expected_sources,
                    "Approved source hashes differ from reviewed real inputs",
                )
            run = self.post(
                self.root + "/runs",
                {
                    "question": question,
                    "context": ctx,
                    "plan": proposal["plan"],
                    "plan_sha256": proposal["plan_sha256"],
                    "autonomous": False,
                    "request_id": str(uuid.uuid4()),
                },
            )
            save(folder / "run.json", run)
            root = self.root + "/runs/" + run["id"]
            deadline = time.monotonic() + 3600
            while True:
                require(
                    time.monotonic() < deadline,
                    "Scientific execution deadline exceeded",
                )
                state = self.call("POST", root + "/advance").json()
                save(folder / "state.json", state)
                if state["status"] == "completed":
                    break
                require(
                    state["status"] not in ("failed", "cancelled"),
                    "Scientific execution failed: "
                    + str(state.get("steps"))[:800],
                )
                time.sleep(1)
            report = self.call("GET", root + "/report").json()
            save(folder / "report.json", report)
            require(
                report["complete"] and report["status"] == "completed",
                "Incomplete report",
            )
            require(
                report["plan_sha256"] == proposal["plan_sha256"],
                "Plan identity differs",
            )
            require(
                report["context"]["software"] == self.identity
                and source_hashes(report["context"])
                == source_hashes(proposal["context"]),
                "Source/software identity differs",
            )
            require(
                canonical_hash(
                    {k: v for k, v in report.items() if k != "report_sha256"}
                )
                == report["report_sha256"],
                "Report checksum differs",
            )
            require(
                sorted((v["step"], v["tool"]) for v in report["sections"])
                == sorted((v["step"], v["tool"]) for v in expected),
                "Unexpected scientific scope",
            )
            for s in report["sections"]:
                require(
                    s["status"] == "completed"
                    and s["verification"]
                    == "contract_and_input_identity_checked"
                    and s["evidence"]["execution_receipt"],
                    "Unverified scientific step",
                )
            if positive_metrics:
                for section in report["sections"]:
                    metric = positive_metrics.get(section["step"])
                    if metric:
                        require(
                            section["metrics"].get(metric, 0) > 0,
                            "Missing positive real support: " + metric,
                        )
            archive = folder / "research.zip"
            with self.c.stream(
                "GET", root + "/report", params={"format": "zip"}
            ) as response:
                response.raise_for_status()
                size = 0
                with archive.open("xb") as f:
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        require(
                            size <= 48_000_000, "Child archive limit exceeded"
                        )
                        f.write(chunk)
            quality = check_publication(archive.read_bytes(), report)
            save(folder / "publication-quality.json", quality)
            self.rows.append(
                {"label": label, "report": report, "archive": archive}
            )
            for spec in expected:
                self.record(
                    {
                        **spec,
                        "label": label,
                        "status": "PASS",
                        "run_figures": quality["figure_count"],
                        "figure_inventory": quality["figure_inventory"],
                    }
                )
        except Exception as e:
            (folder / "error.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            for spec in expected:
                self.record(
                    {
                        **spec,
                        "label": label,
                        "status": "FAILED_OR_BLOCKED",
                        "detail": str(e)[:1000],
                    }
                )

    def terrain(self, ctx):
        jobs = [
            (
                "summary",
                "Elevation and slope statistics",
                "terrain_summary",
                {"gradient_method": "horn"},
            ),
            (
                "surface-geometry",
                "Native triangulated surface geometry",
                "terrain_surface_geometry",
                {},
            ),
            (
                "terrain-horizon",
                "Finite-radius terrain horizon",
                "terrain_horizon",
                {"radius_cells": 8},
            ),
            (
                "morphology",
                "Horn native-grid geomorphology",
                "terrain_morphology",
                {"gradient_method": "horn"},
            ),
            (
                "zt-morphology",
                "Zevenbergen-Thorne geomorphology",
                "terrain_morphology",
                {"gradient_method": "zevenbergen_thorne"},
            ),
            (
                "slope-methods",
                "Slope method comparison",
                "terrain_sensitivity",
                {},
            ),
            (
                "multiscale",
                "Multiscale terrain structure",
                "terrain_multiscale",
                {"radii": [1, 2, 4]},
            ),
            (
                "moran",
                "Global terrain autocorrelation",
                "terrain_autocorrelation",
                {"permutations": 99, "seed": 42},
            ),
            (
                "uncertainty",
                "Assumed independent DEM error sensitivity",
                "terrain_uncertainty",
                {
                    "sigma_m": 0.5,
                    "samples": 32,
                    "seed": 42,
                    "error_model": "independent",
                },
            ),
            (
                "conditioning",
                "Filled DEM drainage conditioning",
                "hydrology_conditioning",
                {"conditioning": "fill"},
            ),
            (
                "network",
                "Drainage network and dominant basin",
                "hydrology_network",
                {
                    "conditioning": "fill",
                    "stream_cells": 100,
                    "order_scheme": "strahler",
                },
            ),
            (
                "routing-sensitivity",
                "Routing method sensitivity",
                "hydrology_sensitivity",
                {"conditioning": "fill", "stream_cells": 100},
            ),
            (
                "hand",
                "Drainage-relative height screening",
                "hydrology_hand",
                {
                    "conditioning": "fill",
                    "stream_cells": 100,
                    "height_threshold_m": 2.0,
                },
            ),
            (
                "runoff",
                "Assumed 50 mm event runoff",
                "hydrology_runoff_scenario",
                {
                    "rainfall_mm": 50.0,
                    "curve_number": 75.0,
                    "conditioning": "fill",
                },
            ),
            (
                "diffusive-wave",
                "Closed-domain assumed rainfall screening",
                "hydrology_diffusive_wave",
                {"rainfall_mm": 50.0, "curve_number": 75.0, "steps": 10},
            ),
        ]
        for method in ("d8", "dinf", "mfd"):
            jobs.append(
                (
                    "flow-" + method,
                    "Global " + method + " contributing area",
                    "hydrology_flow",
                    {"routing": method, "conditioning": "fill"},
                )
            )
        for label, title, tool, params in jobs:
            self.run(label, title, ctx, tool, params)

    def optics(self, bbox, years):
        groups = [
            ("10m", ("blue", "green", "red", "nir"), "red"),
            (
                "20m",
                ("blue", "green", "red", "nir", "rededge", "swir1", "swir2"),
                "swir1",
            ),
        ]
        chosen = {}
        for year in years:
            candidates = self.candidates(bbox, year)
            if not candidates:
                self.record(
                    {
                        "tool": "sentinel_discovery",
                        "status": "FAILED_OR_BLOCKED",
                        "year": year,
                        "detail": "No eligible catalog scenes",
                    }
                )
            for group, roles, template in groups:
                for scene in candidates[:12]:
                    try:
                        ctx = self.optical(
                            bbox, scene, roles, template, f"{year}-{group}"
                        )
                        chosen[(year, group)] = (
                            ctx,
                            scene["acquisition_day_utc"],
                        )
                        break
                    except Exception as e:
                        self.record(
                            {
                                "tool": "sentinel_assembly",
                                "status": "FAILED_OR_BLOCKED",
                                "scene": scene["id"],
                                "group": group,
                                "detail": str(e)[:4000],
                            }
                        )
        for group, roles, _ in groups:
            names = [
                name
                for name, req in ROLES.items()
                if set(req) <= set(roles)
                and (
                    group == "10m"
                    or not set(req) <= {"blue", "green", "red", "nir"}
                )
            ]
            earlier = chosen.get((years[0], group))
            latest = chosen.get((years[1], group))
            selected = latest or earlier
            if selected is None:
                continue
            ctx, day = selected
            for name in names:
                threshold = (
                    0.3
                    if name
                    in {
                        "ndvi",
                        "evi",
                        "evi2",
                        "savi",
                        "msavi2",
                        "osavi",
                        "gndvi",
                        "ndre",
                    }
                    else 0.0
                )
                self.run(
                    "index-" + name,
                    name.upper() + " calibrated index " + day,
                    ctx,
                    "optical_profile",
                    {"index": name, "threshold": threshold},
                )
                if (
                    earlier
                    and latest
                    and earlier[0]["optical_config"]
                    == latest[0]["optical_config"]
                ):
                    pair = {
                        **earlier[0],
                        "after_image_id": latest[0]["image_id"],
                    }
                    self.contexts.append(pair)
                    self.run(
                        "change-" + name,
                        name.upper()
                        + " change "
                        + earlier[1]
                        + " to "
                        + latest[1],
                        pair,
                        "optical_change",
                        {"index": name, "change_threshold": 0.1},
                    )

    def additional_protocols(self, runs):
        """Execute explicit operator-authored protocols against registered assets."""
        for row in runs:
            ctx = {**self.base, **row["context"]}
            self.contexts.append(ctx)
            self.run_plan(row["label"], row["title"], ctx, row["steps"])

    def coverage(self):
        rows = []
        for tool in sorted(TOOLS):
            attempts = [r for r in self.events if r.get("tool") == tool]
            if attempts:
                passed = sum(r["status"] == "PASS" for r in attempts)
                rows.append(
                    {
                        "tool": tool,
                        "status": "PASS"
                        if passed == len(attempts)
                        else ("PARTIAL" if passed else "FAILED_OR_BLOCKED"),
                        "passed_variants": passed,
                        "attempted_variants": len(attempts),
                        "runs": attempts,
                    }
                )
            else:
                missing = [
                    input_requirements(
                        capabilities(ResearchContext.model_validate(ctx))
                    )[tool]
                    for ctx in self.contexts
                ]
                required = min(missing, key=len)
                rows.append(
                    {
                        "tool": tool,
                        "status": "NOT_EXECUTED",
                        "detail": (
                            "Missing verified input capabilities: "
                            + ", ".join(required)
                        )
                        if required
                        else "Inputs may exist but no qualified automatic protocol is registered.",
                    }
                )
        return rows


def load_protocols(path):
    import re

    with Path(path).open("rb") as stream:
        raw = stream.read(1_000_001)
    require(len(raw) <= 1_000_000, "Protocol file exceeds byte budget")
    data = json.loads(raw)
    require(
        isinstance(data, dict)
        and set(data) == {"schema", "runs"}
        and data["schema"] == "geofathom-real-input-protocols-1",
        "Invalid real-input protocol schema",
    )
    runs = data["runs"]
    require(
        isinstance(runs, list) and 1 <= len(runs) <= 128,
        "Expected 1–128 reviewed protocols",
    )
    seen = set()
    for row in runs:
        require(
            isinstance(row, dict)
            and set(row) == {"label", "title", "context", "steps"},
            "Invalid real-input protocol",
        )
        label = row["label"]
        require(
            isinstance(label, str)
            and re.fullmatch(r"external-[a-z0-9][a-z0-9_-]{0,79}", label)
            and label not in seen,
            "Use unique external- protocol labels",
        )
        seen.add(label)
        require(
            isinstance(row["title"], str)
            and 1 <= len(row["title"]) <= 160
            and row["title"].isascii(),
            "Use an English protocol title",
        )
        require(
            isinstance(row["context"], dict)
            and not (
                set(row["context"])
                & {"area", "feature_id", "max_pixels", "memory_mb"}
            ),
            "External protocol cannot replace the approved AOI or compute budget",
        )
        Plan.model_validate(
            {
                "title": row["title"],
                "steps": row["steps"],
                "figure_policy": "professional",
            }
        )
    return runs


def select_area(
    c, place, bbox, allow_envelope, out, *, area_file=None, place_id=None
):
    """Resolve a reproducible polygon, never silently substitute an envelope."""
    from hashlib import sha256

    guard = box(*bbox) if bbox else None
    diagnostics = []
    rows = []
    source = None
    if area_file is not None:
        path = Path(area_file)
        with path.open("rb") as stream:
            raw = stream.read(16_000_001)
        require(len(raw) <= 16_000_000, "Saved boundary exceeds byte budget")
        data = json.loads(raw)
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict) and isinstance(data.get("results"), list):
            rows = data["results"]
        elif isinstance(data, dict) and isinstance(data.get("origin"), dict):
            origin = data["origin"]
            row = origin.get("place")
            require(
                isinstance(row, dict)
                and data.get("geometry") == row.get("geometry"),
                "Saved study polygon is not identical to its mapped place evidence",
            )
            rows = [row]
        elif isinstance(data, dict) and "geometry" in data:
            rows = [data]
        else:
            raise ValueError(
                "Expected mapped search results or a saved mapped study area"
            )
        source = {
            "mode": "saved_mapped_place",
            "boundary_file_sha256": sha256(raw).hexdigest(),
        }
    elif place:
        try:
            r = c.get("/search", params={"q": place, "limit": 5})
            r.raise_for_status()
            rows = r.json()["results"]
            source = {"mode": "mapped_place"}
        except Exception as e:
            save(out / "geographic-search-error.json", {"error": str(e)})
            diagnostics.append(
                {"reason": "search_failed", "detail": str(e)[:1000]}
            )
    require(isinstance(rows, list), "Invalid geographic search results")
    save(out / "geographic-search.json", rows)
    for row in rows:
        if not isinstance(row, dict):
            diagnostics.append({"reason": "invalid_search_row"})
            continue
        identity = row.get("id")
        if (
            not identity
            and row.get("osm_type")
            and row.get("osm_id") is not None
        ):
            identity = f"osm:{row['osm_type']}:{row['osm_id']}"
        geom = row.get("geometry")
        reason = None
        try:
            if place_id and identity != place_id:
                reason = "different_place_identity"
            elif not isinstance(geom, dict) or geom.get("type") not in (
                "Polygon",
                "MultiPolygon",
            ):
                reason = "not_polygon"
            else:
                area = shape(geom)
                if not area.is_valid or area.is_empty or area.area <= 0:
                    reason = "invalid_polygon"
                elif guard is not None and (
                    not guard.buffer(0.003).covers(area)
                    or area.area < guard.area * 0.15
                ):
                    reason = "outside_guard_or_too_small"
                else:
                    minx, miny, maxx, maxy = area.bounds
                    if not (
                        -180 <= minx < maxx <= 180 and -90 <= miny < maxy <= 90
                    ):
                        reason = "invalid_wgs84_bounds"
                    else:
                        measure_geometry(geom)
                        save(
                            out / "geographic-selection.json",
                            {
                                "selected_id": identity,
                                "source": source,
                                "rejected": diagnostics,
                            },
                        )
                        return geom, {**source, "place": row}
        except Exception as e:
            reason = "invalid_geometry: " + str(e)[:500]
        diagnostics.append({"id": identity, "reason": reason})
    save(
        out / "geographic-selection.json",
        {"selected_id": None, "source": source, "rejected": diagnostics},
    )
    if bbox and allow_envelope and area_file is None and place_id is None:
        return mapping(box(*bbox)), {
            "mode": "explicit_envelope",
            "bbox": bbox,
            "qualification": "Bounding rectangle includes neighboring land and water; not an exact island outline.",
        }
    raise RuntimeError(
        "No qualified mapped polygon; inspect geographic-selection.json and geographic-search-error.json. "
        "Use --area-file with verified mapped search results to replay an exact boundary."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--place")
    p.add_argument("--bbox", type=float, nargs=4)
    p.add_argument("--allow-envelope", action="store_true")
    p.add_argument(
        "--area-file",
        type=Path,
        help="Replay a saved mapped geographic-search.json or study-area.json",
    )
    p.add_argument(
        "--place-id",
        help="Require exact mapped source identity, e.g. osm:relation:123",
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--years", type=int, nargs=2, default=[2024, 2025])
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--atlas",
        choices=("none", "curated", "all"),
        default="curated",
        help="Render verified supplemental maps after the original study; no scientific rerun.",
    )
    p.add_argument(
        "--professional",
        action="store_true",
        help="Export professional map sheets on real OSM geographic context",
    )
    p.add_argument(
        "--protocol-file",
        type=Path,
        help="Reviewed additional protocols with real registered imagery, point clouds and reference assets",
    )
    p.add_argument(
        "--project-id",
        help="Explicit existing project for registered reference and network layers",
    )
    p.add_argument(
        "--require-full-atlas",
        action="store_true",
        help="Fail unless every supplemental recipe renders at least once",
    )
    p.add_argument(
        "--unique-recipes",
        action="store_true",
        help="Render each supplemental recipe once on verified supporting evidence",
    )
    p.add_argument(
        "--atlas-output-gib",
        type=float,
        default=1.0,
        help="Supplemental atlas output budget in GiB (0.25–8)",
    )
    p.add_argument(
        "--atlas-workers",
        type=int,
        default=0,
        help="Host-aware atlas workers (0 = automatic, 1–8 requested)",
    )
    p.add_argument(
        "--atlas-cache-dir", type=Path, help="Verified persistent figure cache"
    )
    p.add_argument(
        "--atlas-numeric-backend",
        choices=("cpu", "cuda", "cpp", "cpp-cuda"),
        default="cpu",
    )
    p.add_argument(
        "--basemap-file",
        type=Path,
        help="Reuse a previously saved OSM context snapshot instead of requesting public context",
    )
    p.add_argument(
        "--map-layout",
        choices=("a4-landscape", "a3-landscape", "a4-portrait"),
        default="a4-landscape",
    )
    args = p.parse_args()
    if args.basemap_file and not args.professional:
        p.error("--basemap-file requires --professional")
    if args.require_full_atlas and args.atlas != "all":
        p.error("--require-full-atlas requires --atlas all")
    if not 0.25 <= args.atlas_output_gib <= 8:
        p.error("Atlas output budget must be 0.25–8 GiB")
    protocols = load_protocols(args.protocol_file) if args.protocol_file else []
    if not args.execute:
        p.error(
            "Use --execute to authorize public downloads and reviewed scientific execution."
        )
    if not (args.place or args.bbox or args.area_file):
        p.error(
            "Provide a geographic place, saved mapped area or study envelope."
        )
    if args.allow_envelope and (args.area_file or args.place_id):
        p.error("Exact boundary replay cannot fall back to an envelope.")
    if args.place_id and not (args.place or args.area_file):
        p.error("Place identity requires a search or saved boundary.")
    if args.bbox and not (
        -180 <= args.bbox[0] < args.bbox[2] <= 180
        and -90 <= args.bbox[1] < args.bbox[3] <= 90
    ):
        p.error("Invalid study bounds.")
    if not 2017 <= args.years[0] < args.years[1] < date.today().year:
        p.error("Choose two completed Sentinel-2 L2A calendar years.")
    get_settings()
    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    require(token, "Missing model administrator token")
    args.output.mkdir(parents=True, exist_ok=False)
    from terrain.compute_resources import _cgroup_memory

    host = psutil.virtual_memory()
    _, available = _cgroup_memory(int(host.total), int(host.available))
    memory = min(512, available // (4 * 1024**2))
    require(
        memory >= 64,
        "Insufficient host memory for comprehensive native-grid study",
    )
    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=httpx.Timeout(1800, connect=30),
    ) as c:
        area, origin = select_area(
            c,
            args.place,
            args.bbox,
            args.allow_envelope,
            args.output,
            area_file=args.area_file,
            place_id=args.place_id,
        )
        bbox = list(shape(area).bounds)
        save(
            args.output / "study-area.json",
            {"geometry": area, "origin": origin},
        )
        title = (args.place or "Geographic study") + (
            " — study envelope" if origin["mode"] == "explicit_envelope" else ""
        )
        if args.project_id:
            project = str(uuid.UUID(args.project_id))
            require(project == args.project_id, "Use canonical project ID")
        else:
            r = c.post("/projects", json={"name": title[:160]})
            r.raise_for_status()
            project = r.json()["id"]
        r = c.get(
            "/projects/" + project + "/research/copilot/qualification-identity"
        )
        r.raise_for_status()
        identity = r.json()["software"]
        require(
            identity == research_software(),
            "Running API differs from local scientific candidate",
        )
        study = Study(c, project, area, args.output, int(memory), identity)
        save(
            args.output / "identity.json",
            {"project_id": project, "software": identity, "memory_mb": memory},
        )
        study.run("area", "Study area", study.base, "measure")
        try:
            dem = study.dem(bbox)
        except Exception as e:
            study.record(
                {
                    "tool": "dem_acquisition",
                    "status": "FAILED_OR_BLOCKED",
                    "detail": str(e),
                }
            )
        else:
            study.terrain(dem)
        study.optics(bbox, args.years)
        if protocols:
            study.additional_protocols(protocols)
        coverage = study.coverage()
        archive = args.output / "research.zip"
        index = verified_collection(
            archive, title, area, study.rows, coverage, identity=identity
        )
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                safe_member(name)
            z.extractall(args.output / "publication")
        from tooling.qualify_real_tool_coverage import audit as audit_real_tools

        verified_coverage = audit_real_tools(archive)
        save(args.output / "real-tool-coverage.json", verified_coverage)
        index.update(
            figure_count=index["figures"],
            verified_tools=verified_coverage["verified_tools"],
            registered_tools=verified_coverage["registered_tools"],
            complete_real_tool_coverage=verified_coverage["complete"],
            visual_review="PENDING",
            independent_reference_accuracy="NOT_TESTED",
        )
        save(args.output / "summary.json", index)
        if args.professional and study.rows:
            from tooling.research_professional_maps import export as professional_export, assembly_rgb

            rgb = None
            try:
                rgb = assembly_rgb(args.output)
            except Exception as e:
                save(
                    args.output / "professional-rgb-error.json",
                    {"error": str(e)},
                )
            rc = professional_export(
                archive,
                args.output / "professional-maps",
                basemap_file=args.basemap_file,
                fetch_osm=args.basemap_file is None,
                rgb=rgb,
                layout=args.map_layout,
                backend=args.atlas_numeric_backend,
            )
            maps = json.loads(
                (args.output / "professional-maps" / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            index["professional_maps"] = {
                "rendered": maps["rendered"],
                "failed": len(maps["failed"]),
                "exit_code": rc,
                "tools_without_rendered_maps": maps.get(
                    "tools_without_rendered_maps"
                ),
            }
            save(args.output / "summary.json", index)
        if args.atlas != "none" and study.rows:
            from tooling.research_atlas_export import export
            from intelligence.research_collection import MAX_COLLECTION_BYTES

            status = export(
                archive,
                args.output / "atlas",
                args.atlas,
                unique_recipes=args.unique_recipes,
                max_output_bytes=int(
                    args.atlas_output_gib * MAX_COLLECTION_BYTES
                ),
                workers=args.atlas_workers,
                cache_dir=args.atlas_cache_dir,
                backend=args.atlas_numeric_backend,
            )
            extra = json.loads(
                (args.output / "atlas" / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            index["atlas"] = {
                "rendered": extra["rendered"],
                "failed": len(extra["failed"]),
                "unsupported_or_duplicate": len(
                    extra["unsupported_or_duplicate"]
                ),
                "exit_code": status,
                "unique_rendered": extra["unique_rendered"],
                "unique_missing": extra["unique_missing"],
                "budget_exhausted": extra["budget_exhausted"],
                "render_attempts": extra["render_attempts"],
                "skipped_repeated_recipes": extra["skipped_repeated_recipes"],
                "elapsed_seconds": extra["elapsed_seconds"],
                "workers": extra["workers"],
                "cache_hits": extra["cache_hits"],
                "numeric_backend": extra["numeric_backend"],
                "complete_registry_coverage": extra[
                    "complete_registry_coverage"
                ],
                "composition": extra.get("composition"),
            }
            if (
                args.require_full_atlas
                and not extra["complete_registry_coverage"]
            ):
                index["atlas"]["exit_code"] = 2
        save(args.output / "summary.json", index)
        print(
            "Verified publications:",
            index["runs"],
            "Figures:",
            index["figures"],
            "Tools:",
            index["verified_tools"],
            "/",
            len(TOOLS),
            flush=True,
        )
        print("OUTPUT:", args.output.resolve(), flush=True)
        return (
            0
            if index["verified_tools"] == len(TOOLS)
            and not index.get("atlas", {}).get("exit_code")
            and not index.get("professional_maps", {}).get("exit_code")
            else 2
        )


if __name__ == "__main__":
    sys.exit(main())
