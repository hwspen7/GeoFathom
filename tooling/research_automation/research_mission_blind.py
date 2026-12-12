"""Preregistered open-language, disjoint-region mission qualification.

Expected tools and acceptance criteria are evaluator-only. No benchmark DAG,
source asset, computed value, or preset is supplied to the model. Source
dates, units and acquisition authorization are separately reviewed inputs.
A pass certifies this mission workflow, not independent scientific accuracy.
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
import json
import os
import random
import secrets
import time
from pathlib import Path
from uuid import uuid4

import httpx
from shapely.geometry import Point, box, mapping, shape
from intelligence.research_plan import Plan, TOOLS, research_software
from intelligence.research_declared_protocol import parse
from orchestration.reproducibility import canonical_hash
from tooling.research_live_replay import read_cases, save, require
from tooling.research_live_acceptance import check_publication

# Each tuple is a geographic evaluation pool, not a prepared research plan.
POOLS = {
    "urban": [
        ("Fort Collins, Colorado, USA", -105.0844, 40.5853),
        ("Madison, Wisconsin, USA", -89.4012, 43.0731),
    ],
    "hydrology": [
        ("Roanoke, Virginia, USA", -79.9414, 37.2710),
        ("Asheville, North Carolina, USA", -82.5515, 35.5951),
    ],
    "optical": [
        ("Montpellier, France", 3.8767, 43.6119),
        ("Girona, Spain", 2.8214, 41.9794),
    ],
    "marine": [
        ("central Pacific Ocean", -145, 15),
        ("South Atlantic Ocean", -35, -15),
    ],
    "lidar": [
        ("Boulder, Colorado, USA", -105.2705, 40.0150),
        ("Flagstaff, Arizona, USA", -111.6513, 35.1983),
    ],
}


def make_case(family, site):
    place, lon, lat = site
    common = " Produce a professional illustrated scientific report with verified evidence and limitations."
    row = {
        "family": family,
        "place": place,
        "center": [lon, lat],
        "radius_m": 250,
        "context": None,
        "source_options": {"minimum_valid_fraction": 0.95},
    }
    if family == "urban":
        row.update(
            question=f"Within the reviewed study area at {place}, identify building footprints from aerial photographs and calculate building counts and footprint areas. Assess their relationship to ground elevation and slope using the same area. Use aerial imagery acquired in 2023 and metre-valued terrain."
            + common,
            expected_tools=[
                "building_extraction",
                "building_statistics",
                "building_terrain",
            ],
        )
        row["source_options"].update(
            aerial_start="2023-01-01",
            aerial_end="2023-12-31",
            dem_resolution_m=10,
        )
    elif family == "hydrology":
        row.update(
            radius_m=1000,
            question=f"At {place}, characterize terrain relief and slopes, hydrologically condition depressions, and map flow direction and contributing drainage area with D8 routing. Compare a multiple-flow routing result as a sensitivity assessment, not a flood prediction."
            + common,
            expected_tools=[
                "terrain_summary",
                "hydrology_conditioning",
                "hydrology_flow",
                "hydrology_sensitivity",
            ],
        )
        row["source_options"].update(dem_resolution_m=10)
    elif family == "optical":
        row.update(
            radius_m=1000,
            question=f"At {place}, quantify the spatial distribution of NDVI in June 2023 and its change from June 2023 to June 2025 using calibrated cloud-screened Sentinel-2 observations. Report changes with valid-observation coverage, and do not infer causation."
            + common,
            expected_tools=["optical_profile", "optical_change"],
            expected_parameters={
                "optical_profile": {"index": "ndvi"},
                "optical_change": {"index": "ndvi"},
            },
        )
        row["source_options"].update(
            optical_start="2023-06-01",
            optical_end="2023-06-30",
            optical_after_start="2025-06-01",
            optical_after_end="2025-06-30",
            alignment_policy="coarsest_nearest",
            minimum_valid_fraction=0.8,
        )
    elif family == "marine":
        area = mapping(box(lon - 1.5, lat - 1.5, lon + 1.5, lat + 1.5))
        row.update(
            radius_m=None,
            context={"area": json.loads(json.dumps(area))},
            question=f"Analyze sea-surface temperature in the reviewed open-water area of the {place}. Use 16 actual observations starting 2021-01-01 at sixteen-day intervals. Estimate spatial temporal trends and forecast the next observation with historical holdout testing. Quantify persistence above 25 degrees Celsius and map the results."
            + common,
            expected_tools=[
                "raster_trend",
                "raster_forecast",
                "raster_temporal_persistence",
            ],
        )
        row["source_options"].update(
            sst_start="2021-01-01", sst_count=16, sst_interval_days=16
        )
    elif family == "lidar":
        row.update(
            radius_m=30,
            question=f"Use a real LiDAR survey at {place}, acquired in 2020, to assess the spatial quality and distribution of native point returns, estimate local three-dimensional surface geometry and characterize canopy heights relative to classified ground points. Retain acquisition, coordinate reference and coverage limitations."
            + common,
            expected_tools=["lidar_quality", "lidar_geometry", "lidar_canopy"],
        )
        row["source_options"].update(
            lidar_start="2020-01-01", lidar_end="2020-12-31"
        )
    return row


def preregister(campaign, seed, manifest=None):
    old = [shape(r["report"]["context"]["area"]) for r in read_cases(campaign)]
    rng = random.Random(seed)
    if manifest:
        cases = json.loads(Path(manifest).read_bytes())
        if isinstance(cases, dict):
            cases = cases.get("cases")
        require(
            isinstance(cases, list) and 1 <= len(cases) <= 100,
            "Supply 1–100 separately preregistered cases.",
        )
    else:
        cases = []
        for family, pool in POOLS.items():
            eligible = [
                site
                for site in pool
                if not any(
                    box(
                        site[1] - 0.1,
                        site[2] - 0.1,
                        site[1] + 0.1,
                        site[2] + 0.1,
                    ).intersects(a)
                    for a in old
                )
            ]
            require(
                eligible, "No geographically disjoint candidate in " + family
            )
            cases.append(make_case(family, rng.choice(eligible)))
    require(
        len({r["question"] for r in cases}) == len(cases),
        "Repeated question in independent campaign.",
    )
    for row in cases:
        require(
            row["expected_tools"] and set(row["expected_tools"]) <= set(TOOLS),
            "Invalid evaluator tool coverage.",
        )
        require(
            parse(row["question"]) is None,
            "Explicit protocol prompts cannot enter open-language qualification.",
        )
    return cases, old


def verify_design(case, design):
    planner = design.get("planner", {})
    require(
        planner.get("mode") == "data_independent_design"
        and planner.get("provider")
        and planner.get("model"),
        "Missing live model design provenance.",
    )
    require(
        design.get("status") == "designed" and design.get("plan"),
        "Model did not design the scientific mission: "
        + str(design.get("status"))
        + " / "
        + str(design.get("clarification"))[:300],
    )
    plan = Plan.model_validate(design["plan"])
    require(
        plan.intent_requirements is not None, "Missing frozen intent contract."
    )
    require(
        plan.figure_policy == "professional",
        "Professional figure policy omitted.",
    )
    by_tool = {s.tool for s in plan.steps if s.when is None}
    require(
        set(case["expected_tools"]) <= by_tool,
        "Requested scientific deliverables omitted: "
        + str(sorted(set(case["expected_tools"]) - by_tool)),
    )
    for tool, params in case.get("expected_parameters", {}).items():
        require(
            any(
                s.tool == tool
                and all(s.params.get(k) == v for k, v in params.items())
                for s in plan.steps
            ),
            "Requested parameter omitted: " + tool,
        )
    return plan


def choose_sources(preview):
    require(
        not preview["conflicts"],
        "Incompatible scientific source roles: "
        + json.dumps(preview["conflicts"], ensure_ascii=False),
    )
    from intelligence.research_source_preparation import MAX_OPTICAL_CANDIDATES

    selected = {}
    for a in preview["actions"]:
        require(
            a["status"] in ("ready_for_download_approval", "candidates_found"),
            "Source unavailable: "
            + a["role"]
            + " / "
            + a["status"]
            + " / "
            + json.dumps(
                {
                    k: a.get(k)
                    for k in (
                        "attempts",
                        "rejected",
                        "alternative_dates",
                        "coverage",
                        "provider_diagnostics",
                        "reason",
                        "steps",
                        "keys",
                    )
                },
                ensure_ascii=False,
            ),
        )
        if a["mode"] == "paired_optical_scenes":
            pair = a["pairs"][0]
            selected.update(
                optical_item=pair["before"], optical_after_item=pair["after"]
            )
            valid = {(p["before"], p["after"]) for p in a["pairs"]}
            before = [pair["before"]]
            after = [pair["after"]]
            for row in a["candidates"]:
                uid = row["id"]
                if (
                    uid not in before
                    and len(before) < MAX_OPTICAL_CANDIDATES
                    and all((uid, x) in valid for x in after)
                ):
                    before.append(uid)
            for row in a["after_candidates"]:
                uid = row["id"]
                if (
                    uid not in after
                    and len(after) < MAX_OPTICAL_CANDIDATES
                    and all((x, uid) in valid for x in before)
                ):
                    after.append(uid)
            if len(before) > 1:
                selected["optical_fallback_items"] = before[1:]
            if len(after) > 1:
                selected["optical_after_fallback_items"] = after[1:]
        elif a["mode"] in ("single_optical_scene", "naip_rgb", "native_lidar"):
            key = {
                "single_optical_scene": "optical_item",
                "naip_rgb": "aerial_item",
                "native_lidar": "lidar_item",
            }[a["mode"]]
            selected[key] = a["candidates"][0]["id"]
            if a["mode"] == "single_optical_scene" and len(a["candidates"]) > 1:
                selected["optical_fallback_items"] = [
                    r["id"] for r in a["candidates"][1:MAX_OPTICAL_CANDIDATES]
                ]
            # Explicit benchmark approval of reviewed equivalent candidates,
            # never a different date or unsupported data role.
            if len(a["candidates"]) > 1 and a["mode"] in (
                "naip_rgb",
                "native_lidar",
            ):
                selected[
                    "aerial_fallback_items"
                    if a["mode"] == "naip_rgb"
                    else "lidar_fallback_items"
                ] = [r["id"] for r in a["candidates"][1:3]]
    return selected


def run(args):
    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN")
    require(token, "Operator token required.")
    require(
        args.execute,
        "Explicit --execute approval required for real acquisition and computation.",
    )
    cases, old = preregister(args.campaign, args.seed, args.manifest)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "seed": args.seed,
        "cases": cases,
        "scope": "Unseen relative to supplied historical campaign, not proof of independent scientific accuracy.",
    }
    save(out / "manifest.json", manifest)
    summary = {
        "manifest_sha256": canonical_hash(manifest),
        "expected": len(cases),
        "results": [],
    }
    seen = list(old)
    software = research_software()
    with httpx.Client(
        base_url=args.url,
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=httpx.Timeout(1200, connect=15),
        follow_redirects=False,
    ) as client:

        def post(path, data=None, *, timeout=None):
            kwargs = {"timeout": timeout} if timeout is not None else {}
            r = (
                client.post(path, json=data, **kwargs)
                if data is not None
                else client.post(path, **kwargs)
            )
            if not r.is_success:
                save(
                    folder / "http-error.json",
                    {"path": path, "status": r.status_code, "response": r.text},
                )
                raise RuntimeError("HTTP " + str(r.status_code) + ": " + r.text)
            return r.json()

        def get(path):
            r = client.get(path)
            r.raise_for_status()
            return r.json()

        def drive(root, uid):
            deadline = time.monotonic() + args.execution_timeout
            while time.monotonic() < deadline:
                state = get(root + "/runs/" + uid)
                if state["status"] == "completed":
                    return
                require(
                    state["status"] not in ("failed", "cancelled"),
                    "Scientific execution failed.",
                )
                time.sleep(2)
            raise TimeoutError("Mission execution deadline exceeded.")

        def archive(root, uid, folder):
            path = folder / "research.zip"
            with client.stream(
                "GET",
                root + "/runs/" + uid + "/report",
                params={"format": "zip"},
            ) as r:
                r.raise_for_status()
                size = 0
                with path.open("xb") as f:
                    for chunk in r.iter_bytes():
                        size += len(chunk)
                        require(
                            size <= 48_000_000,
                            "Evidence archive exceeds budget.",
                        )
                        f.write(chunk)
            return path

        for i, case in enumerate(cases, 1):
            folder = out / f"case-{i:03d}"
            folder.mkdir()
            status = {
                "family": case["family"],
                "place": case["place"],
                "passed": False,
                "stage": "geography",
            }
            uid = None
            root = None
            try:
                project = post(
                    "/projects",
                    {
                        "name": "Mission "
                        + str(i)
                        + " "
                        + case["family"]
                        + " "
                        + str(uuid4())[:8]
                    },
                )["id"]
                root = "/projects/" + project + "/research"
                require(
                    get(root + "/copilot/qualification-identity")["software"]
                    == software,
                    "Restart API on the candidate software.",
                )
                body = {
                    "question": case["question"],
                    "model_id": args.model_id,
                    "context": case["context"],
                    "radius_m": case["radius_m"],
                }
                location = post(root + "/mission/locate", body)
                save(folder / "location.json", location)
                require(
                    location["stage"] == "area_review",
                    "Location resolution failed: "
                    + json.dumps(
                        {
                            k: location.get(k)
                            for k in (
                                "stage",
                                "clarification",
                                "location_quote",
                                "location_attempts",
                                "blocked",
                            )
                        },
                        ensure_ascii=False,
                    )[:900],
                )
                selection = {"request": body, "confirm_area": True}
                if case["context"]:
                    area = shape(case["context"]["area"])
                    status["geography_mode"] = "operator_reviewed_geometry"
                else:
                    point = Point(*case["center"])
                    matches = [
                        x
                        for x in location["candidates"]
                        if shape(x["area"]).distance(point) < 0.04
                    ]
                    require(
                        len(matches) == 1,
                        "Ambiguous or incorrect independent place match.",
                    )
                    chosen = matches[0]
                    area = shape(chosen["area"])
                    selection.update(
                        place_id=chosen["place_id"],
                        place_sha256=chosen["place_sha256"],
                        location_quote=location["location_quote"],
                    )
                    status["geography_mode"] = location.get(
                        "location_resolution", "unknown"
                    )
                require(
                    not any(area.intersects(a) for a in seen),
                    "AOI overlaps prior known or current qualification region.",
                )
                seen.append(area)
                status["stage"] = "planning"
                d = post(root + "/mission/design", selection)
                save(folder / "design.json", d)
                plan = verify_design(case, d["design"])
                status["planning_passed"] = True
                context = d["context"]
                status["stage"] = "source_preparation"
                source = {
                    "question": case["question"],
                    "plan": plan.model_dump(mode="json"),
                    "context": context,
                    **case["source_options"],
                }
                preview = post(
                    root + "/mission/prepare",
                    {**source, "model_id": args.model_id},
                )["preview"]
                save(folder / "source-preview.json", preview)
                status["source_availability"] = preview.get("availability")
                selected = choose_sources(preview)
                if preview["actions"]:
                    # Keep the local HTTP read deadline above the independently
                    # bounded native LAZ transfer and decoding budget only for
                    # missions that actually acquire a USGS point cloud.
                    source_timeout = None
                    if selected.get("lidar_item"):
                        from imagery.usgs_lidar_sources import NATIVE_LAZ_TOTAL_SECONDS

                        source_timeout = httpx.Timeout(
                            NATIVE_LAZ_TOTAL_SECONDS + 600, connect=15
                        )
                    acquired = post(
                        root + "/data/prepare-approved",
                        {
                            **source,
                            "selection": {
                                k: v
                                for k, v in preview.items()
                                if k != "preview_sha256"
                            },
                            "preview_sha256": preview["preview_sha256"],
                            "confirm_download": True,
                            "confirm_physical_semantics": True,
                            **selected,
                        },
                        timeout=source_timeout,
                    )
                    save(folder / "acquisition.json", acquired)
                    context = acquired["context"]
                sealed = post(
                    root + "/mission/seal",
                    {
                        "question": case["question"],
                        "context": context,
                        "plan": source["plan"],
                        "prepare": True,
                    },
                )
                save(folder / "sealed.json", sealed)
                require(
                    sealed["stage"] == "execution_review"
                    and sealed["proposal"],
                    "Source preflight did not admit the plan.",
                )
                p = sealed["proposal"]
                require(
                    p["context"]["area_sha256"] == d["area_sha256"]
                    and p["plan"] == source["plan"],
                    "Plan or AOI changed during acquisition.",
                )
                status["stage"] = "execution"
                uid = post(
                    root + "/runs",
                    {
                        "question": case["question"],
                        "context": context,
                        "plan": p["plan"],
                        "plan_sha256": p["plan_sha256"],
                        "autonomous": True,
                        "request_id": str(uuid4()),
                    },
                )["id"]
                status["run_id"] = uid
                drive(root, uid)
                report = get(root + "/runs/" + uid + "/report")
                save(folder / "report.json", report)
                require(
                    report["plan_sha256"] == p["plan_sha256"]
                    and report["complete"],
                    "Report not bound to approved research.",
                )
                status["stage"] = "audit_and_publication"
                audit = get(root + "/mission/runs/" + uid + "/audit")
                save(folder / "audit.json", audit)
                require(
                    audit["complete"] and audit["requirements_bound"],
                    "Evidence audit failed.",
                )
                status["publication"] = check_publication(
                    archive(root, uid, folder).read_bytes(), report
                )
                review = post(
                    root + "/mission/runs/" + uid + "/review",
                    {"question": case["question"], "model_id": args.model_id},
                )
                save(folder / "review.json", review)
                require(
                    review["stage"] == "reviewed"
                    and review["interpretation"]["facts"],
                    "Missing evidence-based scientific interpretation.",
                )
                (folder / "synthesis.md").write_text(
                    review["synthesis_markdown"], encoding="utf-8"
                )
                status["stage"] = "followup"
                status["followup"] = []
                if args.followup_rounds:
                    envelope = {
                        "model_id": args.model_id,
                        "allowed_tools": sorted({s.tool for s in plan.steps}),
                        "round_limit": args.followup_rounds,
                        "total_new_jobs": 6,
                        "total_model_passes": 0,
                        "confirm_revision": True,
                    }
                    for j in range(args.followup_rounds):
                        revision = post(
                            root + "/mission/runs/" + uid + "/followup",
                            envelope,
                        )
                        save(folder / f"followup-{j+1}.json", revision)
                        status["followup"].append(revision["stage"])
                        if revision["stage"] == "stopped":
                            break
                        uid = revision["run"]["id"]
                        drive(root, uid)
                        child = get(root + "/mission/runs/" + uid + "/audit")
                        save(folder / f"followup-audit-{j+1}.json", child)
                        require(
                            child["complete"],
                            "Follow-up evidence audit failed.",
                        )
                status["stage"] = "completed"
                status["passed"] = True
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                TypeError,
                OSError,
                RuntimeError,
            ) as error:
                status["reason"] = str(error)
                # Keep source unavailability distinct from algorithmic failure.
                # The strict mission pass count remains unchanged.
                if status["stage"] == "source_preparation":
                    availability = status.get("source_availability") or {}
                    states = [r["state"] for r in availability.get("roles", [])]
                    if "provider_unavailable" in states:
                        status["failure_class"] = "provider_unavailable"
                    elif "no_verified_source" in states:
                        status["failure_class"] = "no_verified_source"
                    elif "requires_operator_input" in states:
                        status["failure_class"] = "requires_operator_input"
                    else:
                        status["failure_class"] = (
                            "acquisition_or_validation_failed"
                        )
                if (folder / "http-error.json").exists():
                    status["error_evidence"] = "http-error.json"
                if root and uid:
                    try:
                        client.post(root + "/runs/" + uid + "/cancel")
                    except httpx.HTTPError:
                        pass
            summary["results"].append(status)
            summary["passed"] = sum(r["passed"] for r in summary["results"])
            save(out / "summary.json", summary)
            print(
                f"{i}/{len(cases)} {case['family']} | {case['place']}: {'PASS' if status['passed'] else 'FAIL'} {status.get('reason','')}",
                flush=True,
            )
    print(
        f"OPEN-LANGUAGE MISSION: {summary['passed']}/{len(cases)}; external independent accuracy not certified.",
        flush=True,
    )
    return int(summary["passed"] != len(cases))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--model-id", default="local-saluki")
    p.add_argument("--seed", type=int, default=secrets.randbits(32))
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument(
        "--execution-timeout", type=int, default=1800, choices=range(30, 3601)
    )
    p.add_argument("--followup-rounds", type=int, choices=range(4), default=2)
    p.add_argument("--execute", action="store_true")
    return run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
