"""Explicitly execute a live local-LLM, actual DEM and illustrated report benchmark."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import zipfile

import httpx

KINDS = {
    "elevation_map",
    "slope_map",
    "elevation_distribution",
    "slope_distribution",
    "aspect_rose",
    "multiscale_comparison",
}
TOOLS = {
    "measure",
    "terrain_summary",
    "terrain_morphology",
    "terrain_sensitivity",
    "terrain_multiscale",
}
BBOX = [-83.01, 39.99, -83.00, 40.00]
QUESTION = """Conduct a scientific study of the approved real DEM and AOI.
Measure geodesic area and perimeter; calculate elevation statistics, native
slope, circular aspect, ruggedness and topographic position. Compare Horn and
Zevenbergen-Thorne and evaluate neighborhood radii 1, 2 and 4 cells.
Plan exactly six figures: georeferenced elevation map, slope map, elevation
histogram, slope histogram, aspect rose diagram and multiscale comparison.
Export a scientific Markdown report with real figures, methods, discussion,
limitations and verifiable evidence. Never invent measurements or figures."""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model-id", default="local-saluki")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true", required=True)
    args = p.parse_args()
    from dotenv import dotenv_values

    token = os.getenv("GEOFATHOM_MODEL_ADMIN_TOKEN") or dotenv_values(
        ".env"
    ).get("GEOFATHOM_MODEL_ADMIN_TOKEN")
    require(token, "Configure a local Research Agent operator token first.")
    args.output.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (args.output / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )

    def call(client, method, path, **kw):
        response = client.request(method, path, **kw)
        if response.is_error:
            raise RuntimeError(
                f"{method} {path}: {response.status_code} {response.text[:600]}"
            )
        return response

    with httpx.Client(
        base_url=args.url,
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=httpx.Timeout(1900, connect=10),
        follow_redirects=False,
    ) as client:
        probe = call(
            client, "POST", "/models/probe", json={"model_id": args.model_id}
        ).json()
        require(
            probe["status"] == "ready" and probe["live_call"] is True,
            "Live model probe failed.",
        )
        save("probe.json", probe)
        project = call(
            client,
            "POST",
            "/projects",
            json={"name": "Illustrated research live acceptance"},
        ).json()["id"]
        root = f"/projects/{project}/research"
        print("Acquiring actual USGS 3DEP DEM", flush=True)
        source = call(
            client,
            "POST",
            "/imagery/dem/fetch",
            json={"bbox": BBOX, "resolution_m": 10},
        ).json()
        save("source.json", source)
        require(source["valid_coverage_pct"] >= 95, "DEM coverage below 95%.")
        x0, y0, x1, y1 = BBOX
        context = {
            "area": {
                "type": "Polygon",
                "coordinates": [
                    [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
                ],
            },
            "dem_id": source["asset"]["id"],
            "dem_meters_confirmed": True,
            "memory_mb": 128,
        }
        print("Requesting real language-model plan", flush=True)
        proposal = call(
            client,
            "POST",
            root + "/plan",
            json={
                "question": QUESTION,
                "context": context,
                "model_id": args.model_id,
            },
        ).json()
        save("plan.json", proposal)
        plan = proposal["plan"]
        require(
            proposal["planner"]["mode"] == "language_model"
            and proposal["planner"]["model_id"] == args.model_id,
            "Not a live language-model plan.",
        )
        require(
            proposal["status"] == "requires_approval", "Invalid proposal state."
        )
        require(
            {s["tool"] for s in plan["steps"]} == TOOLS,
            "Required scientific tools omitted or unrelated tools added.",
        )
        require(
            len(plan.get("figures", [])) == 6
            and {f["kind"] for f in plan["figures"]} == KINDS,
            "Exactly six registered figures required.",
        )
        require(
            any(
                s["tool"] == "terrain_multiscale"
                and s["params"]["radii"] == [1, 2, 4]
                for s in plan["steps"]
            ),
            "Wrong scale sequence.",
        )
        require(
            all(s.get("when") is None for s in plan["steps"])
            and not plan.get("optimization")
            and not plan.get("holdout"),
            "Unexpected conditional or adaptive work.",
        )
        print(
            "Approving bounded plan and executing actual algorithms", flush=True
        )
        run = call(
            client,
            "POST",
            root + "/runs",
            json={
                "question": QUESTION,
                "context": context,
                "plan": plan,
                "plan_sha256": proposal["plan_sha256"],
                "autonomous": False,
            },
        ).json()
        path = root + "/runs/" + run["id"]
        deadline = time.monotonic() + 600
        while run["status"] not in ("completed", "failed", "cancelled"):
            require(
                time.monotonic() < deadline, "Scientific execution timeout."
            )
            run = call(client, "POST", path + "/advance").json()
            if run["status"] != "completed":
                time.sleep(1)
        save("run.json", run)
        require(run["status"] == "completed", "Scientific execution failed.")
        report = call(client, "GET", path + "/report").json()
        from orchestration.reproducibility import canonical_hash

        require(
            report["complete"]
            and report["plan_sha256"] == proposal["plan_sha256"]
            and canonical_hash(
                {k: v for k, v in report.items() if k != "report_sha256"}
            )
            == report["report_sha256"],
            "Report identity failed.",
        )
        require(
            all(
                s["status"] == "completed"
                and s["verification"] == "contract_and_input_identity_checked"
                for s in report["sections"]
            ),
            "Unverified science step.",
        )
        print(
            "Rendering figures and downloading complete report package",
            flush=True,
        )
        data = call(client, "GET", path + "/report?format=zip").content
        (args.output / "research.zip").write_bytes(data)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            manifest = json.loads(z.read("manifest.json"))
            require(
                set(manifest) == set(z.namelist()) - {"manifest.json"},
                "Unexpected archive members.",
            )
            for name, digest in manifest.items():
                require(
                    hashlib.sha256(z.read(name)).hexdigest() == digest,
                    "File digest mismatch: " + name,
                )
                member = Path(name)
                require(
                    not member.is_absolute()
                    and ".." not in member.parts
                    and "\\" not in name,
                    "Unsafe archive path.",
                )
            receipts = json.loads(z.read("figures/receipts.json"))
            require(
                len(receipts) == 6 and {x["kind"] for x in receipts} == KINDS,
                "Missing scientific figures.",
            )
            md = z.read("report.md").decode("utf-8")
            sections = {s["step"]: s for s in report["sections"]}
            for receipt in receipts:
                png, svg = receipt["png"], receipt["svg"]
                require(
                    f"]({png})" in md
                    and z.read(png).startswith(b"\x89PNG\r\n\x1a\n")
                    and b"<svg" in z.read(svg),
                    "Missing rendered figure or Markdown link.",
                )
                require(
                    receipt["source_output_sha256"]
                    == sections[receipt["source_step"]]["output_sha256"],
                    "Unbound figure source.",
                )
            for title in (
                "Abstract",
                "Methodology",
                "Results",
                "Scientific figures",
                "Discussion",
                "Limitations",
                "Conclusion",
            ):
                require(
                    re.search(r"^## " + title + r"$", md, re.M),
                    "Missing report section: " + title,
                )
            by_kind = {r["kind"]: r["data"] for r in receipts}
            for quantity in ("elevation", "slope"):
                require(
                    sum(by_kind[quantity + "_distribution"]["counts"])
                    == by_kind[quantity + "_map"]["valid_pixels"],
                    "Histogram support mismatch.",
                )
            z.extractall(args.output / "report")
        save(
            "acceptance.json",
            {
                "passed": True,
                "project_id": project,
                "run_id": run["id"],
                "report_sha256": report["report_sha256"],
                "figure_count": 6,
                "model": proposal["planner"],
                "scope": "Live planning, real DEM execution and verified illustrated export; not independent field accuracy.",
            },
        )
        print(
            f"PASS: six PNG/SVG figures and illustrated report: {args.output/'report'/'report.md'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
