"""Review, prepare and execute all registered experts from a local runtime manifest.

No automatic package installation, downloads, remote code execution or
authorization. Capture actions use one isolated conda environment per expert.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from geospatial_vision.building_experts import EXPERTS
from geospatial_vision.building_study_cache import read_sealed
from imagery.store import file_sha256


def status(workspace):
    rows = {}
    for model, spec in EXPERTS.items():
        directory = workspace / model
        row = {
            "mode": spec["mode"],
            "weights_status": spec.get("weights_status", "review_required"),
            "role": spec["role"],
            "prepared": False,
            "completed": False,
            "tiles": 0,
            "predicted": 0,
        }
        if (directory / "inputs.json").is_file():
            m = read_sealed(directory / "inputs.json")
            row.update(prepared=True, tiles=len(m["tiles"]))
            row["predicted"] = sum(
                (
                    directory / "predictions" / ("%06d.json" % t["tile_id"])
                ).is_file()
                for t in m["tiles"]
            )
            if (directory / "completed.json").is_file():
                c = read_sealed(directory / "completed.json")
                row["completed"] = (
                    c["input"] == m["sha256"]
                    and c["tiles"] == row["tiles"] == row["predicted"]
                )
        rows[model] = row
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("status", "prepare", "capture", "score", "template", "route"),
    )
    p.add_argument(
        "--workspace", type=Path, default=ROOT / "data/building-experts"
    )
    p.add_argument("--plan", type=Path)
    p.add_argument("--baseline-report", type=Path)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--suite", action="store_true")
    p.add_argument("--authorized", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--models", nargs="+", choices=tuple(EXPERTS))
    p.add_argument("--image", type=Path)
    p.add_argument("--off-nadir", action="store_true")
    p.add_argument("--max-experts", type=int, default=4)
    a = p.parse_args()
    a.workspace = a.workspace.resolve()
    rows = status(a.workspace)
    if a.action == "status":
        print(json.dumps(rows, indent=2))
        return
    if a.action == "template":
        print(
            json.dumps(
                {
                    k: {
                        "environment": "",
                        "upstream": "",
                        "revision": "",
                        "checkpoint": "",
                        "checkpoint_sha256": "",
                        "auxiliary": {},
                        "predictions": "",
                        "proposals_workspace": "",
                        "device": "cuda",
                    }
                    for k in EXPERTS
                },
                indent=2,
            )
        )
        return
    if a.action == "route":
        if a.image is None or a.models is None:
            p.error(
                "Route requires source image and explicit independently reviewed expert set"
            )
        import rasterio
        from tooling.building_urban_audit import ground_sampling
        from geospatial_vision.building_expert_quality import route

        with rasterio.open(a.image) as src:
            gsd = ground_sampling(src)
        if None in gsd:
            raise ValueError("Known source GSD required")
        print(
            json.dumps(
                route(
                    EXPERTS,
                    set(a.models),
                    gsd,
                    off_nadir=a.off_nadir,
                    max_experts=a.max_experts,
                ),
                indent=2,
            )
        )
        return
    selected = a.models or list(EXPERTS)
    common = ["--workspace", str(a.workspace)]
    if a.plan:
        common += ["--plan", str(a.plan.resolve())]
    if a.suite:
        common += ["--suite"]
    if a.baseline_report:
        common += ["--baseline-report", str(a.baseline_report.resolve())]
    script = str(ROOT / "tooling/building_extraction/building_expert_study.py")
    failures = {}
    if a.action == "score":
        if not a.plan or not a.baseline_report:
            p.error("Explicit plan and historical baseline required")
        if any(not rows[k]["completed"] for k in selected):
            raise ValueError(
                "Requested expert set incomplete; use explicit --models to score a completed subset"
            )
        subprocess.run(
            [sys.executable, script, "score", *common, "--models", *selected],
            cwd=ROOT,
            check=True,
        )
        return
    runtime = {}
    if a.action == "capture":
        if not a.authorized or a.runtime is None:
            p.error(
                "Capture requires reviewed local runtime manifest and --authorized"
            )
        runtime = json.loads(a.runtime.read_text(encoding="utf-8-sig"))
    for k in selected:
        if a.action == "prepare":
            if rows[k]["prepared"]:
                continue
            if k == "mrpolybuild" and a.suite:
                failures[k] = (
                    "Requires separate original medium-resolution dataset, not the high-resolution suite"
                )
                continue
            cmd = [sys.executable, script, "prepare", *common, "--model", k]
        else:
            if rows[k]["completed"]:
                continue
            cfg = runtime.get(k, {})
            if not rows[k]["prepared"] or not all(
                cfg.get(f)
                for f in ("environment", "checkpoint", "checkpoint_sha256")
            ):
                failures[k] = (
                    "Missing prepared tiles or reviewed runtime/weight files"
                )
                continue
            checkpoint = Path(cfg["checkpoint"]).resolve()
            if (
                not checkpoint.is_file()
                or file_sha256(checkpoint) != cfg["checkpoint_sha256"]
            ):
                failures[k] = "Checkpoint missing or hash differs"
                continue
            cmd = [
                "conda",
                "run",
                "--no-capture-output",
                "-n",
                cfg["environment"],
                "python",
                script,
                "capture",
                *common,
                "--model",
                k,
                "--checkpoint",
                str(checkpoint),
                "--checkpoint-sha256",
                cfg["checkpoint_sha256"],
                "--device",
                cfg.get("device", "cuda"),
                "--authorized",
            ]
            for field, flag in (
                ("upstream", "--upstream"),
                ("revision", "--upstream-revision"),
                ("predictions", "--predictions"),
                ("proposals_workspace", "--proposals-workspace"),
            ):
                if cfg.get(field):
                    cmd += [flag, str(cfg[field])]
            if cfg.get("auxiliary"):
                cmd += [
                    "--auxiliary",
                    *[n + "=" + v for n, v in cfg["auxiliary"].items()],
                ]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
        proc = subprocess.run(cmd, cwd=ROOT, check=False)
        if proc.returncode:
            failures[k] = "Exit code " + str(proc.returncode)
    print(
        json.dumps(
            {
                "status": status(a.workspace),
                "blocked": failures,
                "qualified": False,
            },
            indent=2,
        )
    )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
