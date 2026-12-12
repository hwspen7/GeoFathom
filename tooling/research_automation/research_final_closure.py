"""Close the two outstanding missions against an explicitly revised baseline.

This is a cross-run workflow qualification, never a single-run regression
or a certification of independent scientific accuracy.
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
from copy import deepcopy
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import os
import sys

# A Windows venv created from Conda still uses the base interpreter's
# _ssl extension and OpenSSL libraries. Load them before importing any
# scientific dependency that may load a different OpenSSL build.
_base_dll_handle = None
if os.name == "nt":
    base = Path(sys.base_prefix)
    if (base / "conda-meta").is_dir():
        dll_dir = base / "Library" / "bin"
        if not dll_dir.is_dir():
            raise RuntimeError(
                "Base Conda DLL directory missing: " + str(dll_dir)
            )
        _base_dll_handle = os.add_dll_directory(str(dll_dir))
try:
    import ssl
except ImportError as error:
    raise RuntimeError(
        "Python SSL preflight failed; verify the base interpreter's OpenSSL DLLs and competing GDAL/CUDA paths before any source query."
    ) from error

from orchestration.reproducibility import canonical_hash
from tooling.research_live_replay import require, save, read_cases

OPTICAL = ("optical", "Chiang Mai, Thailand")
LIDAR = ("lidar", "Bellingham, Washington, USA")
RETRIED = {
    ("lidar", "Ann Arbor, Michigan, USA"),
    ("lidar", "Providence, Rhode Island, USA"),
}
PENDING = {OPTICAL, LIDAR}


def read(path):
    return json.loads(path.read_bytes())


def key(case):
    return case["family"], case["place"]


def load_campaign(root):
    manifest = read(root / "manifest.json")
    summary = read(root / "summary.json")
    cases = manifest["cases"]
    results = summary["results"]
    require(
        summary["manifest_sha256"] == canonical_hash(manifest),
        "Manifest digest mismatch: " + str(root),
    )
    require(
        summary["expected"] == len(cases) == len(results),
        "Incomplete campaign: " + str(root),
    )
    require(
        len({key(c) for c in cases}) == len(cases),
        "Duplicate mission identity.",
    )
    require(
        summary["passed"] == sum(r["passed"] is True for r in results),
        "Inconsistent pass count.",
    )
    rows = {}
    for i, (case, status) in enumerate(zip(cases, results), 1):
        require(
            key(case) == key(status),
            "Mission result order or identity differs.",
        )
        folder = root / f"case-{i:03d}"
        evidence = {}
        if status["passed"] is True:
            require(
                status["stage"] == "completed",
                "Pass without completed mission.",
            )
            for name in (
                "report.json",
                "audit.json",
                "review.json",
                "research.zip",
                "synthesis.md",
            ):
                path = folder / name
                require(
                    path.is_file() and path.stat().st_size > 0,
                    "Missing evidence: " + str(path),
                )
                with path.open("rb") as stream:
                    evidence[name] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
            report = read(folder / "report.json")
            audit = read(folder / "audit.json")
            require(
                canonical_hash(
                    {k: v for k, v in report.items() if k != "report_sha256"}
                )
                == report.get("report_sha256"),
                "Scientific report checksum mismatch.",
            )
            require(
                read(folder / "review.json").get("stage") == "reviewed",
                "Missing scientific interpretation.",
            )
            require(
                report.get("complete") is True
                and audit.get("complete") is True
                and audit.get("requirements_bound") is True,
                "Incomplete scientific audit.",
            )
        design = (
            read(folder / "design.json")
            if (folder / "design.json").is_file()
            else {}
        )
        rows[key(case)] = {
            "case": case,
            "status": status,
            "folder": str(folder.resolve()),
            "sha256": evidence,
            "area_sha256": design.get("area_sha256"),
            "area": (design.get("context") or {}).get("area"),
        }
    return rows


def prior(baseline, retry):
    base = load_campaign(baseline)
    extra = load_campaign(retry)
    require(
        len(base) == 25
        and {k for k, v in base.items() if not v["status"]["passed"]}
        == PENDING | RETRIED,
        "Unexpected original 25-case baseline.",
    )
    require(set(extra) == RETRIED, "Unexpected two-case retry.")
    for k, row in extra.items():
        require(
            row["case"] == base[k]["case"] and row["status"]["passed"] is True,
            "Retry is not an exact passed original mission.",
        )
    return base, extra


def replace_date(question, old_start, old_end, start, end):
    # Match the original approved year or exact date interval, not arbitrary
    # numerals, locations, requested tools or other scientific constraints.
    if old_start[:4] == old_end[:4]:
        year = old_start[:4]
        pattern = r"\b" + re.escape(year) + r"\b"
        if len(re.findall(pattern, question)) == 1 and not re.search(
            r"\b" + year + r"-\d{2}-\d{2}\b", question
        ):
            return re.sub(
                pattern,
                start[:4] if start[:4] == end[:4] else start + " to " + end,
                question,
                count=1,
            )
    if (
        old_start != old_end
        and question.count(old_start) == question.count(old_end) == 1
    ):
        return question.replace(old_start, start).replace(old_end, end)
    raise ValueError(
        "Original LiDAR question date cannot be revised unambiguously: "
        + question
    )


def replacement_lidar(args, base, attempts):
    """A new, explicitly reviewed benchmark AOI, not a Bellingham pass."""
    from shapely.geometry import shape, Polygon, mapping
    from pyproj import Geod
    from intelligence.research_public_adapters import discover_lidar
    from tooling.research_mission_blind import POOLS

    require(
        args.campaign is not None,
        "Historical campaign required for replacement disjointness.",
    )
    old = [
        shape(r["report"]["context"]["area"]) for r in read_cases(args.campaign)
    ]
    for row in base.values():
        require(row["area"] is not None, "Missing original reviewed area.")
        old.append(shape(row["area"]))
    original = base[LIDAR]["case"]
    radius = original["radius_m"]
    require(
        isinstance(radius, (int, float)) and 0 < radius <= 250,
        "Invalid original LiDAR radius.",
    )
    # Candidate centers are prospective study designs, not claims of
    # data availability. Prefer the existing registered benchmark pool.
    sites = list(POOLS["lidar"]) + [
        ("Colorado Springs, Colorado, USA", -104.8214, 38.8339),
        ("Boise, Idaho, USA", -116.2023, 43.6150),
        ("Spokane, Washington, USA", -117.4260, 47.6588),
        ("Fort Collins, Colorado, USA", -105.0844, 40.5853),
    ]
    geod = Geod(ellps="WGS84")
    for place, lon, lat in sites:
        if ("lidar", place) in base or any(k[1] == place for k in base):
            continue
        # Exact geodesic-radius polygon frozen before source discovery.
        ring = [geod.fwd(lon, lat, az, radius)[:2] for az in range(0, 360, 5)]
        area = Polygon(ring)
        if not area.is_valid or any(area.intersects(a) for a in old):
            continue
        bbox = list(area.bounds)
        for year in (2020, 2021, 2022, 2023, 2024):
            lo, hi = f"{year}-01-01", f"{year}-12-31"
            print(
                "Replacement LiDAR source preflight:", place, lo, hi, flush=True
            )
            try:
                result = discover_lidar(
                    bbox, date.fromisoformat(lo), date.fromisoformat(hi)
                )
                attempts.append(
                    {
                        "place": place,
                        "bbox": bbox,
                        "start": lo,
                        "end": hi,
                        "result": result,
                    }
                )
            except (ValueError, OSError, RuntimeError) as error:
                attempts.append(
                    {
                        "place": place,
                        "bbox": bbox,
                        "start": lo,
                        "end": hi,
                        "error": str(error),
                    }
                )
                save(args.output / "lidar-source-preflight.json", attempts)
                continue
            save(args.output / "lidar-source-preflight.json", attempts)
            if not result["candidates"]:
                continue
            case = deepcopy(original)
            opts = case["source_options"]
            question = replace_date(
                case["question"], opts["lidar_start"], opts["lidar_end"], lo, hi
            )
            require(
                question.count(original["place"]) == 1,
                "Cannot unambiguously replace the original location.",
            )
            case.update(
                place=place,
                center=[lon, lat],
                radius_m=None,
                context={"area": json.loads(json.dumps(mapping(area)))},
                question=question.replace(original["place"], place, 1),
            )
            opts.update(lidar_start=lo, lidar_end=hi)
            return case
    raise ValueError(
        "No verified disjoint replacement LiDAR candidate in the bounded pool. No pass recorded."
    )


def prepare(args):
    base, extra = prior(args.baseline, args.retry)
    require(not args.output.exists(), "Refusing to overwrite closure evidence.")
    args.output.mkdir(parents=True)
    optical = deepcopy(base[OPTICAL]["case"])
    optical["source_options"]["optical_temporal_composite"] = "first_clear"
    lidar = deepcopy(base[LIDAR]["case"])
    opts = lidar["source_options"]
    old_start, old_end = opts["lidar_start"], opts["lidar_end"]
    preview = read(Path(base[LIDAR]["folder"]) / "source-preview.json")
    bbox = preview["bbox"]
    from intelligence.research_public_adapters import discover_lidar
    # The two alternate windows are reported by the official inventory in
    # the failed mission. They are discovery windows, not observation proof.
    # Keep the original AOI and require a verified candidate before revision.
    windows = [
        (old_start, old_end),
        ("2022-07-23", "2023-02-24"),
        ("2006-05-05", "2006-09-03"),
    ]
    attempts = []
    selected = None
    for lo, hi in ([] if args.replace_lidar else windows):
        print("Bellingham source preflight:", lo, hi, flush=True)
        try:
            result = discover_lidar(
                bbox, date.fromisoformat(lo), date.fromisoformat(hi)
            )
            attempts.append({"start": lo, "end": hi, "result": result})
            save(args.output / "lidar-source-preflight.json", attempts)
            if result["candidates"]:
                selected = (lo, hi)
                break
        except (ValueError, OSError, RuntimeError) as error:
            attempts.append({"start": lo, "end": hi, "error": str(error)})
            save(args.output / "lidar-source-preflight.json", attempts)
    if selected is None:
        require(
            args.replace_lidar,
            "No verified same-area LiDAR candidate. Evidence retained; no mission substituted.",
        )
        lidar = replacement_lidar(args, base, attempts)
    else:
        lo, hi = selected
        if (lo, hi) != (old_start, old_end):
            lidar["question"] = replace_date(
                lidar["question"], old_start, old_end, lo, hi
            )
            opts.update(lidar_start=lo, lidar_end=hi)
    cases = [optical, lidar]
    save(args.output / "manifest.json", {"cases": cases})
    save(
        args.output / "revision.json",
        {
            "original_baseline": str(args.baseline.resolve()),
            "original_retry": str(args.retry.resolve()),
            "operator_approved_scope": "Optical period composite and verified alternative LiDAR dates or explicitly authorized disjoint replacement AOI.",
            "replacement_authorized": args.replace_lidar,
            "original_lidar_failure_retained": True,
            "original_cases": [base[OPTICAL]["case"], base[LIDAR]["case"]],
            "revised_cases": cases,
            "revised_cases_sha256": canonical_hash(cases),
            "prior_completed": 23,
            "status": "prepared_not_qualified",
        },
    )
    print(
        "REVISED MISSION MANIFEST:", args.output / "manifest.json", flush=True
    )


def audit(args):
    base, extra = prior(args.baseline, args.retry)
    revision = read(args.output / "revision.json")
    revised = read(args.output / "manifest.json")["cases"]
    require(
        revision["revised_cases"] == revised
        and revision["revised_cases_sha256"] == canonical_hash(revised),
        "Revised manifest identity differs.",
    )
    final = load_campaign(args.final)
    require(
        len(revised) == 2
        and key(revised[0]) == OPTICAL
        and revised[1]["family"] == "lidar",
        "Unexpected revised mission roles.",
    )
    replacement_key = key(revised[1])
    require(
        replacement_key == LIDAR
        or (
            revision.get("replacement_authorized") is True
            and replacement_key not in base
        ),
        "Unauthorized or duplicate replacement identity.",
    )
    require(
        set(final) == {key(c) for c in revised}
        and all(final[key(c)]["case"] == c for c in revised),
        "Final mission baseline differs.",
    )
    if args.final_retry is not None:
        retry_rows = load_campaign(args.final_retry)
        require(
            set(retry_rows) == {replacement_key},
            "Unexpected final LiDAR retry identity.",
        )
        replacement = retry_rows[replacement_key]
        require(
            final[replacement_key]["status"]["passed"] is False
            and replacement["case"] == final[replacement_key]["case"]
            and replacement["status"]["passed"] is True,
            "Final retry must pass the exact failed revised LiDAR case.",
        )
        final[replacement_key] = replacement
    from shapely.geometry import shape

    if replacement_key != LIDAR:
        replacement = final[replacement_key]
        require(
            replacement["area"] is not None
            and shape(replacement["area"]).equals(
                shape(revised[1]["context"]["area"])
            ),
            "Replacement actual AOI differs from preregistered geometry.",
        )
        require(
            all(
                v["area"] is not None
                and not shape(replacement["area"]).intersects(shape(v["area"]))
                for v in base.values()
            ),
            "Replacement overlaps original campaign.",
        )
    rows = []
    for k, row in base.items():
        current = (
            final[replacement_key]
            if k == LIDAR
            else final.get(k, extra.get(k, row))
        )
        if k != LIDAR or replacement_key == LIDAR:
            require(
                row["area_sha256"]
                and row["area_sha256"] == current["area_sha256"],
                "Actual reviewed AOI changed: " + k[1],
            )
        rows.append(
            {
                "family": k[0],
                "place": current["case"]["place"],
                "original_place": k[1],
                "replacement": k == LIDAR and replacement_key != LIDAR,
                "original_case_sha256": canonical_hash(row["case"]),
                "accepted_case_sha256": canonical_hash(current["case"]),
                "revised": row["case"] != current["case"],
                "passed": current["status"]["passed"] is True,
                "area_sha256": current["area_sha256"],
                "evidence": current["folder"],
                "sha256": current["sha256"],
            }
        )
    passed = sum(row["passed"] for row in rows)
    save(
        args.output / "closure-summary.json",
        {
            "expected": 25,
            "passed": passed,
            "results": rows,
            "qualification": "Cross-run revised-baseline mission workflow; not one run, not unchanged original baseline, and not independent scientific accuracy.",
        },
    )
    require(passed == 25, f"Revised baseline incomplete: {passed}/25.")
    print("REVISED BASELINE CROSS-RUN QUALIFICATION: 25/25 PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "audit"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--retry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final", type=Path)
    parser.add_argument(
        "--final-retry",
        type=Path,
        help="Exact successful retry of the failed revised LiDAR case.",
    )
    parser.add_argument("--campaign", type=Path)
    parser.add_argument(
        "--replace-lidar",
        action="store_true",
        help="Explicitly authorize a disjoint replacement for the blocked original LiDAR mission.",
    )
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    else:
        require(args.final is not None, "Final campaign path required.")
        audit(args)


if __name__ == "__main__":
    main()
