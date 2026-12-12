"""One-command urban96 development and matched-extent large-scene stress study.

All standard inference uses the existing bounded <=2048 interface.
Large-scene stress runs use disk-backed native streaming (UniBuild and
Pix2Poly, no SAM accuracy claim). No independent test split is evaluated.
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
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import rasterio
from rasterio.transform import Affine

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, load_dataset
from geospatial_vision.building_study_cache import sealed, read_sealed
from tooling.building_urban96_sources import SITES, LARGE_SCENES
from tooling.building_urban20_data import (
    prepare,
    screening,
    source_metadata,
    window_for,
    nonoverlap,
    download_image,
    write,
)
from tooling.building_multiregion import MODELS, reference_identity, find_weights, conda_command
from tooling.building_urban20_study import verify_data
from tooling.building_urban96_large_eval import evaluate as evaluate_large
from tooling.building_external_study import read_bundle

COUNTS = {
    "residential": 12,
    "dense": 12,
    "commercial": 12,
    "industrial": 12,
    "campus": 8,
    "hospital": 8,
    "traditional": 8,
    "transport": 8,
    "sports": 6,
    "shadow": 6,
    "background": 4,
}


def screen(receipts):
    r = screening(receipts)
    bins = r["complete_area_bins"]
    regions = r["complete_core_by_region"]
    # Planning targets remain explicit. Never downgrade them after seeing
    # model predictions. An insufficient inventory is a blocker, not a pass.
    checks = {
        "exact_96_scenes": len(receipts) == 96,
        "all_eleven_scene_intentions": r["intended_scene_counts"] == COUNTS,
        "at_least_8_regions": len(regions) >= 8,
        "at_least_50_core_per_region": all(n >= 50 for n in regions.values()),
        "at_least_10000_complete_core": sum(regions.values()) >= 10000,
        "at_least_1000_complete_ge500": sum(
            bins[k] for k in ("500_2000", "2000_10000", "over10000")
        )
        >= 1000,
        "at_least_300_complete_ge2000": bins["2000_10000"] + bins["over10000"]
        >= 300,
        "at_least_80_complete_ge10000": bins["over10000"] >= 80,
        "at_least_200_core_courtyards": r["complete_core_courtyard_buildings"]
        >= 200,
        "background_reference_empty": any(
            x["window"]["intended_scene"] == "background"
            and x["stats"]["reference_ids"] == 0
            and x["stats"]["known_pixels"] >= 0.95 * x["window"]["size"] ** 2
            for x in receipts
        ),
    }
    return {
        **r,
        "checks": checks,
        "coverage_screen_passed": all(checks.values()),
    }


def large_window(w, side, metadata):
    factor = side // w["size"]
    if (
        factor not in (2, 4)
        or side not in (4096, 8192)
        or w["size"] * factor != side
    ):
        raise ValueError("Unsupported matched extent stress scene.")
    lod = w["lod"] + (1 if factor == 2 else 2)
    res = metadata["resolutions"][str(lod)]
    t = Affine(*w["transform"])
    if abs(t.a / res - factor) > 1e-8:
        raise ValueError("Source LOD is not an exact power-of-two grid.")
    new = {
        **w,
        "lod": lod,
        "size": side,
        "tile_row": w["tile_row"] * factor,
        "tile_col": w["tile_col"] * factor,
        "tiles_per_side": side // 256,
        "transform": list(t * Affine.scale(1 / factor))[:6],
    }
    if (
        max(
            abs(a - b)
            for a, b in zip(
                w["bounds"],
                rasterio.transform.array_bounds(
                    side, side, Affine(*new["transform"])
                ),
            )
        )
        > 1e-6
    ):
        raise ValueError("Matched extent changed.")
    return new


def workload(windows):
    def count(size, tile, stride):
        return (max(0, (size - tile + stride - 1) // stride) + 1) ** 2

    return {
        "scenes": len(windows),
        "pixels": sum(w["size"] ** 2 for w in windows),
        "image_tiles": sum(w["tiles_per_side"] ** 2 for w in windows),
        "pix224_windows": sum(count(w["size"], 224, 168) for w in windows),
        "uni512_windows": sum(count(w["size"], 512, 384) for w in windows),
    }


def plan96(a):
    metadata = source_metadata()
    windows = [window_for(s, metadata) for s in SITES]
    nonoverlap(windows)
    large = [
        large_window(w, LARGE_SCENES[w["id"]], metadata)
        for w in windows
        if w["id"] in LARGE_SCENES
    ]
    result = {
        "standard": workload(windows),
        "large": workload(large),
        "regions": dict(Counter(w["region"] for w in windows)),
        "scene_intentions": dict(Counter(w["intended_scene"] for w in windows)),
        "qualification": "planning_only",
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def run_large(
    a,
    *,
    large_scenes=LARGE_SCENES,
    core_area_m2=20,
    development_admission=False,
):
    ds, cov = verify_data(
        SimpleNamespace(
            dataset=a.dataset / "dataset.json",
            development_admission=development_admission,
        )
    )
    admission = None
    if development_admission:
        from tooling.building_urban48_admission import development_admission as admit

        admission = admit(cov)
    plan = read_sealed(a.dataset / "plan.json")
    metadata = plan["sources"]
    if ds["definition"]["provenance"]["core_area_m2"] != core_area_m2:
        raise ValueError("Large-scene core threshold differs.")
    large = [
        large_window(w, large_scenes[w["id"]], metadata)
        for w in plan["windows"]
        if w["id"] in large_scenes
    ]
    root = a.results / "large-stream"
    root.mkdir(parents=True, exist_ok=True)
    identity = sealed(
        {
            "dataset_fingerprint": ds["fingerprint"],
            "coverage_sha256": cov["sha256"],
            "windows": large,
            "core_area_m2": core_area_m2,
            "development_admission": admission,
            "models": {
                n: reference_identity(a.study, n)[0]
                for n in ("unibuild", "pix2poly")
            },
            "code_sha256": canonical_sha(
                {
                    str(p.relative_to(ROOT)).replace("\\", "/"): file_sha256(p)
                    for p in [
                        Path(__file__),
                        ROOT / "tooling/building_extraction/building_stream.py",
                        ROOT
                        / "tooling/building_extraction/building_urban20_data.py",
                        ROOT
                        / "tooling/building_extraction/building_urban96_large_eval.py",
                        *sorted((ROOT / "vision").glob("building_stream*.py")),
                    ]
                }
            ),
        }
    )
    path = root / "plan.json"
    if path.exists():
        if read_sealed(path) != identity:
            raise ValueError(
                "Large-scene plan changed; choose a fresh result path."
            )
    else:
        write(path, identity)
    if (root / "report.json").exists():
        report = read_sealed(root / "report.json")
        if report["plan_sha256"] != identity["sha256"]:
            raise ValueError("Large-scene report identity differs.")
        # Do not skip artifact verification on completed resume.
    cache = root / "tiles"
    cache.mkdir(exist_ok=True)
    receipts = []
    for w in large:
        dest = root / w["id"]
        dest.mkdir(exist_ok=True)
        src = dest / "source"
        if not src.exists():
            if source_metadata() != metadata:
                raise ValueError(
                    "Source metadata changed; cannot extend frozen extent."
                )
            print("Acquire matched large scene " + w["id"], flush=True)
            with TemporaryDirectory(prefix=".source-", dir=dest) as temp:
                stage = Path(temp) / "result"
                stage.mkdir()
                rgb, valid, hashes = download_image(w, cache)
                with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                    with rasterio.open(
                        stage / "image.tif",
                        "w",
                        driver="GTiff",
                        width=w["size"],
                        height=w["size"],
                        count=3,
                        dtype="uint8",
                        crs="EPSG:3857",
                        transform=Affine(*w["transform"]),
                        compress="deflate",
                        tiled=True,
                        blockxsize=256,
                        blockysize=256,
                    ) as out:
                        out.write(rgb.transpose(2, 0, 1))
                        out.write_mask(valid.astype("uint8") * 255)
                r = sealed(
                    {
                        "plan_sha256": identity["sha256"],
                        "window": w,
                        "tile_hashes": hashes,
                        "image_sha256": file_sha256(stage / "image.tif"),
                    }
                )
                write(stage / "receipt.json", r)
                stage.replace(src)
                del rgb, valid
        r = read_sealed(src / "receipt.json")
        if (
            r["plan_sha256"] != identity["sha256"]
            or r["window"] != w
            or file_sha256(src / "image.tif") != r["image_sha256"]
        ):
            raise ValueError("Large-scene source identity differs.")
        result = {}
        for name, mode in (("unibuild", "fast"), ("pix2poly", "precision")):
            target = dest / name
            model = identity["models"][name]
            if not target.exists():
                ckpt = find_weights(a.data, model["checkpoint_sha256"])
                _, upstream, environment = MODELS[name]
                cmd = [
                    str(
                        ROOT / "tooling/building_extraction/building_stream.py"
                    ),
                    "--source",
                    str(src / "image.tif"),
                    "--upstream",
                    str(a.data / "upstream" / upstream),
                    "--checkpoint",
                    str(ckpt),
                    "--output",
                    str(target),
                    "--mode",
                    mode,
                    "--authorized",
                ]
                if name == "pix2poly":
                    cmd.append("--vectors")
                subprocess.run(
                    conda_command(environment, cmd), cwd=ROOT, check=True
                )
            m = read_sealed(target / "manifest.json")
            if (
                m["model"] != model
                or m["source_sha256"] != r["image_sha256"]
                or m["shape"] != [w["size"]] * 2
                or any(
                    file_sha256(target / k) != v
                    for k, v in m["artifacts"].items()
                )
            ):
                raise ValueError("Large-scene prediction artifact differs.")
            result[name] = {
                "manifest_sha256": m["sha256"],
                "seconds": m["seconds"],
                "mosaic": m["mosaic"],
                "geometry": m["geometry"],
            }
        ref_path = a.dataset / "sites" / w["id"] / "features.geojson"
        accuracy_identity = {
            "source_sha256": r["image_sha256"],
            "reference_sha256": file_sha256(ref_path),
            "model_receipts": {
                n: m["manifest_sha256"] for n, m in result.items()
            },
            "plan_sha256": identity["sha256"],
        }
        accuracy_path = dest / "accuracy.json"
        if accuracy_path.exists():
            accuracy = read_sealed(accuracy_path)
            if accuracy["identity"] != accuracy_identity:
                raise ValueError("Large-scene accuracy inputs differ.")
        else:
            print("Bandwise large-scene scoring " + w["id"], flush=True)
            metrics = evaluate_large(
                src / "image.tif",
                dest / "unibuild" / "probability.tif",
                dest / "pix2poly" / "instances.tif",
                json.loads(ref_path.read_text(encoding="utf-8")),
                core_area_m2=core_area_m2,
            )
            accuracy = sealed(
                {"identity": accuracy_identity, "metrics": metrics}
            )
            with TemporaryDirectory(prefix=".score-", dir=dest) as temp:
                stage = Path(temp) / "accuracy.json"
                write(stage, accuracy)
                stage.replace(accuracy_path)
        receipts.append(
            {
                "scene": w["id"],
                "size": w["size"],
                "source_receipt": r["sha256"],
                "models": result,
                "accuracy_sha256": accuracy["sha256"],
                "accuracy": accuracy["metrics"],
            }
        )
    report = sealed(
        {
            "plan_sha256": identity["sha256"],
            "scenes": receipts,
            "qualification": "operator_local_streaming_only",
            "core_area_m2": core_area_m2,
            "test_evaluated": False,
            "development_admission": admission,
            "limits": [
                "Separate from standard urban accuracy evaluation.",
                "UniBuild semantic and Pix2Poly global instances only; no large-scene SAM or fused accuracy claims.",
                "Bandwise evaluation uses the same frozen public reference polygons, not independent surveyed truth.",
            ],
        }
    )
    if (root / "report.json").exists():
        if read_sealed(root / "report.json") != report:
            raise ValueError("Completed large-scene report differs.")
    else:
        write(root / "report.json", report)
    print(
        json.dumps(
            {
                "large_report": str(root / "report.json"),
                "scenes": len(receipts),
            },
            indent=2,
        )
    )


def run(a):
    if a.action == "plan":
        plan96(a)
        return
    if not a.authorized:
        raise ValueError(
            "Review MassGIS and model weight permissions before --authorized."
        )
    if a.action in ("prepare", "all"):
        # Avoid downloading thousands of tiles when disk space is clearly
        # inadequate. This is a conservative minimum, not a maximum bound.
        a.dataset.parent.mkdir(parents=True, exist_ok=True)
        a.results.parent.mkdir(parents=True, exist_ok=True)
        if (
            not a.dataset.exists()
            and min(
                shutil.disk_usage(a.dataset.parent).free,
                shutil.disk_usage(a.results.parent).free,
            )
            < 30 * 1024**3
        ):
            raise ValueError(
                "Keep at least 30 GiB free for the urban96 workflow."
            )
        spec = {
            "name": "massgis-urban96-v1",
            "core_area_m2": 20,
            "source_code_sha256": file_sha256(
                ROOT / "tooling/building_extraction/building_urban96_sources.py"
            ),
            "coverage_code_sha256": file_sha256(Path(__file__)),
            "large_scene_sizes": LARGE_SCENES,
        }
        prepare(
            SimpleNamespace(
                development=a.development, output=a.dataset, authorized=True
            ),
            sites_spec=SITES,
            screen=screen,
            extra_plan=spec,
        )
    if a.action in ("study", "all"):
        ds, cov = verify_data(
            SimpleNamespace(dataset=a.dataset / "dataset.json")
        )
        report = a.results / "urban20-study" / "report.json"
        if report.exists():
            r = read_sealed(report)
            p = read_sealed(report.parent / "plan.json")
            if (
                r["plan_sha256"] != p["sha256"]
                or p["dataset_fingerprint"] != ds["fingerprint"]
                or r["coverage_sha256"] != cov["sha256"]
            ):
                raise ValueError("Completed urban96 study differs.")
            for n in MODELS:
                _, m, reader = read_bundle(a.results / n, ds, lazy=True)
                if p["bundles"][n] != m["sha256"]:
                    raise ValueError(
                        "Completed urban96 prediction bundle differs."
                    )
                reader.verify_all()
            for name, digest in r["sample_receipts"].items():
                if (
                    read_sealed(report.parent / "samples" / name)["sha256"]
                    != digest
                ):
                    raise ValueError(
                        "Completed urban96 sample receipt differs."
                    )
        else:
            subprocess.run(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "tooling/building_extraction/building_urban20_study.py"
                    ),
                    "all",
                    "--dataset",
                    str(a.dataset / "dataset.json"),
                    "--results",
                    str(a.results),
                    "--study",
                    str(a.study),
                    "--data",
                    str(a.data),
                    "--authorized",
                ],
                cwd=ROOT,
                check=True,
            )
    if a.action in ("large", "all"):
        run_large(a)
    if a.action == "all":
        print("URBAN96 WORKFLOW COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "prepare", "study", "large", "all")
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/building-urban96-development",
    )
    p.add_argument(
        "--results", type=Path, default=ROOT / "data/building-urban96-results"
    )
    p.add_argument(
        "--development",
        type=Path,
        default=ROOT / "data/building-multiregion-development/dataset.json",
    )
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    for k in ("dataset", "results", "development", "study", "data"):
        setattr(a, k, getattr(a, k).resolve())
    run(a)
