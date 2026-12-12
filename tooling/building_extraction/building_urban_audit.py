"""Audit building-density strata and reuse all existing validation receipts.

Reference density is not an urban land-use label. No prediction determines
stratum membership. No new inference, test evaluation, or model promotion.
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
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from pyproj import Transformer, Geod

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geospatial_vision.building_dataset import canonical_sha, load_dataset
from geospatial_vision.building_study import aggregate, balanced_validation_score
from geospatial_vision.building_study_cache import read_sealed, load_sample
from imagery.store import file_sha256

STRATA = ("no_reference_buildings", "trace", "sparse", "moderate", "dense")
SUBSETS = (*STRATA, "all_positive", "reference_coverage_ge_5pct", "all")


def density_stratum(foreground, known):
    if not 0 <= foreground <= known or known <= 0:
        raise ValueError("Invalid reference coverage.")
    if foreground == 0:
        return STRATA[0]
    fraction = foreground / known
    return (
        STRATA[1]
        if fraction < 0.01
        else STRATA[2]
        if fraction < 0.05
        else STRATA[3]
        if fraction < 0.2
        else STRATA[4]
    )


def ground_sampling(ds):
    """Local approximate pixel edge lengths in metres, not a nominal CRS unit."""
    if not ds.crs or ds.transform.is_identity:
        return None, None
    x, y = ds.width / 2, ds.height / 2
    tr = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(
        *zip(*(ds.transform * p for p in ((x, y), (x + 1, y), (x, y + 1)))),
        errcheck=True,
    )
    geod = Geod(ellps="WGS84")
    _, _, dx = geod.inv(lon[0], lat[0], lon[1], lat[1])
    _, _, dy = geod.inv(lon[0], lat[0], lon[2], lat[2])
    if not np.isfinite([dx, dy]).all() or min(dx, dy) <= 0:
        raise ValueError("Invalid ground sampling distance.")
    return float(dx), float(dy)


def inspect(row):
    with (
        rasterio.open(row["paths"]["image"]) as src,
        rasterio.open(row["paths"]["labels"]) as labels,
    ):
        image_valid = (src.read_masks() > 0).all(0)
        observed = labels.read_masks(1) > 0
        eligible = image_valid & observed
        positive = eligible & (labels.read(1) == 1)
        known = int(eligible.sum())
        foreground = int(positive.sum())
        dx, dy = ground_sampling(src)
        result = {
            "sample_id": row["id"],
            "region": row["region"],
            "group": row["group"],
            "scene_id": row.get("scene_id", ""),
            "image": row["image"],
            "width": src.width,
            "height": src.height,
            "known_pixels": known,
            "unknown_pixels": int(eligible.size - known),
            "image_invalid_pixels": int((~image_valid).sum()),
            "foreground_pixels": foreground,
            "foreground_fraction": foreground / known if known else None,
            "stratum": density_stratum(foreground, known),
            "gsd_x_m": dx,
            "gsd_y_m": dy,
            "review_status": "unreviewed",
        }
    if "instances" in row["paths"]:
        with rasterio.open(row["paths"]["instances"]) as ds:
            ids = ds.read(1)[positive]
        _, counts = np.unique(ids, return_counts=True)
        result.update(
            reference_ids=len(counts),
            reference_ids_lt64=int((counts < 64).sum()),
            reference_ids_64_255=int(((counts >= 64) & (counts < 256)).sum()),
            reference_ids_ge256=int((counts >= 256).sum()),
        )
    return result


def subset_ids(rows):
    result = {name: set() for name in SUBSETS}
    for row in rows:
        key = row["sample_id"]
        s = row["stratum"]
        result[s].add(key)
        result["all"].add(key)
        if s != STRATA[0]:
            result["all_positive"].add(key)
        if s in STRATA[3:]:
            result["reference_coverage_ge_5pct"].add(key)
    return result


def metrics(records):
    if not records:
        return None
    a = aggregate(records)
    c = a["classes"][1]
    o = a["objects_50"]
    q = a["objects_75"]
    cm = a["confusion_matrix"]
    bg = int(cm[0][0] + cm[0][1])
    fp = int(cm[0][1])
    ref = o["true_positive"] + o["false_negative"]
    result = {
        "samples": len(records),
        "regions": len({r["region"] for r in records}),
        "groups": len({r["group"] for r in records}),
        "known_pixels": a["valid_pixels"],
        "foreground_pixels": c["support"],
        "reference_objects": ref,
        "pixel_f1": c["f1"] if c["support"] else None,
        "pixel_iou": c["iou"] if c["support"] else None,
        "object50": o["f1"] if ref else None,
        "object75": q["f1"] if ref else None,
        "object50_recall": o["recall"] if ref else None,
        "instance_boundary_f1": a["instance_boundary_f1"] if ref else None,
        "background_false_positive_pixels": fp,
        "background_false_positive_rate": fp / bg if bg else None,
        "unmatched_prediction_objects50": o["false_positive"],
        "unmatched_objects_per_chip": o["false_positive"] / len(records),
        "size_breakdown": o.get("size_breakdown"),
    }
    # Background-only regions do not receive an arbitrary zero building F1.
    positive_regions = {
        r["region"]
        for r in records
        if r["metrics"]["classes"][1]["support"] > 0
    }
    defined = [r for r in records if r["region"] in positive_regions]
    result["balanced"] = balanced_validation_score(defined) if defined else None
    return result


def contact_sheets(rows, lookup, destination):
    from PIL import Image, ImageDraw

    destination.mkdir()
    for start in range(0, len(rows), 24):
        batch = rows[start : start + 24]
        canvas = Image.new("RGB", (4 * 256, 6 * 292), "white")
        draw = ImageDraw.Draw(canvas)
        for i, item in enumerate(batch):
            row = lookup[item["sample_id"]]
            x = (i % 4) * 256
            y = (i // 4) * 292
            with rasterio.open(row["paths"]["image"]) as src:
                rgb = src.read([1, 2, 3], masked=True)
            data = np.moveaxis(rgb.filled(0), 0, -1).astype(np.uint8)
            image = Image.fromarray(data)
            image.thumbnail((250, 250))
            canvas.paste(image, (x + 3, y + 3))
            draw.text((x + 3, y + 255), item["sample_id"][:36], fill="black")
            draw.text(
                (x + 3, y + 267),
                f"{item['region']} | {item['foreground_fraction']:.1%} ref",
                fill="black",
            )
            draw.text((x + 3, y + 279), item["stratum"], fill="black")
        canvas.save(destination / f"review-{start//24+1:02d}.jpg", quality=90)


def run(dataset_path, comparison, output, *, sheets=False):
    dataset = load_dataset(dataset_path)
    comparison = Path(comparison).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a fresh audit directory.")
    report_path = comparison / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    selection = read_sealed(comparison / "selection.json")
    if (
        report["selection"] != selection
        or selection["dataset_fingerprint"] != dataset["fingerprint"]
        or report["qualification"] != "validation_only"
        or report["test_evaluated"] is not False
        or selection["test_used_for_selection"] is not False
    ):
        raise ValueError("Comparison does not match this validation dataset.")
    work = comparison.with_name(comparison.name + ".work")
    identity = read_sealed(work / "identity.json")
    grid = selection["grid"]
    if (
        identity["sha256"] != selection["workspace_sha256"]
        or identity["recipes"] != grid
        or identity["dataset_fingerprint"] != dataset["fingerprint"]
        or identity["external_receipts"] != selection["external_receipts"]
        or identity["baseline_models"] != selection["baseline_models"]
        or identity["code_sha256"] != selection["code_sha256"]
    ):
        raise ValueError("Comparison workspace identity differs.")
    if [r["recipe"] for r in report["validation"]] != grid:
        raise ValueError("Report recipe order differs from workspace.")
    rows = [r for r in dataset["samples"] if r["split"] == "validation"]
    lookup = {r["id"]: r for r in rows}
    inventory = []
    records = [[] for _ in grid]
    for i, row in enumerate(rows):
        item = inspect(row)
        inventory.append(item)
        receipt = load_sample(work, i, identity["sha256"], row, len(grid))
        for j, r in enumerate(receipt["records"]):
            m = r["metrics"]
            if (
                m["valid_pixels"] != item["known_pixels"]
                or m["classes"][1]["support"] != item["foreground_pixels"]
            ):
                raise ValueError(
                    "Cached metric reference support differs: " + row["id"]
                )
            records[j].append(r)
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"Verified {i+1}/{len(rows)} validation samples", flush=True)
    winner = grid.index(selection["candidate"])
    if (
        records[0] != report["baseline_records"]
        or records[winner] != report["candidate_records"]
    ):
        raise ValueError(
            "Cached baseline or selected records differ from completed report."
        )
    subsets = subset_ids(inventory)
    ranking = []
    for j, recipe in enumerate(grid):
        a = aggregate(records[j])
        original = report["validation"][j]["aggregate"]
        if any(
            a[k] != original[k]
            for k in ("confusion_matrix", "objects_50", "objects_75")
        ):
            raise ValueError("Cached aggregate differs from completed report.")
        values = {
            name: metrics([r for r in records[j] if r["sample_id"] in keys])
            for name, keys in subsets.items()
        }
        regional = {}
        for region in sorted({r["region"] for r in rows}):
            regional[region] = {
                name: metrics(
                    [
                        r
                        for r in records[j]
                        if r["region"] == region and r["sample_id"] in keys
                    ]
                )
                for name, keys in subsets.items()
            }
        ranking.append(
            {"recipe": recipe, "strata": values, "regions": regional}
        )
    counts = {
        r: dict(Counter(x["stratum"] for x in inventory if x["region"] == r))
        for r in sorted({x["region"] for x in inventory})
    }
    report_out = {
        "schema": "geofathom-building-reference-strata-1",
        "dataset_fingerprint": dataset["fingerprint"],
        "comparison_selection_sha256": selection["sha256"],
        "comparison_report_sha256": file_sha256(report_path),
        "workspace_sha256": identity["sha256"],
        "counts": {k: len(v) for k, v in subsets.items()},
        "region_counts": counts,
        "recipes": ranking,
        "sample_inventory": inventory,
        "qualification": "validation_only",
        "test_evaluated": False,
        "model_promoted": False,
        "limitations": [
            "Reference-density strata are not urban land-use classifications.",
            "No-reference chips can be true background or incompletely labeled; apparent false positives require review.",
            "Pixel-size classes are not physical-size classes; GSD is reported separately.",
            "Subset analysis is retrospective and is not an independent holdout.",
            "No prediction-based filtering; all validation samples remain in the all stratum.",
        ],
    }
    report_out["sha256"] = canonical_sha(report_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".urban-audit-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(
            json.dumps(report_out, indent=2, allow_nan=False), encoding="utf-8"
        )
        with (stage / "review.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(dict.fromkeys(k for r in inventory for k in r)),
            )
            writer.writeheader()
            writer.writerows(inventory)
        with (stage / "ranking.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "recipe",
                    "stratum",
                    "samples",
                    "pixel_f1",
                    "object50",
                    "object75",
                    "region_balanced_f1",
                    "background_false_positive_rate",
                    "unmatched_objects_per_chip",
                ]
            )
            for entry in ranking:
                for name, m in entry["strata"].items():
                    if m:
                        writer.writerow(
                            [
                                json.dumps(entry["recipe"], sort_keys=True),
                                name,
                                m["samples"],
                                m["pixel_f1"],
                                m["object50"],
                                m["object75"],
                                m["balanced"]["balanced_f1"]
                                if m["balanced"]
                                else None,
                                m["background_false_positive_rate"],
                                m["unmatched_objects_per_chip"],
                            ]
                        )
        if sheets:
            ordered = sorted(
                inventory,
                key=lambda r: (
                    r["region"],
                    STRATA.index(r["stratum"]),
                    r["sample_id"],
                ),
            )
            contact_sheets(ordered, lookup, stage / "contact-sheets")
        stage.replace(output)
    print(
        json.dumps(
            {
                "counts": report_out["counts"],
                "regions": counts,
                "report": str(output / "report.json"),
                "review": str(output / "review.csv"),
                "qualification": "validation_only",
            },
            indent=2,
        )
    )
    return report_out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    p.add_argument(
        "--dataset",
        type=Path,
        default=root / "data/building-multiregion-development/dataset.json",
    )
    p.add_argument(
        "--comparison",
        type=Path,
        default=root / "data/building-multiregion-results/comparison",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=root / "data/building-multiregion-results/reference-strata",
    )
    p.add_argument("--contact-sheets", action="store_true")
    a = p.parse_args()
    run(a.dataset, a.comparison, a.output, sheets=a.contact_sheets)
