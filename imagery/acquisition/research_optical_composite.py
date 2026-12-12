"""Explicitly authorized first-clear optical period composite.

Each pixel's complete spectrum is copied from a single actual acquisition.
No averaging across dates, interpolation, upsampling or QA threshold waiver.
The appended source-index band identifies the actual contributing scene.
"""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from orchestration.reproducibility import canonical_hash

MAX_SCENES = 6
MAX_BYTES = 48 * 1024**2


def compose(inputs, area, start, end, minimum, output):
    """Inputs are exact verified single-scene assembly snapshots."""
    if (
        not 1 <= len(inputs) <= MAX_SCENES
        or not 0 < minimum <= 1
        or start > end
    ):
        raise ValueError("Invalid approved optical period composite.")
    output = Path(output)
    if output.exists():
        raise ValueError("Composite output already exists.")
    identifiers = set()
    days = set()
    grid = None
    roles = None
    qa = None
    chosen = None
    values = None
    ledger = []
    for index, row in enumerate(inputs, 1):
        day = date.fromisoformat(row["date"])
        if not start <= day <= end or row["item"] in identifiers:
            raise ValueError(
                "Composite input is duplicate or outside approved period."
            )
        identifiers.add(row["item"])
        days.add(day)
        config = row["config"]
        bindings = config["bands"]
        quality = config["qa_band"]
        if (
            config["qa_scheme"] != "binary"
            or config.get("reflectance_confirmed") is not True
            or len(bindings) < 2
            or set(bindings.values()) != set(range(1, len(bindings) + 1))
            or quality != len(bindings) + 1
        ):
            raise ValueError(
                "Composite requires calibrated common binary QA scene assemblies."
            )
        with rasterio.open(row["path"]) as ds:
            from .research_assembly import _open_grid

            _open_grid(ds, True)
            actual = (ds.crs, ds.transform, ds.width, ds.height)
            if (
                ds.count != quality
                or ds.count * ds.width * ds.height * 8 > MAX_BYTES
                or any(x != 1 for x in ds.scales)
                or any(x != 0 for x in ds.offsets)
            ):
                raise ValueError(
                    "Composite scene layout or memory budget differs."
                )
            if ds.tags().get("ACQUISITION_DATE") != row["date"]:
                raise ValueError(
                    "Composite native scene date differs from receipt."
                )
            if grid is None:
                grid = actual
                roles = bindings
                qa = quality
                inside = geometry_mask(
                    [transform_geom("EPSG:4326", ds.crs, area)],
                    out_shape=(ds.height, ds.width),
                    transform=ds.transform,
                    invert=True,
                )
                if not inside.any():
                    raise ValueError("Composite AOI lacks native cell centers.")
                chosen = np.zeros(inside.shape, dtype=np.uint8)
                values = np.full(
                    (quality - 1, *inside.shape), np.nan, dtype=np.float64
                )
            elif actual != grid or bindings != roles or quality != qa:
                raise ValueError(
                    "Composite requires identical native assembly grids and band roles."
                )
            data = ds.read(masked=True).astype(np.float64).filled(np.nan)
            mask = data[quality - 1]
            if np.any(np.isfinite(mask) & ~np.isin(mask, [0, 1])):
                raise ValueError("Composite input has invalid binary QA.")
            clear = (mask == 1) & inside
            physical = (
                np.isfinite(data[: quality - 1]).all(axis=0)
                & (data[: quality - 1] >= 0).all(axis=0)
                & (data[: quality - 1] <= 1).all(axis=0)
            )
            if np.any(clear & ~physical):
                raise ValueError("Composite QA claims nonphysical reflectance.")
            use = clear & physical & (chosen == 0)
            values[:, use] = data[: quality - 1, use]
            chosen[use] = index
            ledger.append(
                {
                    "index": index,
                    "item": row["item"],
                    "date": row["date"],
                    "asset_id": row["asset_id"],
                    "source_sha256": row["sha256"],
                    "clear_pixels": int(clear.sum()),
                    "contributed_pixels": int(use.sum()),
                }
            )
    count = int((chosen > 0).sum())
    population = int(inside.sum())
    if count / population < minimum:
        raise ValueError(
            f"Composite common QA-valid support below approved minimum: {count}/{population}; required {minimum:.4f}."
        )
    crs, transform, width, height = grid
    created = False
    try:
        with rasterio.open(
            output,
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=qa + 1,
            dtype="float64",
            crs=crs,
            transform=transform,
            nodata=np.nan,
            compress="deflate",
        ) as ds:
            created = True
            ds.write(values, indexes=list(range(1, qa)))
            ds.write((chosen > 0).astype(float), qa)
            ds.write(chosen.astype(float), qa + 1)
            for name, band in roles.items():
                ds.set_band_description(band, name)
                ds.set_band_unit(band, "reflectance")
            ds.set_band_description(qa, "common_binary_qa")
            ds.set_band_description(qa + 1, "source_scene_index")
            ds.update_tags(
                ASSEMBLY_SCHEMA="geofathom-optical-period-composite-1",
                ACQUISITION_START=str(start),
                ACQUISITION_END=str(end),
                SOURCE_SCENE_INDEX=json.dumps(
                    ledger, sort_keys=True, separators=(",", ":")
                ),
                COMPOSITE_POLICY="first_clear_in_reviewed_order",
                RESAMPLING="none",
            )
        from intelligence.research_plan import verified_digest

        return {
            "schema": "geofathom-optical-period-composite-1",
            "output_sha256": verified_digest(output),
            "area_sha256": canonical_hash(area),
            "period_start": str(start),
            "period_end": str(end),
            "source_scenes": ledger,
            "source_scene_index_band": qa + 1,
            "source_index_sha256": hashlib.sha256(chosen.tobytes()).hexdigest(),
            "band_roles": roles,
            "qa_band": qa,
            "common_valid_pixels": count,
            "support_population_pixels": population,
            "common_valid_fraction": count / population,
            "minimum_valid_fraction": minimum,
            "resampling": "none",
            "qualification": "Period composite of actual clear pixels; not a single-date observation. Each pixel spectrum comes from one scene; no increased native resolution or independent accuracy.",
        }
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise


def publish(results, area, start, end, minimum):
    from .store import imagery_dir, image_file, store_upload
    from storage.snapshots import copy_verified

    if not results:
        raise ValueError("No verified optical period inputs.")
    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".optical-period-", dir=root) as work:
        base = Path(work)
        rows = []
        for index, (result, config, details) in enumerate(results):
            asset = result["asset"]
            receipt = result["assembly"]
            if (
                receipt.get("schema") != "geofathom-optical-assembly-1"
                or receipt.get("same_acquisition_attested") is not True
                or receipt.get("calibration_attested") is not True
            ):
                raise ValueError(
                    "Composite requires verified single-acquisition assembly."
                )
            if (
                receipt.get("aoi_sha256") != canonical_hash(area)
                or len(receipt.get("catalog_items", [])) != 1
            ):
                raise ValueError("Composite scene provenance or AOI differs.")
            path = base / ("scene-" + str(index) + ".tif")
            source = image_file(asset["id"])
            if not 0 < source.stat().st_size <= MAX_BYTES:
                raise ValueError("Composite source exceeds byte budget.")
            checksum = copy_verified(source, path)
            if (
                checksum != asset["sha256"]
                or checksum != receipt["output_sha256"]
            ):
                raise ValueError(
                    "Composite scene bytes changed after verification."
                )
            rows.append(
                {
                    "path": path,
                    "config": config,
                    "asset_id": asset["id"],
                    "sha256": checksum,
                    "item": receipt["catalog_items"][0],
                    "date": receipt["acquisition_date"],
                }
            )
        target = base / "composite.tif"
        receipt = compose(rows, area, start, end, minimum, target)
        asset = store_upload(
            target,
            "optical-period-composite.tif",
            provenance=json.dumps(receipt, allow_nan=False, sort_keys=True),
        )
    config = results[0][1]
    result = {"asset": asset, "assembly": receipt, "research_approval": False}
    return (
        result,
        config,
        {"assembly": result, "scene_receipts": [row[2] for row in results]},
    )


def frozen_temporal_semantics(path, confirmed):
    """Read only bounded source tags from the exact raster being frozen."""
    with rasterio.open(path) as ds:
        tags = ds.tags()
        if (
            tags.get("ASSEMBLY_SCHEMA")
            == "geofathom-optical-period-composite-1"
        ):
            if not confirmed:
                raise ValueError(
                    "Explicitly confirm multi-date optical period-composite semantics."
                )
            start = date.fromisoformat(tags["ACQUISITION_START"])
            end = date.fromisoformat(tags["ACQUISITION_END"])
            raw = tags.get("SOURCE_SCENE_INDEX", "")
            if (
                len(raw) > 32768
                or "ACQUISITION_DATE" in tags
                or tags.get("COMPOSITE_POLICY")
                != "first_clear_in_reviewed_order"
            ):
                raise ValueError("Invalid optical period composite provenance.")
            ledger = json.loads(raw)
            if (
                not isinstance(ledger, list)
                or not 1 <= len(ledger) <= MAX_SCENES
                or start > end
            ):
                raise ValueError("Invalid optical period composite ledger.")
            if any(
                r.get("index") != i
                or not start <= date.fromisoformat(r["date"]) <= end
                for i, r in enumerate(ledger, 1)
            ):
                raise ValueError(
                    "Optical period composite contains an unapproved source date."
                )
            if ds.descriptions[-1] != "source_scene_index":
                raise ValueError("Optical composite lacks pixel source index.")
            return {
                "kind": "period_composite",
                "start": str(start),
                "end": str(end),
                "source_scene_index_band": ds.count,
                "source_scenes": ledger,
                "qualification": "Not a single observation date.",
            }
        if tags.get("ACQUISITION_DATE"):
            day = date.fromisoformat(tags["ACQUISITION_DATE"])
            return {
                "kind": "single_acquisition",
                "start": str(day),
                "end": str(day),
            }
    return None


def verify_pair_semantics(before, after):
    if not before or not after:
        if any(
            row and row["kind"] == "period_composite" for row in (before, after)
        ):
            raise ValueError(
                "Paired optical period comparisons require explicit time provenance for both inputs."
            )
        return
    if "period_composite" in (before["kind"], after["kind"]):
        if before["kind"] != after["kind"]:
            raise ValueError(
                "Do not compare a single-date raster with a period composite without a separate scientific protocol."
            )
        if date.fromisoformat(before["end"]) >= date.fromisoformat(
            after["start"]
        ):
            raise ValueError(
                "Optical comparison periods must be disjoint and ordered."
            )
