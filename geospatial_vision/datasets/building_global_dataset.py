"""Normalize licensed local source chips into the existing frozen dataset contract.

The manifest is operator-curated, not fabricated. Source splits are assigned
by geography, source group and image identity before copying any chips.
Binary labels never become fabricated instance identities.
"""

from pathlib import Path
from collections import Counter
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import shape, mapping
from .building_dataset import freeze_dataset, safe_relative
from imagery.store import file_sha256

SOURCES = {
    "orbital-net": {
        "url": "https://doi.org/10.25452/figshare.plus.25282225.v3",
        "native_label": "binary",
    },
    "hot-vhr": {
        "url": "https://huggingface.co/datasets/hotosm/vhr-building-segmentation",
        "native_label": "vector",
    },
    "bonai": {
        "url": "https://github.com/jwwangchn/BONAI",
        "native_label": "roof_and_footprint",
    },
    "whu": {
        "url": "http://gpcv.whu.edu.cn/data/building_dataset.html",
        "native_label": "binary_or_vector",
    },
    "crowdai": {
        "url": "https://www.aicrowd.com/challenges/mapping-challenge-old",
        "native_label": "coco",
    },
    "spacenet": {
        "url": "https://spacenet.ai/datasets/",
        "native_label": "vector",
    },
    "inria": {
        "url": "https://project.inria.fr/aerialimagelabeling/",
        "native_label": "binary",
    },
    "deventer": {
        "url": "https://huggingface.co/datasets/HeinzJiao/Deventer-512",
        "native_label": "multiclass_vector",
    },
}
SCENES = (
    "residential",
    "industrial",
    "campus",
    "airport",
    "hospital",
    "dense_urban",
    "complex",
    "rural",
    "background",
    "unknown",
)


def decode_coco(annotations, grid, category):
    from pycocotools import mask as api

    result = []
    for ann in annotations:
        if ann["category_id"] != category:
            continue
        seg = ann["segmentation"]
        if isinstance(seg, list):
            if not seg:
                raise ValueError("Missing COCO building polygon")
            rle = api.merge(api.frPyObjects(seg, *grid))
        elif isinstance(seg, dict):
            if tuple(seg["size"]) != grid:
                raise ValueError("COCO label grid differs")
            rle = (
                api.frPyObjects(seg, *grid)
                if isinstance(seg["counts"], list)
                else seg
            )
        else:
            raise ValueError("Unsupported COCO segmentation")
        m = np.asarray(api.decode(rle), bool)
        if m.shape != grid:
            raise ValueError("COCO mask grid differs")
        result.append((m, bool(ann.get("iscrowd", 0))))
    return result


def instance_masks(masks, observed):
    """Overlapping labels and crowd areas are ignored, not overwritten."""
    ids = np.zeros(observed.shape, np.int32)
    valid = observed.copy()
    for i, (m, crowd) in enumerate(masks, 1):
        if m.shape != observed.shape:
            raise ValueError("Instance mask grid differs")
        if crowd:
            valid &= ~m
            continue
        valid &= ~(m & (ids > 0))
        ids[m & (ids == 0)] = i
    ids[~valid] = 0
    return ids, valid


def ingest(root, output, manifest, *, authorized=False):
    if not authorized:
        raise ValueError("Explicit license/source authorization required")
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new immutable dataset directory")
    rows = manifest["samples"]
    if not 3 <= len(rows) <= 1000:
        raise ValueError(
            "Existing training contract permits 3–1000 chips per dataset"
        )
    if manifest.get("schema") != "global-building-import":
        raise ValueError("Wrong source manifest")
    reviewed = manifest["sources"]
    seen, regions, groups, images = set(), {}, {}, set()
    for row in rows:
        source = row["source"]
        lic = reviewed.get(source, {})
        if (
            source not in SOURCES
            or lic.get("authorized") is not True
            or not lic.get("license_url")
        ):
            raise ValueError(
                "Missing source-specific license review: " + source
            )
        if (
            row["split"] not in ("train", "validation", "test")
            or row["scene"] not in SCENES
        ):
            raise ValueError("Explicit split and scene metadata required")
        if row["label_definition"] not in ("roof", "footprint", "unspecified"):
            raise ValueError("Label definition must be explicit")
        if row["id"] in seen:
            raise ValueError("Duplicate chip ID")
        seen.add(row["id"])
        for key, table in (("region", regions), ("group", groups)):
            val = row[key]
            if not val or table.setdefault(val, row["split"]) != row["split"]:
                raise ValueError("Geographic/source group split leakage")
        image = safe_relative(root, row["image"])
        digest = file_sha256(image)
        if digest in images or digest != row["image_sha256"]:
            raise ValueError("Duplicate or changed source image")
        images.add(digest)
        label = safe_relative(root, row["label"])
        if file_sha256(label) != row["label_sha256"]:
            raise ValueError("Source label bytes changed")
    if set(regions.values()) != {"train", "validation", "test"}:
        raise ValueError("All three geographic splits required")
    output.mkdir(parents=True)
    frozen = []
    import json
    from rasterio.crs import CRS
    from affine import Affine

    for i, row in enumerate(rows):
        dest = output / "chips" / f"{i:06d}"
        dest.mkdir(parents=True)
        image = safe_relative(root, row["image"])
        label = safe_relative(root, row["label"])
        with rasterio.open(image) as src:
            if (
                src.count != 3
                or any(d != "uint8" for d in src.dtypes)
                or min(src.shape) < 32
                or max(src.shape) > 2048
            ):
                raise ValueError("Source must be bounded uint8 RGB")
            rgb = src.read()
            valid = (src.read_masks() > 0).all(0)
            observed = valid.copy()
            transform, crs = src.transform, src.crs
        if crs is None and "grid" in row:
            # A reviewed source metadata sidecar, not invented coordinates.
            grid = row["grid"]
            transform = Affine(*grid["affine"])
            crs = CRS.from_user_input(grid["crs"])
        grid = valid.shape
        kind = row["format"]
        ids = None
        if kind in ("binary_raster", "instance_raster"):
            with rasterio.open(label) as lab:
                if lab.shape != grid or lab.count != 1:
                    raise ValueError("Image/label grid mismatch")
                if lab.crs is not None and (lab.crs, lab.transform) != (
                    crs,
                    transform,
                ):
                    raise ValueError("Image/label georeferencing mismatch")
                values = lab.read(1)
                valid &= lab.read_masks(1) > 0
            if kind == "binary_raster":
                codes = set(row["positive_values"])
                background = set(row["background_values"])
                if codes & background or not codes or not background:
                    raise ValueError(
                        "Explicit disjoint binary label codes required"
                    )
                valid &= np.isin(values, list(codes | background))
                binary = np.isin(values, list(codes))
            else:
                if (
                    not np.issubdtype(values.dtype, np.integer)
                    or np.any(values[valid] < 0)
                    or np.max(values[valid], initial=0) > np.iinfo(np.int32).max
                ):
                    raise ValueError("Invalid instance IDs")
                ids = np.where(valid, values, 0).astype(np.int32)
                binary = ids > 0
        elif kind == "coco":
            if row.get("coverage_complete") is not True:
                raise ValueError(
                    "COCO source must declare complete annotated tile coverage"
                )
            value = json.loads(label.read_text(encoding="utf-8"))
            anns = [
                a
                for a in value["annotations"]
                if a["image_id"] == row["image_id"]
            ]
            img = [a for a in value["images"] if a["id"] == row["image_id"]]
            if len(img) != 1 or (img[0]["height"], img[0]["width"]) != grid:
                raise ValueError("COCO image identity differs")
            ids, valid = instance_masks(
                decode_coco(anns, grid, row["category_id"]), valid
            )
            binary = ids > 0
        elif kind == "geojson":
            if row.get("coverage_complete") is not True:
                raise ValueError(
                    "GeoJSON source must declare complete annotated tile coverage"
                )
            if crs is None:
                raise ValueError("Geographic vector requires source CRS")
            from rasterio.warp import transform_geom

            value = json.loads(label.read_text(encoding="utf-8"))
            masks = []
            for feat in value["features"]:
                if (
                    "class_field" in row
                    and feat["properties"].get(row["class_field"])
                    != row["building_class"]
                ):
                    continue
                geom = shape(
                    transform_geom(row["vector_crs"], crs, feat["geometry"])
                )
                if (
                    geom.geom_type not in ("Polygon", "MultiPolygon")
                    or not geom.is_valid
                ):
                    raise ValueError("Invalid source building geometry")
                m = rasterize(
                    [(mapping(geom), 1)],
                    out_shape=grid,
                    transform=transform,
                    dtype="uint8",
                ).astype(bool)
                if m.any():
                    masks.append((m, False))
            ids, valid = instance_masks(masks, valid)
            binary = ids > 0
        else:
            raise ValueError("Unsupported source annotation format")
        if row.get("instances_required") and ids is None:
            raise ValueError(
                "Binary-only source cannot supply native instances"
            )
        profile = {
            "driver": "GTiff",
            "height": grid[0],
            "width": grid[1],
            "transform": transform,
            "crs": crs,
            "compress": "deflate",
        }

        def write(name, arr, dtype, count, support):
            path = dest / name
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                with rasterio.open(
                    path, "w", **profile, dtype=dtype, count=count
                ) as dst:
                    dst.write(arr if count > 1 else arr[None])
                    dst.write_mask(support.astype(np.uint8) * 255)
            return path

        paths = {
            "image": write("image.tif", rgb, "uint8", 3, observed),
            "labels": write(
                "labels.tif",
                np.where(valid, binary, 0).astype(np.uint8),
                "uint8",
                1,
                valid,
            ),
        }
        if ids is not None:
            paths["instances"] = write(
                "instances.tif", np.where(valid, ids, 0), "int32", 1, valid
            )
        frozen.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "id",
                        "region",
                        "group",
                        "split",
                        "source",
                        "scene",
                        "label_definition",
                    )
                },
                "source_image_sha256": row["image_sha256"],
                "source_label_sha256": row["label_sha256"],
                **{
                    k: str(v.relative_to(output).as_posix())
                    for k, v in paths.items()
                },
                **{k + "_sha256": file_sha256(v) for k, v in paths.items()},
            }
        )
    result = freeze_dataset(
        output,
        frozen,
        provenance={
            "sources": reviewed,
            "development_only": True,
            "source_counts": dict(Counter(r["source"] for r in frozen)),
            "scene_counts": dict(Counter(r["scene"] for r in frozen)),
            "instance_chips": sum("instances" in r for r in frozen),
        },
    )
    return result
