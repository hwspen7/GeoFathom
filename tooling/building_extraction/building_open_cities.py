"""Inventory paired Open Cities Tier-1 source scenes without reading label geometries."""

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
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

ROOTS = (
    "https://data.source.coop/open-cities/ai-challenge/train_tier_1/catalog.json",
    "https://radiantearth.blob.core.windows.net/mlhub/open-cities-ai-challenge/train_tier_1/catalog.json",
)
REGIONS = {
    "acc": "Accra",
    "dar": "Dar es Salaam",
    "kam": "Kampala",
    "mon": "Monrovia",
    "nia": "Niamey",
    "poi": "Pointe-Noire",
    "ptn": "Pointe-Noire",
    "zan": "Zanzibar",
    "znz": "Zanzibar",
}
MAX_BYTES = 8 * 1024**2


def linked(url, href, root):
    target = urljoin(url, href)
    base = urlparse(root)
    p = urlparse(target)
    prefix = base.path.rsplit("/", 1)[0] + "/"
    if (
        p.scheme != "https"
        or p.netloc != base.netloc
        or not p.path.startswith(prefix)
    ):
        raise ValueError(
            "Unexpected catalog link outside the chosen Tier-1 mirror: "
            + target
        )
    return target


def load(url):
    with urlopen(
        Request(url, headers={"User-Agent": "GeoFathom research inventory/1"}),
        timeout=30,
    ) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("STAC metadata exceeds byte budget.")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def paired_links(collection, url, root):
    images = {}
    labels = {}
    for link in collection["links"]:
        if link["rel"] != "item":
            continue
        target = linked(url, link["href"], root)
        stem = Path(urlparse(target).path).stem
        table = labels if stem.endswith("-labels") else images
        key = stem.removesuffix("-labels")
        if key in table:
            raise ValueError("Duplicate STAC item: " + key)
        table[key] = target
    return [
        (key, images[key], labels[key])
        for key in sorted(images.keys() & labels.keys())
    ], sorted(images.keys() ^ labels.keys())


def inventory(root, fetch=load):
    catalog, digest = fetch(root)
    if catalog.get("id") != "train_tier_1":
        raise ValueError("Expected official Tier-1 catalog.")
    scenes = []
    collections = []
    seen = set()
    for link in catalog["links"]:
        if link["rel"] != "child":
            continue
        url = linked(root, link["href"], root)
        collection, sha = fetch(url)
        region = collection["id"]
        if region in seen:
            raise ValueError("Duplicate region.")
        seen.add(region)
        pairs, unpaired = paired_links(collection, url, root)
        collections.append(
            {
                "region_code": region,
                "region": REGIONS.get(region, region),
                "metadata_url": url,
                "sha256": sha,
                "pairs": len(pairs),
                "unpaired_ids": unpaired,
            }
        )
        for key, image, label in pairs:
            item, ish = fetch(image)
            reference, lsh = fetch(label)
            if item["id"] != key or reference["id"] != key + "-labels":
                raise ValueError("STAC identity mismatch.")

            def asset(data, metadata, suffixes):
                paths = [
                    linked(metadata, a["href"], root)
                    for a in data["assets"].values()
                    if urlparse(a["href"]).path.lower().endswith(suffixes)
                ]
                if len(paths) != 1:
                    raise ValueError(
                        "Expected one asset of the requested type."
                    )
                return paths[0]

            date = item.get("properties", {}).get("datetime")
            scenes.append(
                {
                    "region_code": region,
                    "region": REGIONS.get(region, region),
                    "scene_id": key,
                    "candidate_source_group": region + "-" + key,
                    "image": asset(item, image, (".tif", ".tiff")),
                    "labels": asset(reference, label, (".geojson",)),
                    "image_metadata_sha256": ish,
                    "label_metadata_sha256": lsh,
                    "bbox": item.get("bbox"),
                    "datetime": date,
                    "acquisition_date_unverified": not date
                    or date.startswith("2019-10-29"),
                    "image_license": item.get("properties", {}).get(
                        "license", collection.get("license")
                    ),
                    "label_license": reference.get("properties", {}).get(
                        "license", collection.get("license")
                    ),
                    "training_overlap_review": "unknown",
                    "status": "unknown",
                }
            )
    if not scenes or len(scenes) > 200:
        raise ValueError("Unexpected paired scene count.")
    return {
        "schema": "geofathom-open-cities-inventory-1",
        "catalog": root,
        "catalog_sha256": digest,
        "scope": "Candidate source inventory only; no label geometry or image bytes downloaded.",
        "collections": collections,
        "scenes": scenes,
        "scene_counts": dict(
            sorted(Counter(s["region"] for s in scenes).items())
        ),
        "qualified_holdout": False,
        "limitations": [
            "Scene IDs do not prove independent acquisitions.",
            "Official Tier-1 annotations use human-traced OSM or Zanzibar mapping labels; completeness and acquisition alignment require review.",
            "2019-10-29 is a documented unknown-date placeholder.",
            "Pretraining overlap remains unverified.",
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    errors = []
    for root in ROOTS:
        try:
            report = inventory(root)
            break
        except (OSError, ValueError, KeyError) as exc:
            errors.append(str(exc))
    else:
        raise SystemExit("Catalog inventory unavailable: " + "; ".join(errors))
    output = a.output or Path("data/open-cities") / (
        "inventory-"
        + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        + ".json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(
        json.dumps(
            {
                "scene_counts": report["scene_counts"],
                "total_pairs": len(report["scenes"]),
                "qualified_holdout": False,
                "report": str(output),
            },
            indent=2,
        )
    )
