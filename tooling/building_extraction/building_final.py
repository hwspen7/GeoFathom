"""Deliver the established three-model consensus, with isolated optional SAM3.

No training, downloads, or experimental unified recovery. Reuse verified
operator-local AOI artifacts and exact pretrained weights.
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
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import rasterio
from PIL import Image
from skimage.measure import label
from imagery.store import file_sha256
from tooling.building_multiregion import MODELS, conda_command, reference_identity, find_weights
from tooling.building_expert_study import manifest
from tooling.building_urban_audit import ground_sampling
from tooling.building_urban_upgrade import atomic_json, hashes
from geospatial_vision.building_study_cache import sealed, read_sealed
from geospatial_vision.building_experts import EXPERTS, layout, tile_rgb, place, deduplicate, independent_prediction
from geospatial_vision.building_candidate_pool import validate_pool
from geospatial_vision.building_aoi_research import load_aoi
from geospatial_vision.building_external import vector_consensus, additive_instances, corroborated_additions
from geospatial_vision.building_geo_export import export_footprints

LEGACY = {"unibuild": "fast", "pix2poly": "precision", "sampolybuild": "sam"}
SAM3_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
SAM3_REV = "31cb7e624e4fe95301b1be1d4e809111593d2e45"
SCALES = [0.5, 1.0, 2.0]
PRODUCERS = (
    "geospatial_vision/models/building_experts.py",
    "geospatial_vision/models/building_expert_adapters.py",
    "tooling/building_extraction/building_expert_study.py",
    "geospatial_vision/models/building_additional_adapters.py",
    "geospatial_vision/models/building_satlas.py",
)


def prepare(
    directory, model, rgb, valid, source_sha, gsd, *, size=None, stride=None
):
    spec = EXPERTS[model]
    size = size or spec["tile"]
    stride = stride or spec["stride"]
    if not 64 <= size <= 1024 or not 0 < stride <= size:
        raise ValueError("Invalid expert grid")
    if "gsd_range" in spec:
        lo, hi = spec["gsd_range"]
        if None in gsd or min(gsd) < lo or max(gsd) > hi:
            raise ValueError("Actual native sensor GSD outside expert domain")
    tiles = layout(valid.shape, size, stride)
    if len(tiles) > 512:
        raise ValueError("AOI tile budget exceeded")
    extent = [0, 0, *valid.shape]
    if directory.exists():
        m = manifest(directory, model)
        if (
            m.get("source_sha256") != source_sha
            or m["tile_size"] != size
            or m["stride"] != stride
            or [tuple(t["tile"]) for t in m["tiles"]] != tiles
            or any(
                t["source"] != source_sha
                or t["extent"] != extent
                or t["core"] != extent
                for t in m["tiles"]
            )
        ):
            raise ValueError("Existing AOI expert input differs")
        return m
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".aoi-tiles-", dir=directory.parent) as temp:
        stage = Path(temp) / "input"
        stage.mkdir()
        (stage / "images").mkdir()
        records = []
        for i, t in enumerate(tiles, 1):
            name = "tile-%06d.png" % i
            path = stage / "images" / name
            Image.fromarray(tile_rgb(rgb, valid, t, size)).save(path)
            records.append(
                {
                    "tile_id": i,
                    "file": name,
                    "sample": "aoi",
                    "source": source_sha,
                    "extent": extent,
                    "core": extent,
                    "tile": list(t),
                    "image_sha256": file_sha256(path),
                }
            )
        m = sealed(
            {
                "schema": "building-expert-input",
                "model": model,
                "dataset": "operator-local-no-labels",
                "plan": source_sha,
                "source_sha256": source_sha,
                "halo": 0,
                "suite": False,
                "tile_size": size,
                "stride": stride,
                "tiles": records,
            }
        )
        atomic_json(stage / "inputs.json", m)
        stage.replace(directory)
    return m


def cached_pool(directory, m, valid):
    c = read_sealed(directory / "completed.json")
    ident = c["identity"]
    if (
        c["input"] != m["sha256"]
        or c["tiles"] != len(m["tiles"])
        or ident["model"] != m["model"]
        or ident["input"] != m["sha256"]
    ):
        raise ValueError("AOI expert completion differs")
    pool = []
    for t in m["tiles"]:
        r = read_sealed(
            directory / "predictions" / ("%06d.json" % t["tile_id"])
        )
        if r["identity"] != ident or r["tile"] != t:
            raise ValueError("AOI expert tile receipt differs")
        validate_pool(r["candidates"], (m["tile_size"], m["tile_size"]))
        pool.extend(place(r["candidates"], t["tile"], valid, m["model"]))
    return deduplicate(pool, valid.shape), ident


def legacy(a, name):
    mode = LEGACY[name]
    dest = a.work / "legacy" / name
    expected, _ = reference_identity(a.study, name)
    if not (dest / "manifest.json").is_file():
        if not a.authorized:
            raise ValueError(
                "Missing legacy AOI; explicit --authorized required"
            )
        _, upstream, env = MODELS[name]
        checkpoint = find_weights(a.data, expected["checkpoint_sha256"])
        cmd = [
            str(ROOT / "tooling/building_extraction/building_aoi.py"),
            "--mode",
            mode,
            "--source",
            str(a.source),
            "--upstream",
            str(a.data / "upstream" / upstream),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(dest),
            "--device",
            "cuda",
            "--authorized",
        ]
        if mode == "sam":
            cmd.extend(
                ["--verified-checkpoint-sha256", expected["checkpoint_sha256"]]
            )
        subprocess.run(conda_command(env, cmd), check=True, cwd=ROOT)
    receipt, ids, valid, p = load_aoi(dest, a.source, mode)
    if receipt["model"] != expected:
        raise ValueError("Legacy AOI model differs from reviewed study")
    return receipt, ids, valid, p


def sam3_pool(a, rgb, valid, source_sha, gsd):
    directory = a.work / "experts" / "sam3"
    m = prepare(
        directory, "sam3", rgb, valid, source_sha, gsd, size=512, stride=384
    )
    expected = {
        "model": "sam3",
        "checkpoint_sha256": SAM3_SHA,
        "upstream_revision": SAM3_REV,
        "implementation": hashes(PRODUCERS),
        "scales": SCALES,
        "tile_size": 512,
        "stride": 384,
        "auxiliary": {},
        "device": "cuda",
        "mode": "direct",
    }
    if not (directory / "completed.json").is_file():
        if not a.authorized:
            raise ValueError(
                "Missing SAM3 predictions; explicit --authorized required"
            )
        weight = find_weights(a.data, SAM3_SHA, a.sam3_checkpoint)
        cmd = [
            str(ROOT / "tooling/building_extraction/building_expert_study.py"),
            "capture",
            "--workspace",
            str(directory.parent),
            "--model",
            "sam3",
            "--upstream",
            str(a.data / "upstream" / "sam3"),
            "--upstream-revision",
            SAM3_REV,
            "--checkpoint",
            str(weight),
            "--checkpoint-sha256",
            SAM3_SHA,
            "--scales",
            "0.5",
            "1.0",
            "2.0",
            "--device",
            "cuda",
            "--authorized",
        ]
        subprocess.run(
            conda_command("geofathom-sam3", cmd), check=True, cwd=ROOT
        )
    pool, identity = cached_pool(directory, m, valid)
    if any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("SAM3 receipt differs from fixed reviewed profile")
    return pool, identity


def consensus_outputs(pix, sam, fast, valid, prob):
    if (
        valid.dtype != np.bool_
        or any(
            a.shape != valid.shape
            or a.dtype != np.int32
            or np.any(a < 0)
            or np.any((a > 0) & ~valid)
            for a in (pix, sam, fast)
        )
        or prob.shape != valid.shape
        or not np.isfinite(prob).all()
        or np.any((prob[valid] < 0) | (prob[valid] > 1))
    ):
        raise ValueError("Incompatible observed model grids")
    semantic = {"valid": valid, "probability": prob}
    # Exact historical cross-region recipe; no new thresholds or weights.
    default, trace = vector_consensus(
        sam, pix, semantic, agreement=0.5, support=0.5
    )
    alt, alt_trace = corroborated_additions(
        pix, fast, sam, semantic, agreement=0.6, support=0.7
    )
    return default, trace, alt, alt_trace


def addition(base, other, valid, prob):
    result, trace = additive_instances(
        base, other, {"valid": valid, "probability": prob}, support=0.7
    )
    if not np.array_equal(base[base > 0], result[base > 0]):
        raise ValueError("Optional enhancement modified baseline")
    return result, trace


def run(a):
    if a.output.exists():
        raise ValueError("Choose a fresh output directory")
    if a.learned and not a.sam3:
        raise ValueError("Learned Raw requires the SAM3 option")
    sha = file_sha256(a.source)
    # Optional specialist has an explicit memory limit; fail before inference.
    with rasterio.open(a.source) as src:
        if (
            not src.crs
            or src.transform.is_identity
            or src.count < 3
            or any(d != "uint8" for d in src.dtypes[:3])
        ):
            raise ValueError("Require aligned georeferenced uint8 RGB")
        if a.sam3 and src.width * src.height > 1_048_576:
            raise ValueError(
                "SAM3 specialist limited to 1M source pixels per AOI"
            )
        if len(layout(src.shape, 512, 384)) > 128:
            raise ValueError(
                "Historical SAMPolyBuild AOI exceeds 128-window allowance; use smaller AOI"
            )
    fm, fast, v, prob = legacy(a, "unibuild")
    pm, pix, pv, _ = legacy(a, "pix2poly")
    sm, sam, sv, _ = legacy(a, "sampolybuild")
    if not np.array_equal(v, pv) or not np.array_equal(v, sv):
        raise ValueError("AOI model observation support differs")
    baseline, trace, alt, alt_trace = consensus_outputs(pix, sam, fast, v, prob)
    extras = {"corroborated": (alt, alt_trace)}
    models = {
        "unibuild": fm["sha256"],
        "pix2poly": pm["sha256"],
        "sampolybuild": sm["sha256"],
    }
    if a.sam3:
        with rasterio.open(a.source) as src:
            data = src.read([1, 2, 3], masked=True)
            observed = ~np.ma.getmaskarray(data).any(0)
            if not np.array_equal(observed, v):
                raise ValueError("Source validity differs")
            rgb = np.moveaxis(np.where(v[None], data.data, 0), 0, -1)
            gsd = ground_sampling(src)
        pool, ident = sam3_pool(a, rgb, v, sha, gsd)
        models["sam3"] = ident
        ids, sam_trace = independent_prediction(pool, v)
        extras["sam3-native"] = (ids, sam_trace)
        extras["sam3-additive"] = addition(baseline, ids, v, prob)
        if a.learned:
            from geospatial_vision.building_proposal_correction import load_reviewed, score_proposals, select_scored

            net, receipt, _ = load_reviewed(
                a.learned, {"sam3": ident}, [], "cuda"
            )
            proposed, scores, _, _ = score_proposals(net, pool, rgb, v, "cuda")
            ids, quality = select_scored(
                proposed, scores, v, receipt["threshold"], allow_refined=False
            )
            models["learned_raw"] = receipt["checkpoint_sha256"]
            extras["learned-raw-sam3"] = (ids, quality)
            extras["learned-raw-additive"] = addition(baseline, ids, v, prob)
    if file_sha256(a.source) != sha:
        raise ValueError("Source changed during inference")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".building-final-", dir=a.output.parent
    ) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()

        # Compaction splits disconnected fragments without changing support.
        def export(dest, ids):
            return export_footprints(
                dest,
                label(ids, background=0, connectivity=1).astype(np.int32),
                v,
                a.source,
            )

        geo = export(stage, baseline)
        results = {}
        for name, (ids, detail) in extras.items():
            dest = stage / name
            dest.mkdir()
            results[name] = {
                "geometry": export(dest, ids),
                "diagnostics": detail,
                "qualified": False,
            }
        artifacts = {
            p.relative_to(stage).as_posix(): file_sha256(p)
            for p in stage.rglob("*")
            if p.is_file()
        }
        if file_sha256(a.source) != sha:
            raise ValueError("Source changed during export")
        report = sealed(
            {
                "schema": "building-final-aoi",
                "mode": "research",
                "model": {"name": "historical-consensus"},
                "source_sha256": sha,
                "shape": list(v.shape),
                "geometry": geo,
                "valid_pixels": int(v.sum()),
                "unknown_pixels": int((~v).sum()),
                "inputs": models,
                "default_recipe": {
                    "primary": "sampolybuild",
                    "secondary": "pix2poly",
                    "semantic": "unibuild",
                    "agreement": 0.5,
                    "support": 0.5,
                },
                "diagnostics": trace,
                "alternatives": results,
                "artifacts": artifacts,
                "qualification": "operator_local_candidate_not_independent_accuracy",
                "qualified": False,
                "model_promoted": False,
            }
        )
        atomic_json(stage / "manifest.json", report)
        stage.replace(a.output)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "work", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--sam3", action="store_true")
    p.add_argument("--sam3-checkpoint", type=Path)
    p.add_argument("--learned", type=Path)
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    for k in (
        "source",
        "work",
        "output",
        "study",
        "data",
        "sam3_checkpoint",
        "learned",
    ):
        if getattr(a, k) is not None:
            setattr(a, k, getattr(a, k).resolve())
    run(a)


if __name__ == "__main__":
    main()
