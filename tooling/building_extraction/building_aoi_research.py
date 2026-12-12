"""Combine verified local AOI runs without re-executing upstream code.

Precision stays the primary result. An additive candidate is separate and
unqualified; model disagreement is exported for human review.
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
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from skimage.measure import label

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha
from geospatial_vision.building_aoi_research import load_aoi, diagnostics, recommend
from geospatial_vision.building_external import additive_instances, corroborated_additions
from geospatial_vision.building_geo_export import export_footprints


def run(source, fast, precision, sam, output):
    source = Path(source)
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new Research result directory.")
    fm, fi, fv, p = load_aoi(fast, source, "fast")
    pm, pi, pv, _ = load_aoi(precision, source, "precision")
    sm = si = None
    if sam:
        sm, si, sv, _ = load_aoi(sam, source, "sam")
        if not np.array_equal(sv, pv):
            raise ValueError("SAM and Precision validity differ.")
    if not np.array_equal(fv, pv):
        raise ValueError("Fast and Precision validity differ.")
    code, report = diagnostics(pi, fi, si, pv, p)
    if si is not None:
        alternative, diag = corroborated_additions(
            pi, fi, si, {"valid": pv, "probability": p}
        )
    else:
        alternative, diag = additive_instances(
            pi, fi, {"valid": pv, "probability": p}, support=0.7
        )
        diag["policy"] = "two_model_semantic_additions_unqualified"
    # Re-label disconnected components and compact ids without altering pixels.
    alternative = label(alternative, background=0, connectivity=1).astype(
        np.int32
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".aoi-research-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        geo = export_footprints(stage, pi, pv, source)
        candidate = stage / "additive-candidate"
        candidate.mkdir()
        alt_geo = export_footprints(candidate, alternative, pv, source)
        with rasterio.open(source) as src:
            with rasterio.open(
                stage / "disagreement.tif",
                "w",
                driver="GTiff",
                height=src.height,
                width=src.width,
                count=1,
                dtype="uint8",
                crs=src.crs,
                transform=src.transform,
                nodata=255,
                compress="deflate",
            ) as dst:
                dst.write(code, 1)
        with (stage / "model_agreement.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "comparison",
                    "matched",
                    "precision_count",
                    "other_count",
                    "mean_iou",
                ]
            )
            for name, v in report["pairs"].items():
                writer.writerow(
                    [
                        name,
                        v["matches"],
                        v["precision_instances"],
                        v["other_instances"],
                        v["mean_matched_iou"],
                    ]
                )
        manifests = [fm, pm] + ([sm] if sm else [])
        artifacts = {
            str(path.relative_to(stage)).replace(chr(92), "/"): file_sha256(
                path
            )
            for path in stage.rglob("*")
            if path.is_file()
        }
        receipt = {
            "mode": "research",
            "model": {"name": "multi-model-diagnostics"},
            "source_sha256": file_sha256(source),
            "shape": list(pi.shape),
            "geometry": geo,
            "inputs": {m["mode"]: m["sha256"] for m in manifests},
            "disagreement": report,
            "additive_candidate": {
                "diagnostics": diag,
                "geometry": alt_geo,
                "qualified": False,
            },
            "valid_pixels": int(pv.sum()),
            "unknown_pixels": int((~pv).sum()),
            "artifacts": artifacts,
            "qualification": "operator_local_candidate_not_independent_accuracy",
        }
        receipt["sha256"] = canonical_sha(receipt)
        (stage / "manifest.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.replace(output)
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--source", type=Path, required=True)
    q.add_argument(
        "--objective",
        choices=("coverage", "footprints", "comparison"),
        required=True,
    )
    q.add_argument("--sam-available", action="store_true")
    q = sub.add_parser("combine")
    for name in ("source", "fast", "precision", "output"):
        q.add_argument("--" + name, type=Path, required=True)
    q.add_argument("--sam", type=Path)
    a = p.parse_args()
    if a.action == "plan":
        with rasterio.open(a.source) as src:
            if not src.crs or src.transform.is_identity:
                raise ValueError("Plan requires georeferenced imagery.")
            print(
                json.dumps(
                    recommend(
                        src.shape, a.objective, sam_available=a.sam_available
                    ),
                    indent=2,
                )
            )
    else:
        run(a.source, a.fast, a.precision, a.sam, a.output)
