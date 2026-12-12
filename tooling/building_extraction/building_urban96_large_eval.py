"""Bandwise large-scene accuracy against the same frozen public source polygons.

No full-scene dense matching matrix or full-scene reference raster in RAM.
The reference IDs are stable across bands; halo rows identify unknown edges
without treating each processing band as a crop boundary.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from imagery.store import file_sha256
from tooling.building_urban20_data import labels_from_features
from tooling.building_urban_audit import ground_sampling
from geospatial_vision.building_study_cache import sealed
from geospatial_vision.building_urban_metrics import area_bins


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None


def score_counts(
    pred,
    ref,
    intersections,
    clipped,
    area,
    *,
    threshold=0.75,
    complete=False,
    core_area_m2=20,
):
    if not np.isfinite(area) or area <= 0 or not 0 < threshold <= 1:
        raise ValueError("Invalid large-scene area or threshold.")
    ap = sorted(i for i, n in pred.items() if i > 0 and n >= 9)
    bp = sorted(
        i
        for i, n in ref.items()
        if i > 0 and n > 0 and (not complete or i not in clipped)
    )
    if len(ap) > 500000 or len(bp) > 20000 or len(intersections) > 2_000_000:
        raise ValueError("Large-scene object matching exceeds sparse budget.")
    ai = {v: i for i, v in enumerate(ap)}
    bi = {v: i for i, v in enumerate(bp)}
    rows = []
    cols = []
    ignored = Counter()
    for (a, b), n in intersections.items():
        if a not in ai:
            continue
        if complete and b in clipped:
            ignored[a] += n
        elif b in bi and n / (pred[a] + ref[b] - n) >= threshold:
            rows.append(ai[a])
            cols.append(bi[b])
    if rows:
        graph = csr_matrix(
            (np.ones(len(rows), np.uint8), (rows, cols)),
            shape=(len(ap), len(bp)),
        )
        m = maximum_bipartite_matching(graph, perm_type="column")
        pairs = {ap[i]: bp[j] for i, j in enumerate(m) if j >= 0}
    else:
        pairs = {}
    fp = [i for i in ap if i not in pairs and ignored[i] < 0.5 * pred[i]]
    matched = set(pairs.values())
    core = [j for j in bp if ref[j] * area >= core_area_m2]
    tp = len(matched)
    nfp = len(fp)
    fn = len(bp) - tp
    core_tp = sum(j in matched for j in core)
    core_fp = sum(pred[i] * area >= core_area_m2 for i in fp)
    bins = {}
    for name, lo, hi in area_bins(core_area_m2):
        selected = [j for j in bp if lo <= ref[j] * area < hi]
        n = len(selected)
        m = sum(j in matched for j in selected)
        bins[name] = {
            "reference": n,
            "matched": m,
            "recall": m / n if n else None,
        }
    return {
        "tp": tp,
        "fp": nfp,
        "fn": fn,
        "f1": f1(tp, nfp, fn),
        "core": {
            "tp": core_tp,
            "fp": core_fp,
            "fn": len(core) - core_tp,
            "f1": f1(core_tp, core_fp, len(core) - core_tp),
            "reference": len(core),
        },
        "sizes": bins,
        "ignored_predictions": len(ap) - tp - nfp,
        "excluded_references": len(ref) - len(bp),
    }


def add_counts(counter, values):
    ids, n = np.unique(values[values > 0], return_counts=True)
    counter.update({int(i): int(k) for i, k in zip(ids, n)})


def evaluate(
    source, probability, instances, features, *, band_rows=256, core_area_m2=20
):
    """Compute full-scene semantic and instance metrics from native bands."""
    if not 32 <= band_rows <= 512:
        raise ValueError("Unsupported evaluation band height.")
    keys = [x["properties"]["OBJECTID"] for x in features["features"]]
    if len(keys) != len(set(keys)) or len(keys) > 20000:
        raise ValueError("Reference feature identity is invalid.")
    index = {k: i + 1 for i, k in enumerate(keys)}
    pred = Counter()
    ref = Counter()
    intersections = Counter()
    clipped = set()
    pixels = {"unibuild": Counter(), "pix2poly": Counter()}
    known = 0
    with (
        rasterio.open(source) as img,
        rasterio.open(probability) as pro,
        rasterio.open(instances) as ins,
    ):
        grid = (img.shape, img.crs, img.transform)
        if (
            not img.crs
            or any((s.shape, s.crs, s.transform) != grid for s in (pro, ins))
            or pro.dtypes[0] != "float32"
            or ins.dtypes[0] != "int32"
            or pro.nodata != -1
            or ins.nodata != -1
        ):
            raise ValueError("Large scene prediction grids disagree.")
        gsd = ground_sampling(img)
        if None in gsd:
            raise ValueError("Large scene physical GSD is unavailable.")
        for y in range(0, img.height, band_rows):
            h = min(band_rows, img.height - y)
            top = max(0, y - 1)
            bottom = min(img.height, y + h + 1)
            halo = Window(0, top, img.width, bottom - top)
            w = Window(0, y, img.width, h)
            observed = (img.read_masks(window=halo) > 0).all(0)
            local, eligible, diag = labels_from_features(
                features, observed, img.window_transform(halo)
            )
            mapping = np.asarray(
                [0] + [index[i] for i in diag["native_id_to_source_objectid"]],
                np.int32,
            )
            truth = mapping[local]
            edge = eligible & ~ndi.binary_erosion(eligible, border_value=0)
            core = slice(y - top, y - top + h)
            clipped.update(
                map(int, np.unique(truth[core][edge[core] & (truth[core] > 0)]))
            )
            valid = eligible[core]
            t = truth[core]
            observed = observed[core]
            p = pro.read(1, window=w)
            ids = ins.read(1, window=w)
            if (
                not np.array_equal(p != -1, observed)
                or not np.array_equal(ids >= 0, observed)
                or not np.isfinite(p).all()
                or np.any((p[observed] < 0) | (p[observed] > 1))
            ):
                raise ValueError(
                    "Large scene prediction support differs from RGB."
                )
            a = np.where(valid, ids, 0)
            b = np.where(valid, t, 0)
            known += int(valid.sum())
            add_counts(pred, a)
            add_counts(ref, b)
            share = (a > 0) & (b > 0)
            pairs, ns = np.unique(
                np.column_stack((a[share], b[share])),
                axis=0,
                return_counts=True,
            )
            intersections.update(
                {(int(i), int(j)): int(n) for (i, j), n in zip(pairs, ns)}
            )
            if len(intersections) > 2_000_000 or len(pred) > 500000:
                raise ValueError("Large scene overlap budget exceeded.")
            for name, m in (("unibuild", p >= 0.5), ("pix2poly", a > 0)):
                foreground = m & valid
                target = b > 0
                pixels[name].update(
                    {
                        "tp": int((foreground & target).sum()),
                        "fp": int((foreground & ~target).sum()),
                        "fn": int((~foreground & target).sum()),
                    }
                )
    result = {
        name: {**dict(c), "f1": f1(c["tp"], c["fp"], c["fn"])}
        for name, c in pixels.items()
    }
    objects = {
        k: score_counts(
            pred,
            ref,
            intersections,
            clipped,
            gsd[0] * gsd[1],
            threshold=t,
            complete=c,
            core_area_m2=core_area_m2,
        )
        for k, t, c in (
            ("all50", 0.5, False),
            ("all75", 0.75, False),
            ("complete50", 0.5, True),
            ("complete75", 0.75, True),
        )
    }
    return {
        "known_pixels": known,
        "gsd_m": list(gsd),
        "reference_ids": len(ref),
        "reference_edge_or_unknown_ids": len(clipped),
        "pixel": result,
        "pix2poly_objects": objects,
        "scope": "same frozen public reference polygons on higher LOD grid; development diagnostics only",
    }
