"""Independent pretrained expert candidates on a shared native pixel grid.

No evaluation references enter inference. Never count alternative views of
one expert as independent corroboration. This module does not promote models.
"""

import numpy as np
from scipy import ndimage as ndi
from rasterio.features import rasterize
from shapely.geometry import Polygon, mapping

from .building_candidate_pool import (
    candidate,
    mask,
    window,
    validate_pool,
    pair_iou,
    optimize_conflicts,
    MAX_CANDIDATES,
)

EXPERTS = {
    "hisup": {
        "tile": 300,
        "stride": 200,
        "role": "geometry",
        "repository": "https://github.com/SarahwXU/HiSup",
        "checkpoint": "https://github.com/XJKunnn/pretrained_model/releases/download/pretrained_model/crowdai_hrnet48_e100.pth",
        "revision": "88bd55036c8c6614f1fb76c7c86eed0839c04f1b",
        "mode": "direct",
    },
    "sam3": {
        "tile": 512,
        "stride": 384,
        "role": "instance",
        "repository": "https://github.com/facebookresearch/sam3",
        "checkpoint": "https://huggingface.co/facebook/sam3",
        "mode": "direct",
    },
    "acpv": {
        "tile": 512,
        "stride": 384,
        "role": "topology",
        "repository": "https://github.com/HeinzJiao/ACPV-Net",
        "checkpoint": "https://huggingface.co/HeinzJiao/whu_building_vmamba-small_512_vh_m_ldm_kl4_b8",
        "revision": "4e3cef9c53705b0717d5776cc0cbc1310bc335f3",
        "mode": "direct",
    },
    "loft": {
        "tile": 512,
        "stride": 384,
        "role": "perspective",
        "repository": "https://github.com/jwwangchn/BONAI",
        "checkpoint": "https://huggingface.co/jwwangchn/BONAI",
        "revision": "8691e92c48ffe06974143dd79401e117f47384fc",
        "mode": "direct",
        "official_sha256": "2003f790d9a8a6e829cfc25b245a5db106abb0ca45b455a8910d699bec521e6b",
    },
    "hot-dino-large": {
        "tile": 256,
        "stride": 192,
        "role": "semantic",
        "repository": "https://github.com/hotosm/fAIr-models",
        "checkpoint": "https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings",
        "mode": "direct",
        "auxiliary": ["backbone"],
        "runtime_repository": "https://github.com/kshitijrajsharma/dinov3-hot-ablation",
    },
    "rsprompter": {
        "tile": 512,
        "stride": 384,
        "role": "instance",
        "mode": "direct",
        "repository": "https://github.com/KyanChen/RSPrompter",
        "revision": "7c676fec1ee45d70c18cb00cb93fc5f89198417b",
        "checkpoint": "https://huggingface.co/KyanChen/RSPrompter",
        "auxiliary": ["sam"],
    },
    "polyworld": {
        "tile": 300,
        "stride": 200,
        "role": "topology",
        "mode": "direct",
        "repository": "https://github.com/zorzi-s/PolyWorldPretrainedNetwork",
        "revision": "cc3d3ea43750b2085bc71a7e62889526d853b624",
        "checkpoint": "https://github.com/zorzi-s/PolyWorldPretrainedNetwork",
        "auxiliary": ["seg-head", "matching"],
    },
    "polyrcnn": {
        "tile": 300,
        "stride": 200,
        "role": "instance",
        "mode": "direct",
        "repository": "https://github.com/HeinzJiao/PolyR-CNN",
        "revision": "efa155276f6862b4df218b7f20ab69706c61eeef",
        "checkpoint": "https://github.com/HeinzJiao/PolyR-CNN",
        "weights_status": "unverified",
    },
    "roipoly": {
        "tile": 300,
        "stride": 200,
        "role": "geometry",
        "mode": "direct",
        "repository": "https://github.com/HeinzJiao/RoIPoly",
        "revision": "77dd0f43240a2ea0a23e661d6d5440837cf94a2b",
        "checkpoint": "https://github.com/HeinzJiao/RoIPoly",
        "weights_status": "unverified",
        "proposal_model": "polyrcnn",
    },
    "polyfootnet": {
        "tile": 512,
        "stride": 384,
        "role": "perspective",
        "mode": "coco",
        "repository": "https://github.com/likaiucas/PolyFootNet",
        "checkpoint": None,
        "weights_status": "upstream_not_released",
    },
    "mrpolybuild": {
        "tile": 256,
        "stride": 192,
        "role": "resolution",
        "mode": "coco",
        "repository": "https://github.com/zhu-xlab/MRPolyBuild",
        "revision": "70f105a51c0473a01073e1bb5243818b6498e307",
        "checkpoint": "https://github.com/zhu-xlab/MRPolyBuild",
        "gsd_range": [3.0, 5.0],
    },
    "satlas-building": {
        "tile": 512,
        "stride": 384,
        "role": "semantic",
        "mode": "direct",
        "repository": "https://github.com/allenai/satlaspretrain_models",
        "checkpoint": "https://github.com/allenai/satlaspretrain_models",
        "weights_status": "requires_trained_building_head",
        "auxiliary": ["backbone"],
    },
}
PROMPTS = ("building", "building roof", "warehouse", "aircraft hangar")


def origins(n, size, stride):
    if not 0 < stride <= size or n < 1:
        raise ValueError("Invalid expert tile grid")
    return sorted(
        set([*range(0, max(1, n - size + 1), stride), max(0, n - size)])
    )


def layout(shape, size, stride):
    h, w = shape
    return [
        (y, x, min(size, h - y), min(size, w - x))
        for y in origins(h, size, stride)
        for x in origins(w, size, stride)
    ]


def tile_rgb(rgb, valid, tile, size):
    y, x, h, w = tile
    a = np.where(
        valid[y : y + h, x : x + w, None], rgb[y : y + h, x : x + w], 0
    )
    return np.pad(a, ((0, size - h), (0, size - w), (0, 0)), mode="edge")


def from_polygon(points, shape, family, source, score=None, holes=()):
    """Reject invalid geometry; retain the native pixel coordinate convention."""
    a = np.asarray(points, float).reshape(-1, 2)
    if len(a) < 3 or not np.isfinite(a).all():
        return None
    p = Polygon(a, holes)
    if not p.is_valid or p.is_empty or p.area <= 0:
        return None
    binary = rasterize(
        [(mapping(p), 1)], out_shape=shape, dtype="uint8"
    ).astype(bool)
    return candidate(
        binary,
        family=family,
        source=source,
        representation="polygon",
        score=score,
    )


def shift_roof(roof, dx, dy):
    """BONAI offset is footprint-to-roof in native image XY pixels."""
    if not np.isfinite([dx, dy]).all():
        raise ValueError("Invalid predicted roof offset")
    return ndi.shift(
        roof.astype(np.uint8),
        (-dy, -dx),
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    ).astype(bool)


def place(tile_pool, tile, valid, family):
    """Keep tile-edge hypotheses for the oracle rather than discard by centroid."""
    y, x, h, w = tile
    if min(y, x) < 0 or y + h > valid.shape[0] or x + w > valid.shape[1]:
        raise ValueError("Expert tile outside source")
    result = []
    for c in tile_pool:
        if c["family"] != family:
            raise ValueError("Expert source family differs")
        cy, cx, ch, cw = c["box"]
        hh, ww = min(ch, h - cy), min(cw, w - cx)
        if hh <= 0 or ww <= 0:
            continue
        m = (
            mask(c)[:hh, :ww]
            & valid[y + cy : y + cy + hh, x + cx : x + cx + ww]
        )
        if m.sum() < 4:
            continue
        edge = bool(
            c["metadata"].get("tile_edge", False)
            or cy == 0
            or cx == 0
            or cy + ch >= h
            or cx + cw >= w
        )
        out = candidate(
            m,
            offset=(y + cy, x + cx),
            family=family,
            source=c["source"],
            representation=c["representation"],
            score=c["native_score"],
            metadata={**c["metadata"], "tile": list(tile), "tile_edge": edge},
        )
        if out is not None:
            result.append(out)
    return result


def deduplicate(pool, shape):
    """Collapse exact same-family masks only; retain genuinely distinct geometry."""
    result, seen = [], set()
    for c in pool:
        key = (c["family"], c["source"], tuple(c["box"]), tuple(c["runs"]))
        if key not in seen:
            seen.add(key)
            result.append(c)
    validate_pool(result, shape)
    return result


def independent_prediction(pool, valid):
    """Simple source-only competition, no existing semantic model as a gate.

    Confidence is not cross-model calibrated. This is only a diagnostic
    per-expert baseline; the relaxed oracle additionally preserves overlap.
    """
    validate_pool(pool, valid.shape)
    eligible, scores = [], np.zeros(len(pool))
    for i, c in enumerate(pool):
        m = mask(c)
        if m.sum() < 4 or (m & ~valid[window(c)]).any() or ndi.label(m)[1] != 1:
            continue
        score = c["native_score"]
        scores[i] = (0.5 if score is None else score) + 0.02 * (
            not c["metadata"].get("tile_edge", False)
        )
        eligible.append(i)
    chosen, detail = optimize_conflicts(pool, eligible, scores)
    out = np.zeros(valid.shape, np.int32)
    for j, i in enumerate(chosen, 1):
        c = pool[i]
        out[window(c)][mask(c)] = j
    return out, {"selected": len(chosen), "optimization": detail}


def probability_candidates(p, shape, family="hot-dino-large"):
    from .building_instances import separate_components
    from .building_candidate_pool import from_ids

    p = np.asarray(p)
    if (
        p.shape != shape
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Expected native-grid building probability in [0,1]")
    out = []
    for t in (0.35, 0.5, 0.65):
        ids = separate_components(
            p >= t, p.astype(np.float32), seed_distance=6, adaptive=True
        )
        out.extend(from_ids(ids, family, "dense-partition-" + str(t)))
    return out


def coco_candidates(records, shape, family="acpv"):
    """COCO output only. Uncompressed/compressed RLE retains genuine holes."""
    result = []
    for record in records:
        seg = record["segmentation"]
        score = record.get("score")
        if isinstance(seg, dict):
            from pycocotools import mask as api

            if tuple(seg["size"]) != shape:
                raise ValueError("COCO RLE grid differs")
            rle = (
                api.frPyObjects(seg, *shape)
                if isinstance(seg["counts"], list)
                else seg
            )
            m = np.asarray(api.decode(rle), bool)
            if m.shape != shape:
                raise ValueError("COCO mask grid differs")
            c = candidate(
                m,
                family=family,
                source="upstream-coco",
                representation="mask",
                score=score,
            )
            if c is not None:
                result.append(c)
        elif isinstance(seg, list):
            if not seg:
                raise ValueError("Empty COCO segmentation")
            if record.get("ring_semantics") == "exterior_then_holes":
                c = from_polygon(
                    seg[0],
                    shape,
                    family,
                    "upstream-rings",
                    score,
                    holes=[
                        np.asarray(r, float).reshape(-1, 2) for r in seg[1:]
                    ],
                )
                if c is not None:
                    result.append(c)
                continue
            polygons = []
            for ring in seg:
                pts = np.asarray(ring, float).reshape(-1, 2)
                if len(pts) < 3 or not np.isfinite(pts).all():
                    raise ValueError("Invalid COCO ring")
                p = Polygon(pts)
                if not p.is_valid or p.is_empty:
                    raise ValueError("Invalid COCO polygon")
                polygons.append((mapping(p), 1))
            # COCO polygons describe filled components, not interior rings.
            m = rasterize(polygons, out_shape=shape, dtype="uint8").astype(bool)
            c = candidate(
                m,
                family=family,
                source="upstream-coco",
                representation="polygon",
                score=score,
            )
            if c is not None:
                result.append(c)
        else:
            raise ValueError("Unsupported COCO segmentation")
    return result


def closed_rings(points):
    """Decode HiSup concatenated explicitly closed contours without bridging rings."""
    pts = np.asarray(points, float).reshape(-1, 2)
    rings = []
    start = 0
    for j in range(3, len(pts)):
        if j - start >= 3 and np.allclose(
            pts[j], pts[start], rtol=0, atol=1e-6
        ):
            rings.append(pts[start : j + 1])
            start = j + 1
    if start < len(pts):
        rings.append(pts[start:])
    return rings


def hisup_polygons(points, shape, score):
    """Assign contained rings as holes; keep disjoint exterior rings independent."""
    rings = closed_rings(points)
    polys = [Polygon(r) for r in rings if len(r) >= 3 and np.isfinite(r).all()]
    polys = [p for p in polys if p.is_valid and p.area > 0]
    polys.sort(key=lambda p: -p.area)
    parents = []
    for i, p in enumerate(polys):
        containers = [j for j, q in enumerate(polys[:i]) if q.contains(p)]
        parents.append(
            min(containers, key=lambda j: polys[j].area) if containers else None
        )
    depths = []
    for par in parents:
        depths.append(0 if par is None else depths[par] + 1)
    out = []
    for i, p in enumerate(polys):
        if depths[i] % 2:
            continue
        holes = [
            list(q.exterior.coords)
            for j, q in enumerate(polys)
            if parents[j] == i
        ]
        c = from_polygon(
            p.exterior.coords,
            shape,
            "hisup",
            "crowdai-hrnet48",
            score,
            holes=holes,
        )
        if c is not None:
            out.append(c)
    return out


def scaled_candidates(predict, rgb, family, scales):
    """Run fixed-size upstream input on image-only scaled views.

    Each result returns to the unscaled source grid by pixel-centre mapping.
    Interpolation never claims additional measured resolution.
    """
    from skimage.transform import resize

    h, w = rgb.shape[:2]
    if (
        h != w
        or any(f not in (0.5, 1.0, 2.0) for f in scales)
        or len(set(scales)) != len(scales)
    ):
        raise ValueError("Unsupported scale policy")
    out = []
    for factor in scales:
        sh, sw = int(round(h * factor)), int(round(w * factor))
        image = (
            rgb
            if factor == 1
            else np.clip(
                np.rint(
                    resize(
                        rgb,
                        (sh, sw, 3),
                        preserve_range=True,
                        anti_aliasing=factor < 1,
                    )
                ),
                0,
                255,
            ).astype(np.uint8)
        )
        valid = np.ones((sh, sw), bool)
        for tile in layout((sh, sw), h, max(1, h * 3 // 4)):
            patch = tile_rgb(image, valid, tile, h)
            for c in place(predict(patch), tile, valid, family):
                y, x, hh, ww = c["box"]
                iy = np.minimum(
                    sh - 1, ((np.arange(h) + 0.5) * sh / h).astype(int)
                )
                ix = np.minimum(
                    sw - 1, ((np.arange(w) + 0.5) * sw / w).astype(int)
                )
                ys = np.flatnonzero((iy >= y) & (iy < y + hh))
                xs = np.flatnonzero((ix >= x) & (ix < x + ww))
                if not len(ys) or not len(xs):
                    continue
                m = mask(c)[np.ix_(iy[ys] - y, ix[xs] - x)]
                obj = candidate(
                    m,
                    offset=(int(ys[0]), int(xs[0])),
                    family=family,
                    source=c["source"] + "@scale=" + str(factor),
                    representation=c["representation"],
                    score=c["native_score"],
                    metadata={
                        **c["metadata"],
                        "inference_scale": factor,
                        "interpolated": factor != 1,
                    },
                )
                if obj is not None:
                    out.append(obj)
    return deduplicate(out, (h, w))


def checked_proposals(records, shape):
    """Detector boxes are separate from segmentation candidates."""
    h, w = shape
    out = []
    for record in records:
        box = np.asarray(record["xyxy"], float)
        score = float(record["score"])
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or not np.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Malformed predicted proposal")
        x0, y0, x1, y1 = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
        if x1 > x0 and y1 > y0 and score >= 0.1:
            out.append(
                {
                    "xyxy": [float(x0), float(y0), float(x1), float(y1)],
                    "score": score,
                }
            )
    return out
