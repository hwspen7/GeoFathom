"""Multiscale paired spatial-block recall sensitivity.

The unit of randomization is the entire geographic block, not an object.
Conditional exact sign flips assume mutually independent, exchangeable block
contrasts under the null. Residual between-block spatial dependence is not
certified absent. Fixed scales are exploratory and jointly Holm adjusted.
"""

from collections import Counter, defaultdict
from math import floor, isfinite
from orchestration.reproducibility import canonical_hash

SCALES = (250, 500, 1000)
MIN_BLOCKS = 8
MIN_INFORMATIVE = 8
PROTOCOL = "local_aeqd_grid_v1"


def memberships(aoi, geometries):
    """Local metric grid, anchored at the AOI representative point."""
    from pyproj import CRS, Transformer

    anchor = aoi.representative_point()
    local = CRS.from_proj4(
        f"+proj=aeqd +lat_0={anchor.y} +lon_0={anchor.x} +datum=WGS84 +units=m +no_defs"
    )
    project = Transformer.from_crs("EPSG:4326", local, always_xy=True)
    scope = canonical_hash(
        {"protocol": PROTOCOL, "anchor": [anchor.x, anchor.y]}
    )
    rows = []
    for geometry in geometries:
        point = geometry.representative_point()
        x, y = project.transform(point.x, point.y, errcheck=True)
        if not isfinite(x) or not isfinite(y):
            raise ValueError("Nonfinite spatial block coordinate.")
        rows.append(
            {
                str(scale): canonical_hash(
                    [scope, scale, floor(x / scale), floor(y / scale)]
                )
                for scale in SCALES
            }
        )
    return rows


def validate_memberships(evidence):
    """Legacy results are valid but cannot support block inference."""
    rows = evidence["observations"]
    if "spatial_blocks" not in evidence:
        if any("block_ids" in row for row in rows):
            raise ValueError("Unsealed spatial block membership.")
        return False
    meta = evidence["spatial_blocks"]
    if (
        not isinstance(meta, dict)
        or set(meta) != {"protocol", "scales_m", "membership_sha256"}
        or meta["protocol"] != PROTOCOL
        or meta["scales_m"] != list(SCALES)
    ):
        raise ValueError("Invalid spatial block protocol.")
    for row in rows:
        blocks = row.get("block_ids")
        if not isinstance(blocks, dict) or set(blocks) != {
            str(s) for s in SCALES
        }:
            raise ValueError("Incomplete spatial block membership.")
        if any(
            not isinstance(v, str)
            or len(v) != 64
            or any(c not in "0123456789abcdef" for c in v)
            for v in blocks.values()
        ):
            raise ValueError("Invalid spatial block identity.")
    if (
        canonical_hash([[r["reference_sha256"], r["block_ids"]] for r in rows])
        != meta["membership_sha256"]
    ):
        raise ValueError("Spatial block membership checksum differs.")
    return True


def exact_block_sign_flip(differences):
    """Exact two-sided conditional randomization via integer convolution.

    No Monte Carlo error; total absolute difference is bounded by cohort size.
    Zero contrasts can be dropped because their sign has no effect.
    """
    if (
        len(differences) > 500
        or any(type(x) is not int for x in differences)
        or sum(abs(x) for x in differences) > 500
    ):
        raise ValueError("Invalid bounded block contrast.")
    weights = [abs(x) for x in differences if x]
    observed = abs(sum(differences))
    distribution = {0: 1}
    for weight in weights:
        updated = defaultdict(int)
        for value, count in distribution.items():
            updated[value + weight] += count
            updated[value - weight] += count
        distribution = updated
    return sum(
        count for value, count in distribution.items() if abs(value) >= observed
    ) / 2 ** len(weights)


def paired_blocks(a, b):
    if not validate_memberships(a) or not validate_memberships(b):
        raise ValueError("Spatial block evidence unavailable.")
    if a["spatial_blocks"] != b["spatial_blocks"] or [
        (r["reference_sha256"], r["block_ids"]) for r in a["observations"]
    ] != [(r["reference_sha256"], r["block_ids"]) for r in b["observations"]]:
        raise ValueError("Paired spatial memberships differ.")
    rows = []
    for scale in SCALES:
        counts = Counter()
        diff = Counter()
        for left, right in zip(a["observations"], b["observations"]):
            key = left["block_ids"][str(scale)]
            counts[key] += 1
            diff[key] += int(right["matched_iou"] is not None) - int(
                left["matched_iou"] is not None
            )
        informative = sum(v != 0 for v in diff.values())
        n = sum(counts.values())
        largest = max(counts.values(), default=0) / n if n else 0.0
        row = {
            "scale_m": scale,
            "blocks": len(counts),
            "informative_blocks": informative,
            "largest_block_fraction": largest,
            "status": "inconclusive",
        }
        if len(counts) < MIN_BLOCKS or informative < MIN_INFORMATIVE:
            row["reason"] = (
                "Insufficient occupied or nonzero-contrast spatial blocks."
            )
        elif largest > 0.5:
            row["reason"] = (
                "One block contains more than half of the reference objects."
            )
        else:
            row.update(
                status="tested",
                p_block_exact=exact_block_sign_flip(list(diff.values())),
            )
        rows.append(row)
    return rows


def compare(cohorts):
    """Joint Holm correction across all tested pairs and fixed spatial scales."""
    from itertools import combinations

    pairs = []
    for a, b in combinations(cohorts, 2):
        for row in paired_blocks(cohorts[a], cohorts[b]):
            pairs.append({"a": a, "b": b, **row})
    # Include inconclusive comparisons in the planned family (p=1), so
    # missing information never reduces the multiplicity penalty.
    previous = 0.0
    for rank, row in enumerate(
        sorted(pairs, key=lambda r: r.get("p_block_exact", 1.0))
    ):
        previous = max(
            previous,
            min(1.0, (len(pairs) - rank) * row.get("p_block_exact", 1.0)),
        )
        if row["status"] == "tested":
            row["p_block_holm"] = previous
    return {
        "protocol": PROTOCOL,
        "scales_m": list(SCALES),
        "comparisons": pairs,
        "qualification": "Exploratory paired block sign-flip sensitivity. Blocks must be independent and exchangeable under the null; residual spatial dependence is not ruled out. All pair/scale tests share a Holm family. No precision or F1 interval, no automatic promotion.",
    }
