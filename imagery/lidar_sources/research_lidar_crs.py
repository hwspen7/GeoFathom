"""Normalize explicitly defined projected/vertical units without resampling.

The source integer coordinate records remain unchanged. Only the affine
scale/offset and embedded CRS of the derived crop change. A metric EPSG
counterpart must be authoritative, use the same geodetic and vertical
datums, and differ only in linear units and projection false origins.
"""

from dataclasses import dataclass
import math
import re
import numpy as np
from pyproj import CRS, Transformer
from pyproj.crs import CompoundCRS


def components(header):
    crs = header.parse_crs()
    if crs is None:
        raise ValueError(
            "Point cloud lacks embedded CRS; no projection may be inferred."
        )
    horizontal = next((c for c in crs.sub_crs_list if c.is_projected), crs)
    vertical = next((c for c in crs.sub_crs_list if c.is_vertical), None)
    epsg = horizontal.to_epsg()
    if not epsg or not horizontal.is_projected:
        raise ValueError(
            "Point cloud lacks an identifiable projected EPSG: "
            + horizontal.name[:180]
        )
    if vertical is None or not vertical.axis_info:
        raise ValueError(
            "Explicit embedded vertical datum and units required; do not guess NAVD88."
        )
    if (
        len(horizontal.axis_info) != 2
        or {a.direction for a in horizontal.axis_info} != {"east", "north"}
        or vertical.axis_info[0].direction != "up"
    ):
        raise ValueError("Unsupported projected/vertical coordinate axes.")
    return crs, horizontal, vertical


def factor(axis):
    value = axis.unit_conversion_factor
    if (
        not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("Missing authoritative linear unit conversion factor.")
    return float(value)


def metric_counterpart(source):
    code = source.to_epsg()
    if code is None or not source.equals(
        CRS.from_epsg(code), ignore_axis_order=True
    ):
        raise ValueError(
            "Nonmetric source CRS has no exact authoritative EPSG identity: "
            + source.name[:180]
        )
    # Vendor WKT may name the realization or geoid model in a custom
    # label even when its CRS is exactly equivalent to an EPSG definition.
    # Resolve the metric name from that verified authoritative definition,
    # not the vendor label. The original label is retained in the receipt.
    official = CRS.from_epsg(code)
    name = re.sub(
        r"\s+\((?:ftUS|ft|US survey foot|foot|international foot)\)$",
        "",
        official.name,
        flags=re.I,
    )
    if name == official.name:
        raise ValueError(
            "No registered metric counterpart for source CRS "
            + source.name[:180]
        )
    try:
        target = CRS.from_user_input(name)
    except Exception as error:
        raise ValueError(
            "No registered metric counterpart for " + source.name[:180]
        ) from error
    code = target.to_epsg()
    if (
        not code
        or not target.equals(CRS.from_epsg(code), ignore_axis_order=True)
        or not all(abs(factor(a) - 1) < 1e-12 for a in target.axis_info)
    ):
        raise ValueError(
            "Metric counterpart is not an authoritative metre CRS: "
            + name[:180]
        )
    if source.is_projected:
        if (
            not target.is_projected
            or source.geodetic_crs != target.geodetic_crs
        ):
            raise ValueError("Metric counterpart changes horizontal datum.")
        left = source.coordinate_operation
        right = target.coordinate_operation
        if left.method_code != right.method_code:
            raise ValueError("Metric counterpart changes projection method.")

        def params(op):
            return {
                p.code: p.value * p.unit_conversion_factor for p in op.params
            }

        a, b = params(left), params(right)
        if set(a) != set(b):
            raise ValueError(
                "Metric counterpart changes projection parameters."
            )
        # A change of false origin is an affine translation only; no other
        # angular, scale or linear projection parameter may change.
        origin_codes = {"8806", "8807", "8816", "8817", "8826", "8827"}
        if any(
            not math.isclose(a[k], b[k], abs_tol=1e-10, rel_tol=1e-13)
            for k in a
            if k not in origin_codes
        ):
            raise ValueError(
                "Metric counterpart changes projection parameters."
            )
    elif (
        not target.is_vertical
        or source.datum != target.datum
        or target.axis_info[0].direction != "up"
    ):
        raise ValueError("Metric counterpart changes the vertical datum.")
    return target


@dataclass
class Lattice:
    source_horizontal: CRS
    source_vertical: CRS
    target_horizontal: CRS
    target_vertical: CRS
    output_crs: CRS
    factors: np.ndarray
    translation: np.ndarray
    transformer: object

    @property
    def changed(self):
        return (
            self.source_horizontal != self.target_horizontal
            or self.source_vertical != self.target_vertical
        )

    def evidence(self):
        return {
            "source_horizontal_epsg": self.source_horizontal.to_epsg(),
            "source_horizontal_crs": self.source_horizontal.name,
            "source_vertical_epsg": self.source_vertical.to_epsg(),
            "source_vertical_crs": self.source_vertical.name,
            "output_horizontal_epsg": self.target_horizontal.to_epsg(),
            "output_vertical_epsg": self.target_vertical.to_epsg(),
            "output_vertical_crs": self.target_vertical.name,
            "unit_factors_to_metre": self.factors.tolist(),
            "translation_m": self.translation.tolist(),
            "resampling": "none",
            "integer_point_records_preserved": True,
            "coordinate_normalization": "same-datum affine unit conversion"
            if self.changed
            else "native_metric",
        }

    def verify(self, source, target):
        if not self.changed:
            return
        x = np.asarray(source.x)
        y = np.asarray(source.y)
        z = np.asarray(source.z)
        tx, ty = (
            self.transformer.transform(x, y, errcheck=True)
            if self.transformer is not None
            else (x, y)
        )
        for actual, expected in (
            (target.x, tx),
            (target.y, ty),
            (target.z, z * self.factors[2]),
        ):
            if not np.allclose(np.asarray(actual), expected, rtol=0, atol=1e-6):
                raise ValueError(
                    "Metric lattice conversion differs from authoritative coordinate transform."
                )


def metric_lattice(header):
    crs, h, v = components(header)
    x = next(a for a in h.axis_info if a.direction == "east")
    y = next(a for a in h.axis_info if a.direction == "north")
    factors = np.array([factor(x), factor(y), factor(v.axis_info[0])])
    target_h = (
        h if np.all(np.abs(factors[:2] - 1) < 1e-12) else metric_counterpart(h)
    )
    target_v = v if abs(factors[2] - 1) < 1e-12 else metric_counterpart(v)
    changed = target_h != h or target_v != v
    output = (
        CompoundCRS(
            name=target_h.name + " + " + target_v.name,
            components=[target_h, target_v],
        )
        if changed
        else crs
    )
    transformer = None
    shift = np.zeros(3)
    if target_h != h:
        transformer = Transformer.from_crs(
            h, target_h, always_xy=True, allow_ballpark=False
        )
        center = (
            np.asarray(header.mins, dtype=float)
            + np.asarray(header.maxs, dtype=float)
        ) / 2
        tx, ty = transformer.transform(
            float(center[0]), float(center[1]), errcheck=True
        )
        shift[:2] = np.array([tx, ty]) - center[:2] * factors[:2]
        # Independently check all native bounding corners before reading
        # records; non-affine transformations are not accepted.
        for xx in (header.mins[0], header.maxs[0]):
            for yy in (header.mins[1], header.maxs[1]):
                expected = transformer.transform(
                    float(xx), float(yy), errcheck=True
                )
                if not np.allclose(
                    expected,
                    np.array([xx, yy]) * factors[:2] + shift[:2],
                    rtol=0,
                    atol=1e-6,
                ):
                    raise ValueError(
                        "Metric counterpart is not a verified affine unit conversion."
                    )
    return Lattice(
        h, v, target_h, target_v, output, factors, shift, transformer
    )
