"""Physical product Jacobians and persistent cross-acquisition error factors.

Random product errors follow the supplied temporal correlation; named signed
loadings represent shared calibration, datum or survey errors. The two parts
are distinct and must not contain the same uncertainty twice.
"""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class BiasModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: dict
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verified(self):
        from .research_acquisition import _canonical

        if _canonical(self.model) != self.model_sha256:
            raise ValueError(
                "Calibration model checksum differs from fitted evidence."
            )
        m = self.model
        a, b = m.get("gain"), m.get("offset")
        c = np.asarray(m.get("coefficient_covariance"), float)
        root = np.asarray(m.get("error_factor"), float)
        bounds = np.asarray(m.get("fit_range"), float)
        if (
            type(a) not in (float, int)
            or type(b) not in (float, int)
            or not 0.1 <= a <= 10
            or not np.isfinite(b)
            or abs(b) > 1e6
        ):
            raise ValueError("Invalid fitted affine coefficients.")
        if (
            c.shape != (2, 2)
            or root.shape != (2, 2)
            or bounds.shape != (2,)
            or not np.isfinite(c).all()
            or not np.isfinite(root).all()
            or not np.isfinite(bounds).all()
            or bounds[0] >= bounds[1]
            or not np.allclose(c, root @ root.T, atol=1e-10, rtol=1e-8)
        ):
            raise ValueError(
                "Invalid fitted coefficient covariance or supported range."
            )
        if not m.get("reference_dataset_id") or not isinstance(
            m.get("check"), dict
        ):
            raise ValueError(
                "Calibration model lacks independent-check evidence."
            )
        return self

    @property
    def groups(self):
        return [
            "calib:" + self.model_sha256[:24] + ":" + str(i) for i in range(2)
        ]


def physical_product(a, b, sa, sb, kind, rho, first_factors, second_factors):
    from .fusion_cube import propagate
    # GLS weights use the full contemporaneous covariance, including shared
    # factors; the resulting random and persistent errors remain separate.
    if kind == 'gls':
        # Work in measurement contrasts. A common datum cancels exactly from
        # the weights, while remaining present in output uncertainty.
        den = (sa - sb) ** 2 + 2 * (1 - rho) * sa * sb
        numerator = sb * (sb - rho * sa)
        scale = sa * sa + sb * sb
        for group in first_factors.keys() | second_factors.keys():
            x = first_factors.get(group, 0.0)
            y = second_factors.get(group, 0.0)
            delta = y - x
            den = den + delta * delta
            scale = scale + delta * delta
            numerator = numerator + y * delta
        valid = (
            np.isfinite(a)
            & np.isfinite(b)
            & np.isfinite(den)
            & np.isfinite(numerator)
            & (sa > 0)
            & (sb > 0)
            & (den > 1e-12 * scale)
        )
        da = np.divide(
            numerator, den, out=np.full(a.shape, np.nan), where=valid
        )
        db = 1 - da
        value = a + db * (b - a)
    else:
        value, _ = propagate(a, b, sa, sb, kind, rho)
        valid = np.isfinite(value)
        if kind == 'ndvi':
            den = np.where(valid, a + b, 1.0)
            da = -2 * b / den**2
            db = 2 * a / den**2
        elif kind == 'radar_db_ratio':
            da = -10 / np.log(10) / np.where(valid, a, 1.0)
            db = 10 / np.log(10) / np.where(valid, b, 1.0)
        else:
            da = np.full(a.shape, -1.0)
            db = np.ones(a.shape)
    noise = np.hypot(da * sa + rho * db * sb, np.sqrt(1 - rho * rho) * db * sb)
    noise[~valid] = np.nan
    factors = {}
    variance = noise * noise
    for group in first_factors.keys() | second_factors.keys():
        first = first_factors.get(group, 0.0)
        loading = (
            first + db * (second_factors.get(group, 0.0) - first)
            if kind == 'gls'
            else da * first + db * second_factors.get(group, 0.0)
        )
        loading = np.where(valid, loading, np.nan)
        factors[group] = loading
        variance = variance + loading * loading
    return value, noise, factors, np.sqrt(variance)


def trend(values, random_sd, times, correlation, minimum, factors):
    """Bounded exact GLS using Woodbury for diagonal/correlated + low-rank C."""
    from .fusion_cube import temporal_gls

    if not factors:
        return temporal_gls(values, random_sd, times, correlation, minimum)
    n, h, w = values.shape
    y = values.reshape(n, -1)
    s = random_sd.reshape(n, -1)
    load = np.stack([a.reshape(n, -1) for a in factors.values()])
    valid = (
        np.isfinite(y)
        & np.isfinite(s)
        & (s > 0)
        & np.isfinite(load).all(axis=0)
    )
    patterns, ids = np.unique(
        np.packbits(valid.T, axis=1), axis=0, return_inverse=True
    )
    if (
        len(patterns) > 4096
        or sum(int(np.unpackbits(p)[:n].sum()) ** 3 for p in patterns)
        > 50_000_000
    ):
        raise ValueError(
            'Shared-error trend exceeds missingness/solve budget; reduce tile size.'
        )
    out = np.full((3, h * w), np.nan)
    out[2] = valid.sum(axis=0)
    t = np.asarray(times, float)
    for j, pattern in enumerate(patterns):
        ok = np.unpackbits(pattern)[:n].astype(bool)
        if ok.sum() < minimum:
            continue
        local_t = t[ok] - t[ok][0]
        span = local_t[-1]
        local_t = local_t / span
        ri = np.linalg.inv(correlation[np.ix_(ok, ok)])
        positions = np.flatnonzero(ids == j)
        for start in range(0, len(positions), 128):
            pos = positions[start : start + 128]
            sd = s[np.ix_(ok, pos)]
            z = y[np.ix_(ok, pos)]
            z = (z - z[:1]) / sd
            # All arrays are pixel-major for bounded batched solves.
            raw = load[:, ok][:, :, pos]
            # The intercept absorbs a constant loading from each independent
            # factor. Centering leaves every temporal contrast covariance
            # unchanged and prevents cancellation from large common datum bias.
            raw = raw - raw[:, :1, :]
            u = (raw / sd[None]).transpose(2, 1, 0)
            riu = np.einsum('ij,pjk->pik', ri, u)
            middle = np.eye(len(factors))[None] + np.einsum(
                'pni,pnj->pij', u, riu
            )

            def apply(x):
                rx = ri @ x
                rhs = np.einsum('pnk,np->pk', u, rx)
                coef = np.linalg.solve(middle, rhs[..., None])[..., 0]
                return rx - np.einsum('pnk,pk->np', riu, coef)

            x0 = 1 / sd
            x1 = local_t[:, None] / sd
            r0, r1, rz = apply(x0), apply(x1), apply(z)
            a00 = np.sum(x0 * r0, axis=0)
            a01 = np.sum(x0 * r1, axis=0)
            a11 = np.sum(x1 * r1, axis=0)
            b0 = np.sum(x0 * rz, axis=0)
            b1 = np.sum(x1 * rz, axis=0)
            det = a00 * a11 - a01 * a01
            good = det > 1e-12 * a00 * a11
            out[0, pos[good]] = (a00 * b1 - a01 * b0)[good] / det[good] / span
            out[1, pos[good]] = np.sqrt(a00[good] / det[good]) / span
    return out.reshape(3, h, w)
