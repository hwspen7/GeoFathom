# Measured numerical accuracy corrections

Baseline: `739b0aab8e1cdaba1c3b7447c18d33446dec92b2`.
The new analytic tests first produced four failures on the baseline. The fixes
retain the original tolerances and add a fifth test for the terrain summary
fallback. These measurements concern numerical errors in controlled cases, not
independent real-region accuracy or model generalization.

| Controlled case | Before | After |
|---|---|---|
| Float32 DEM, 8000 m elevation, weak relief; east derivative | Maximum arithmetic error 0.00048828125 m/m | Exact agreement with rational stored-sample stencil in this fixture |
| Same DEM; terrain position index | Maximum arithmetic error 0.00115966796875 m | Exact rational stencil agreement in this fixture |
| Same DEM; slope | Maximum difference 0.0286494351 degrees from float64 stencil evaluation | Zero difference in this fixture |
| Same DEM; Laplacian curvature | Maximum difference 0.0020751953125 inverse metres from float64 stencil evaluation | Zero difference in this fixture |
| Late closely spaced valid dates, earlier missing date | Trend incorrectly became NoData | Slope 0.2000000000177636 versus analytic 0.2 |
| Two measurements with very large shared datum uncertainty | GLS result incorrectly became NoData | Expected fused value 10.4; random SD 0.00894427191; common uncertainty retained |

## Terrain

Promote stored Float32/integer samples before arithmetic. Compute Horn gradients
as weighted opposing-neighbor differences, TPI as the sum of center-relative
heights and second derivatives from differences. The numerical computation no
longer subtracts large accumulated absolute elevations unnecessarily. The CPU
fallback summary also promotes samples before arithmetic, matching the raster
product on the same stored values.

The reference for east gradient and TPI is Python Fraction arithmetic over the
actual stored Float32 samples. The source's original quantization is not undone.
Slope and curvature comparisons use float64 stencil evaluation. GPU execution
has not been newly qualified by this CPU change.

## Temporal fitting

Normalize the time coordinate separately for each actual observation mask.
Previously, a global time span could place all remaining observations almost at
one coordinate when early dates were missing. Forming the normal-equation
determinant then lost information. The local coordinate begins at the first
valid date and spans the valid dates; slope and standard error are converted
back to the original time unit.

Both independent/correlated random errors and shared-factor GLS use this policy.
The short-span stress fixture still has a conditional slope standard error of
about 70.71. Recovering its finite slope does not make that trend statistically
convincing; its large uncertainty must remain visible.

## Cross-sensor GLS

For independent random standard errors `sa`, `sb`, correlation `rho`, and
shared-factor loadings `x`, `y`, form the variance of the measurement contrast:

```text
D = (sa - sb)^2 + 2(1 - rho) sa sb + sum((y - x)^2)
weight_a = (sb(sb - rho sa) + sum(y(y - x))) / D
value = a + (1 - weight_a)(b - a)
```

A perfectly common factor cancels from the contrast exactly. Its contribution
is retained in the propagated output uncertainty. This avoids subtracting two
huge marginal variances and a huge covariance to recover a tiny contrast
variance. The conditioning check concerns the contrast rather than an irrelevant
common datum magnitude. Non-GLS product Jacobians remain unchanged.

## Evidence and reproduction

`validation/numerical-accuracy-correction-2026-12-01.json` records the baseline
comparison and verification results. The primary regression cases are in
`tests/geometry/test_numeric_accuracy.py` and are required by the product acceptance gate.

```sh
ORT_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest -q tests/geometry/test_numeric_accuracy.py tests/imagery/test_fusion_cube.py \
  tests/imagery/test_fusion_errors.py tests/terrain/test_terrain_professional.py \
  tests/terrain/test_terrain_gradient_unification.py
```

The existing independent numerical reference and workflow suites are also rerun.
This release does not promote the unqualified natural land-cover classifier or
substitute for independent survey, flood, vegetation or radar reference data.
