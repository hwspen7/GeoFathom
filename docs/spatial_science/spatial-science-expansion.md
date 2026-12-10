# Native spatial science expansion

Four independently defined tools provide surface patch geometry, finite-radius
terrain horizon, empirical directional semivariance, and observed temporal
state persistence. Their native numerical fields support 36 new
scientific figure recipes. These are not palette variants. New default
figures are provided without changing historical default contracts.

Surface geometry averages the two native-center triangulations and records
their difference on an explicit half-cell shifted patch grid. Terrain horizon
uses eight discrete complete rays and a horizontal sky-view approximation.
Variograms retain pair counts and physical lag distances, without fitting
a covariance model. Persistence records actual acquisitions, not continuous
time or inferred intervening transitions.

Native figures use external geographic legends. Real geographic qualification
and independent measurement accuracy are separate from numerical fixtures.
The DEM tools are included in the geographic study protocol; variogram and
persistence require registered continuous or dated raster inputs.
