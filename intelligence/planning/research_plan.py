"""Typed, bounded scientific plans. Model output is data, never executable code."""

import json
from typing import Literal
from .research_figure_catalog import REGISTRY, DEFAULTS, PROFESSIONAL_DEFAULTS, resolved_specs
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from geometry.measure import measure_geometry
from storage.database import _connect, _required_project, StorageError
from orchestration.reproducibility import canonical_hash


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class SpectralBands(Strict):
    index: Literal["ndvi", "ndwi"]
    first_band: int = Field(ge=1, le=64)
    second_band: int = Field(ge=1, le=64)

    @model_validator(mode="after")
    def distinct(self):
        if self.first_band == self.second_band:
            raise ValueError("Spectral bands must be distinct.")
        return self


class OpticalConfig(Strict):
    bands: dict[
        Literal["blue", "green", "red", "nir", "swir1", "swir2", "rededge"], int
    ] = Field(min_length=2, max_length=7)
    reflectance_confirmed: bool
    qa_band: int | None = Field(default=None, ge=1, le=64)
    qa_scheme: Literal["sentinel_clear", "landsat_clear", "binary"] | None = (
        None
    )
    clear_attested: bool = False

    @model_validator(mode="after")
    def approved(self):
        values = list(self.bands.values())
        if (
            not self.reflectance_confirmed
            or any(not 1 <= v <= 64 for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(
                "Confirm physical reflectance and choose distinct band roles."
            )
        if (
            (self.qa_band is None) != (self.qa_scheme is None)
            or self.qa_band in values
            or (self.qa_band is None and not self.clear_attested)
        ):
            raise ValueError(
                "Choose a separate QA band and scheme, or explicitly attest pre-screened clear imagery."
            )
        return self


class RasterScienceConfig(Strict):
    mode: Literal["categorical", "continuous", "timeseries", "multiband"]
    bands: list[int] = Field(min_length=1, max_length=24)
    unit: str = Field(min_length=1, max_length=40)
    semantics_confirmed: bool
    times_days: list[float] = Field(default_factory=list, max_length=24)
    wavelengths_nm: list[float] = Field(default_factory=list, max_length=24)

    @model_validator(mode="after")
    def approved(self):
        if (
            not self.semantics_confirmed
            or not self.unit.strip()
            or len(set(self.bands)) != len(self.bands)
            or not all(1 <= x <= 64 for x in self.bands)
        ):
            raise ValueError(
                "Confirm raster meaning, units and distinct band identities."
            )
        if self.mode == "categorical" and len(self.bands) != 1:
            raise ValueError("Categorical map requires one class band.")
        if self.mode == "continuous" and len(self.bands) > 2:
            raise ValueError("Continuous science accepts one or two bands.")
        if self.mode == "timeseries":
            if (
                len(self.bands) < 4
                or len(self.times_days) != len(self.bands)
                or any(
                    b <= a for a, b in zip(self.times_days, self.times_days[1:])
                )
                or any(abs(t) > 1e7 for t in self.times_days)
            ):
                raise ValueError(
                    "Timeseries requires 4–24 ordered bands with strictly increasing acquisition days."
                )
        elif self.times_days:
            raise ValueError("Acquisition days apply only to timeseries mode.")
        if self.wavelengths_nm and (
            self.mode != "multiband"
            or len(self.wavelengths_nm) != len(self.bands)
            or any(x <= 0 or x > 1e6 for x in self.wavelengths_nm)
            or any(
                b <= a
                for a, b in zip(self.wavelengths_nm, self.wavelengths_nm[1:])
            )
        ):
            raise ValueError(
                "Wavelengths require ordered positive nanometres for each multiband input."
            )
        return self


class ResearchContext(Strict):
    area: dict | None = None
    feature_id: str | None = Field(default=None, max_length=100)
    image_id: str | None = Field(default=None, max_length=100)
    separate_building_image: bool = False
    building_image_id: str | None = Field(default=None, max_length=100)
    dem_id: str | None = Field(default=None, max_length=100)
    after_image_id: str | None = Field(default=None, max_length=100)
    dem_meters_confirmed: bool = False
    spectral_bands: SpectralBands | None = None
    optical_config: OpticalConfig | None = None
    optical_period_composite_confirmed: bool = False
    raster_config: RasterScienceConfig | None = None
    cloud_id: str | None = Field(default=None, max_length=36)
    reference_cloud_id: str | None = Field(default=None, max_length=36)
    full_image_spectral_confirmed: bool = False
    model_ids: list[str] = Field(default_factory=list, max_length=4)
    reference_layer_id: str | None = Field(default=None, max_length=100)
    reference_complete_confirmed: bool = False
    holdout_unused_confirmed: bool = False
    network_layer_id: str | None = Field(default=None, max_length=100)
    network_topology_confirmed: bool = False
    max_pixels: int = Field(default=16_777_216, ge=1, le=100_000_000)
    memory_mb: int = Field(default=64, ge=16, le=512)

    @model_validator(mode="after")
    def valid_context(self):
        if (self.area is None) == (self.feature_id is None):
            raise ValueError(
                "Provide exactly one drawn AOI or saved project feature."
            )
        if len(set(self.model_ids)) != len(self.model_ids):
            raise ValueError("Model choices must be distinct.")
        if self.reference_cloud_id and self.reference_cloud_id == self.cloud_id:
            raise ValueError(
                "Choose distinct source and reference point clouds."
            )
        if self.building_image_id and not self.separate_building_image:
            raise ValueError(
                "Explicitly enable separate building image binding."
            )
        if self.building_image_id and self.building_image_id in (
            self.image_id,
            self.after_image_id,
        ):
            raise ValueError(
                "Separate building and optical raster bindings require distinct assets."
            )
        if self.after_image_id and self.after_image_id == self.image_id:
            raise ValueError("Choose distinct before and after images.")
        return self


class Empty(Strict):
    pass


class SpatialArgs(Strict):
    relation: Literal[
        "intersects", "within", "contains", "touches", "crosses"
    ] = "intersects"
    limit: int = Field(default=200, ge=1, le=500)


class TopologyArgs(Strict):
    minimum_area_m2: float = Field(default=0.01, ge=0, le=1_000_000)
    max_issues: int = Field(default=100, ge=1, le=500)


class TerrainArgs(Strict):
    gradient_method: Literal["horn", "zevenbergen_thorne"] = "horn"


class SpectralArgs(Strict):
    threshold: float = Field(default=0.2, gt=0, le=1)


class BuildingArgs(Strict):
    strategy: Literal["single", "ensemble", "auto"] = "auto"
    model_index: int | None = Field(default=None, ge=0, le=3)
    probability_threshold: float = Field(default=0.5, gt=0, lt=1)
    minimum_area_m2: float = Field(default=4.0, ge=0, le=100_000)
    instance_mode: Literal["connected", "watershed", "adaptive", "graph"] = (
        "watershed"
    )


class StatsArgs(Strict):
    source_step: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")


class BuildingTerrainArgs(StatsArgs):
    buffer_m: float = Field(default=15.0, ge=1, le=100)
    limit: int = Field(default=20, ge=1, le=50)


class ReferenceArgs(StatsArgs):
    iou_threshold: float = Field(default=0.5, ge=0.1, le=0.95)


class AutocorrelationArgs(Strict):
    permutations: int = Field(default=99, ge=19, le=999)
    seed: int = Field(default=42, ge=0, le=2147483647)
    neighborhood: Literal["rook", "queen"] = "rook"


class ComparisonArgs(StatsArgs):
    comparison_step: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")


class MorphologyArgs(Strict):
    gradient_method: Literal["horn", "zevenbergen_thorne"] = "horn"


class ConditioningArgs(Strict):
    conditioning: Literal["fill", "breach"] = "fill"


class FlowArgs(Strict):
    routing: Literal["d8", "dinf", "mfd"] = "d8"
    conditioning: Literal["none", "fill", "breach"] = "none"
    mfd_exponent: float = Field(default=1.1, ge=0.5, le=8.0)

    @model_validator(mode="after")
    def active_parameter(self):
        if self.routing != "mfd" and self.mfd_exponent != 1.1:
            raise ValueError("MFD exponent is only applicable to MFD routing.")
        return self


class DrainageArgs(Strict):
    conditioning: Literal["none", "fill", "breach"] = "none"
    stream_cells: int = Field(default=100, ge=1, le=250000)
    order_scheme: Literal["strahler", "shreve"] = "strahler"


class MultiscaleArgs(Strict):
    radii: list[int] = Field(
        default_factory=lambda: [1, 2, 4], min_length=2, max_length=4
    )

    @model_validator(mode="after")
    def ordered(self):
        if self.radii != sorted(set(self.radii)) or not all(
            1 <= r <= 4 for r in self.radii
        ):
            raise ValueError(
                "Choose distinct increasing neighborhood radii from 1 to 4."
            )
        return self


class TerrainUncertaintyArgs(Strict):
    sigma_m: float = Field(default=0.5, gt=0, le=100)
    samples: int = Field(default=32, ge=20, le=128)
    seed: int = Field(default=42, ge=0, le=2147483647)
    error_model: Literal["independent", "common_offset", "gaussian_spatial"] = (
        "independent"
    )
    correlation_length_m: float = Field(default=10.0, gt=0, le=100000)

    @model_validator(mode="after")
    def active_length(self):
        if (
            self.error_model != "gaussian_spatial"
            and self.correlation_length_m != 10.0
        ):
            raise ValueError(
                "Correlation length applies only to spatial Gaussian error."
            )
        return self


class HydrologySensitivityArgs(DrainageArgs):
    mfd_exponent: float = Field(default=1.1, ge=0.5, le=8.0)

    @model_validator(mode="after")
    def active_scheme(self):
        if self.order_scheme != "strahler":
            raise ValueError(
                "Channel hierarchy is not computed in routing sensitivity."
            )
        return self


OpticalIndex = Literal[
    "ndvi",
    "evi",
    "evi2",
    "savi",
    "msavi2",
    "osavi",
    "gndvi",
    "ndwi",
    "mndwi",
    "ndmi",
    "nbr",
    "nbr2",
    "bsi",
    "ndsi",
    "ndre",
]


class OpticalProfileArgs(Strict):
    index: OpticalIndex = "ndvi"
    threshold: float = Field(default=0.3, ge=-10, le=10)
    soil_l: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def active_soil(self):
        if self.index != "savi" and self.soil_l != 0.5:
            raise ValueError("Soil L applies only to SAVI.")
        return self


class OpticalChangeArgs(Strict):
    index: OpticalIndex = "ndvi"
    change_threshold: float = Field(default=0.1, gt=0, le=10)
    soil_l: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def active_soil(self):
        if self.index != "savi" and self.soil_l != 0.5:
            raise ValueError("Soil L applies only to SAVI.")
        return self


class LandscapeArgs(Strict):
    connectivity: Literal[4, 8] = 4


class RasterSpatialArgs(Strict):
    statistic: Literal["global_moran", "global_geary"] = "global_moran"
    permutations: int = Field(default=99, ge=19, le=999)
    seed: int = Field(default=42, ge=0, le=2147483647)
    neighborhood: Literal["rook", "queen"] = "rook"


class RasterTrendArgs(Strict):
    slope_threshold: float = Field(default=0.0, ge=0, le=1e9)


class SeasonalBreakArgs(Strict):
    min_segment: int = Field(default=6, ge=6, le=12)
    period: float = Field(default=365.25, gt=0, le=1e6)
    bic_threshold: float = Field(default=6.0, ge=0, le=100)


class RunoffScenarioArgs(Strict):
    rainfall_mm: float = Field(ge=0, le=2000)
    curve_number: float = Field(ge=1, le=100)
    conditioning: Literal["none", "fill", "breach"] = "fill"


class HandArgs(Strict):
    stream_cells: int = Field(default=100, ge=1, le=250000)
    height_threshold_m: float = Field(default=2.0, ge=0, le=1000)
    conditioning: Literal["none", "fill", "breach"] = "fill"


class CloudGeometryArgs(Strict):
    neighbors: int = Field(default=16, ge=3, le=64)


class CloudCanopyArgs(Strict):
    cell_size_m: float = Field(default=2.0, ge=0.1, le=1000)
    max_ground_edge_m: float = Field(default=10.0, ge=0.1, le=1000)
    height_threshold_m: float = Field(default=2.0, ge=0, le=200)


class CloudChangeArgs(Strict):
    cell_size_m: float = Field(default=2.0, ge=0.1, le=1000)


class SpatialFoldArgs(Strict):
    block_cells: int = Field(default=16, ge=2, le=256)
    folds: int = Field(default=3, ge=3, le=5)
    buffer_cells: int = Field(default=1, ge=0, le=16)


class LandcoverArgs(SpatialFoldArgs):
    classifier: Literal["random_forest", "nearest_centroid"] = "random_forest"
    trees: int = Field(default=64, ge=16, le=128, strict=True)
    max_depth: int = Field(default=16, ge=2, le=24, strict=True)
    min_leaf: int = Field(default=3, ge=1, le=100, strict=True)
    max_training_cells: int = Field(
        default=12000, ge=200, le=50000, strict=True
    )
    seed: int = Field(default=42, ge=0, le=2147483647, strict=True)


class TerrainOpticalArgs(SpatialFoldArgs):
    common_terrain_support: bool = False
    index: OpticalIndex = "ndvi"
    predictor: Literal["elevation", "slope", "log_flow"] = "elevation"
    soil_l: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def active_soil(self):
        if self.index != "savi" and self.soil_l != 0.5:
            raise ValueError("Soil L applies only to SAVI.")
        return self


class CoherenceArgs(Strict):
    radius: int = Field(default=2, ge=1, le=8)
    min_samples: int = Field(default=9, ge=3, le=289)

    @model_validator(mode="after")
    def support(self):
        if self.min_samples > (2 * self.radius + 1) ** 2:
            raise ValueError("Coherence minimum exceeds neighborhood size.")
        return self


class FusionArgs(Strict):
    correlation: float = Field(default=0.0, gt=-1, lt=1)


class KrigingArgs(Strict):
    range_m: float = Field(gt=0, le=1e7)
    sill: float = Field(gt=0, le=1e12)
    nugget_ratio: float = Field(default=0.05, ge=0, le=100.0)


class SpatialErrorArgs(Strict):
    lambda_bound: float = Field(default=0.9, gt=0, le=0.99)


class HotspotArgs(Strict):
    statistic: Literal["local_moran", "getis_gi_star"] = "getis_gi_star"
    permutations: int = Field(default=99, ge=19, le=999)
    seed: int = Field(default=42, ge=0, le=2147483647)
    alpha: float = Field(default=0.05, gt=0, lt=1)


class ForecastArgs(Strict):
    horizon: float = Field(default=30.0, gt=0, le=3650)
    minimum_observations: int = Field(default=4, ge=3, le=22)


class TemporalInferenceArgs(Strict):
    permutations: int = Field(default=99, ge=19, le=999)
    block_length: int = Field(default=3, ge=2, le=8)
    seed: int = Field(default=42, ge=0, le=2147483647)
    alpha: float = Field(default=0.05, gt=0, lt=1)


class DiffusiveWaveArgs(Strict):
    rainfall_mm: float = Field(ge=0, le=1000)
    runoff_timing: Literal["uniform_effective", "cumulative_scs"] = (
        "uniform_effective"
    )
    rainfall_weights: list[float] | None = Field(
        default=None, min_length=1, max_length=48
    )

    @model_validator(mode="after")
    def storm_shape(self):
        if self.rainfall_weights is not None:
            import math

            if (
                self.runoff_timing != "cumulative_scs"
                or any(
                    not math.isfinite(x) or x < 0 for x in self.rainfall_weights
                )
                or sum(self.rainfall_weights) <= 0
            ):
                raise ValueError(
                    "Rainfall weights require cumulative SCS, finite nonnegative equal-duration bins and positive total."
                )
        return self

    curve_number: float = Field(ge=1, le=100)
    duration_s: float = Field(default=3600.0, ge=1, le=86400)
    manning_n: float = Field(default=0.04, ge=0.01, le=0.5)
    steps: int = Field(default=100, ge=10, le=2000)
    wet_threshold_m: float = Field(default=0.05, gt=0, le=10)
    refinement_tolerance_m: float = Field(default=0.01, gt=0, le=1)


class CloudRegistrationArgs(Strict):
    max_distance_m: float = Field(default=2.0, gt=0, le=1000)
    trim_fraction: float = Field(default=0.8, ge=0.5, le=1)
    max_iterations: int = Field(default=60, ge=1, le=100)
    tolerance_m: float = Field(default=1e-5, ge=1e-9, le=1)


class CloudCovarianceArgs(Strict):
    cell_size_m: float = Field(default=2.0, ge=0.1, le=1000)
    neighbors: int = Field(default=16, ge=3, le=64)
    radius_m: float = Field(default=2.0, ge=0.001, le=1000)
    half_depth_m: float = Field(default=3.0, ge=0.001, le=1000)
    horizontal_sigma_m: float = Field(ge=0, le=1000)
    vertical_sigma_m: float = Field(ge=0, le=1000)
    registration_sigma_m: float = Field(ge=0, le=1000)
    minimum_neighbors: int = Field(default=5, ge=3, le=1000)


class CloudStreamArgs(Strict):
    tile_width_m: float = Field(default=10.0, ge=0.001, le=1000)
    radius_m: float = Field(default=2.0, ge=0.001, le=1000)

    @model_validator(mode="after")
    def check_radius(self):
        if self.radius_m > self.tile_width_m:
            raise ValueError("Radius must not exceed tile width.")
        return self


class HorizonArgs(Strict):
    radius_cells: int = Field(default=8, ge=1, le=16)


class VariogramArgs(Strict):
    max_lag: int = Field(default=12, ge=1, le=32)


class PersistenceArgs(Strict):
    threshold: float = Field(default=0.0, ge=-1e12, le=1e12)
    direction: Literal["at_or_above", "at_or_below"] = "at_or_above"


TOOLS = {
    "terrain_surface_geometry": (
        Empty,
        "Estimate native four-center surface patch areas using two triangulations, including diagonal sensitivity and nonplanarity.",
    ),
    "terrain_horizon": (
        HorizonArgs,
        "Finite-radius eight-direction terrain horizon and horizontal sky-view approximation; not solar irradiance.",
    ),
    "raster_variogram": (
        VariogramArgs,
        "Exact empirical directional semivariograms at native physical offsets and local directional semivariance; no fitted covariance.",
    ),
    "raster_temporal_persistence": (
        PersistenceArgs,
        "Observed threshold occupancy, state transitions and consecutive acquisition persistence; no inferred intervening states.",
    ),
    "lidar_registration": (
        CloudRegistrationArgs,
        "Trimmed rigid ICP with initial approximate alignment; diagnostic residuals, not control-point accuracy.",
    ),
    "lidar_covariance_change": (
        CloudCovarianceArgs,
        "Anisotropic normal-change covariance and BY adjustment on supported cores; explicit instrument and registration uncertainty.",
    ),
    "lidar_stream_radius": (
        CloudStreamArgs,
        "Disk-backed LAS/LAZ native AOI exact radius neighborhoods with complete tile halos; up to 10 million points.",
    ),
    "hydrology_diffusive_wave": (
        DiffusiveWaveArgs,
        "Closed-domain 2-D Manning diffusive-wave runoff screening, conservative flux and coarse/fine numerical sensitivity; not operational inundation forecasting.",
    ),
    "distributed_runoff": (
        Empty,
        "Native ordered rainfall-depth mm and curve-number bands; cellwise NRCS effective runoff volume. No routing.",
    ),
    "sar_coherence": (
        CoherenceArgs,
        "Sample complex SAR coherence; ordered bands master real, master imaginary, slave real, slave imaginary, operator-confirmed co-registration.",
    ),
    "hyperspectral_absorption": (
        Empty,
        "Continuum absorption depth for calibrated reflectance with operator-supplied wavelength metadata.",
    ),
    "sensor_fusion": (
        FusionArgs,
        "GLS same-quantity fusion: ordered bands estimate A, estimate B, standard deviation A, standard deviation B; supplied correlation.",
    ),
    "raster_kriging": (
        KrigingArgs,
        "Ordinary exponential-covariance kriging, band 1 finite target template and band 2 sparse observations; conditional uncertainty and leave-one-out.",
    ),
    "spatial_error_model": (
        SpatialErrorArgs,
        "Gaussian spatial-error regression, first band response, remaining bands predictors, rook adjacency; fitted not held-out.",
    ),
    "raster_local_hotspots": (
        HotspotArgs,
        "Local Moran or Gi-star permutation inference with BY multiple-testing adjustment.",
    ),
    "raster_forecast": (
        ForecastArgs,
        "Linear trend forecast and expanding-window strictly future hindcast against persistence.",
    ),
    "raster_temporal_inference": (
        TemporalInferenceArgs,
        "Circular moving-block residual bootstrap trend inference with BY correction, regular dates.",
    ),
    "terrain_optical_association": (
        TerrainOpticalArgs,
        "Native aligned DEM and optical index association, with spatially blocked buffered predictive validation.",
    ),
    "landcover_classification": (
        LandcoverArgs,
        "Spatially buffered random-forest or explicit nearest-centroid classification, training-only stratified sampling, out-of-fold confusion and probability diagnostics; not independent geographic accuracy.",
    ),
    "lidar_quality": (
        Empty,
        "Project-scoped point-cloud AOI quality, duplicate counts and elevation distribution.",
    ),
    "lidar_geometry": (
        CloudGeometryArgs,
        "Local PCA point-cloud geometry and roughness on identifiable neighborhoods.",
    ),
    "lidar_canopy": (
        CloudCanopyArgs,
        "Ground-normalized canopy return distribution using a separate ground cloud and bounded TIN support.",
    ),
    "lidar_surface_change": (
        CloudChangeArgs,
        "Paired native cloud median XY-cell surface differences and common-area volumes.",
    ),
    "hydrology_runoff_scenario": (
        RunoffScenarioArgs,
        "Assumed uniform event rainfall and curve-number runoff generation and local terminal volume conservation. Not a forecast or hydraulic model.",
    ),
    "hydrology_hand": (
        HandArgs,
        "D8 drainage-relative height and low-height screening on conditioned DEM; not predicted inundation.",
    ),
    "landscape_metrics": (
        LandscapeArgs,
        "Class composition, patch connectivity, density, largest patch, internal edge and Shannon diversity on native labels.",
    ),
    "landcover_transition": (
        Empty,
        "Exact categorical before/after transition matrix on aligned native class maps.",
    ),
    "landcover_agreement": (
        Empty,
        "Confusion matrix and kappa against operator-designated comparison map; not independently certified accuracy.",
    ),
    "raster_spatial_stat": (
        RasterSpatialArgs,
        "Global Moran I or Geary C with seeded random-label permutation inference.",
    ),
    "raster_association": (
        Empty,
        "Descriptive Pearson association on two continuous bands with common native support.",
    ),
    "raster_trend": (
        RasterTrendArgs,
        "OLS and Theil-Sen per-day trends on 4–24 dated native bands, with descriptive change thresholds.",
    ),
    "raster_seasonal_break": (
        SeasonalBreakArgs,
        "Seasonal harmonic structural break screening with explicit period and BIC penalty.",
    ),
    "optical_profile": (
        OpticalProfileArgs,
        "Native AOI calibrated optical index distribution and above-threshold area for vegetation, water, moisture, snow, bare soil and burn screening.",
    ),
    "optical_change": (
        OpticalChangeArgs,
        "Paired calibrated optical index change on exactly aligned native grids with common quality support.",
    ),
    "terrain_multiscale": (
        MultiscaleArgs,
        "Compare native TRI and TPI at multiple neighborhood radii using identical valid centers.",
    ),
    "terrain_uncertainty": (
        TerrainUncertaintyArgs,
        "Seeded Gaussian DEM error propagation to AOI mean slope: independent, common-offset or spatially correlated.",
    ),
    "hydrology_sensitivity": (
        HydrologySensitivityArgs,
        "Compare D8, D-infinity and MFD on identical conditioned support; log-accumulation difference and threshold mask IoU.",
    ),
    "terrain_morphology": (
        MorphologyArgs,
        "Native DEM slope, circular aspect, TRI, TPI and elevation Laplacian on complete 3x3 neighborhoods.",
    ),
    "hydrology_conditioning": (
        ConditioningArgs,
        "Compare unconditioned and filled or breached DEM terminal cells; never alter source elevations.",
    ),
    "hydrology_flow": (
        FlowArgs,
        "D8, D-infinity or MFD contributing area with terminal mass-conservation checks; not runoff or discharge.",
    ),
    "hydrology_network": (
        DrainageArgs,
        "D8 channel length and Strahler or Shreve hierarchy plus dominant terminal watershed; upstream outside AOI unknown.",
    ),
    "measure": (Empty, "Measure the trusted AOI in geodesic square meters."),
    "spatial_select": (
        SpatialArgs,
        "Select saved project features by exact spatial relation to AOI.",
    ),
    "topology_qa": (
        TopologyArgs,
        "Inspect project geometry topology inside AOI without repair.",
    ),
    "terrain_summary": (
        TerrainArgs,
        "Calculate DEM elevation and slope within AOI; requires confirmed meter elevations.",
    ),
    "spectral_index": (
        SpectralArgs,
        "Classify confirmed NDVI/NDWI bands over the entire selected image, not just AOI.",
    ),
    "spectral_change": (
        SpectralArgs,
        "Compare matching confirmed bands on before/after full images.",
    ),
    "building_extraction": (
        BuildingArgs,
        "Extract candidate footprints inside AOI from approved installed models.",
    ),
    "building_statistics": (
        StatsArgs,
        "Measure retained candidate footprints from a building_extraction dependency.",
    ),
    "spatial_statistics": (
        StatsArgs,
        "Summarize selected project features from a spatial_select dependency.",
    ),
    "building_terrain": (
        BuildingTerrainArgs,
        "Measure surrounding DEM slope in bounded metric buffers of extracted candidates; requires building dependency and confirmed DEM.",
    ),
    "building_reference_validation": (
        ReferenceArgs,
        "Compare extracted footprints with an explicitly approved complete reference polygon layer using one-to-one IoU matching.",
    ),
    "terrain_sensitivity": (
        Empty,
        "Compare Horn and Zevenbergen-Thorne slopes on the same approved DEM and AOI.",
    ),
    "terrain_autocorrelation": (
        AutocorrelationArgs,
        "Global Moran I with seeded permutation inference on native AOI DEM cells; no resampling.",
    ),
    "network_topology": (
        Empty,
        "Analyze the approved pre-noded network layer, using whole edges intersecting the AOI.",
    ),
    "building_sensitivity": (
        ComparisonArgs,
        "Compare two verified building extractions on the same source and AOI; quantify footprint agreement, not independent accuracy.",
    ),
}

# Only verified, tool-specific numerical metrics can control a branch.
GATE_METRICS = {
    "terrain_surface_geometry": {
        "surface_area_m2",
        "surface_to_plan_ratio",
        "mean_diagonal_difference_m2",
    },
    "terrain_horizon": {
        "mean_sky_view_fraction",
        "mean_maximum_horizon_deg",
        "horizon_pixels",
    },
    "raster_variogram": {"lag_one_mean_semivariance", "total_pairs"},
    "raster_temporal_persistence": {
        "mean_observed_occupancy",
        "ever_selected_pixels",
        "persistent_pixels",
        "total_state_transitions",
    },
    "lidar_registration": {
        "inlier_fraction",
        "before_rmse_m",
        "after_rmse_m",
        "inlier_rmse_m",
    },
    "lidar_covariance_change": {"tested_cores", "fdr_significant_cores"},
    "lidar_stream_radius": {
        "input_points",
        "occupied_tiles",
        "mean_neighbors",
        "directed_neighbor_pairs",
    },
    "hydrology_diffusive_wave": {
        "generated_volume_m3",
        "stored_volume_m3",
        "mass_residual_m3",
        "maximum_final_depth_m",
        "wet_area_m2",
        "refinement_mean_absolute_depth_m",
        "refinement_target_met",
    },
    "distributed_runoff": {
        "rainfall_volume_m3",
        "runoff_volume_m3",
        "runoff_fraction",
        "runoff_mean_mm",
    },
    "sar_coherence": {"coherence_mean", "coherence_output_pixels"},
    "hyperspectral_absorption": {"absorption_mean", "absorption_output_pixels"},
    "sensor_fusion": {"fused_mean", "uncertainty_mean"},
    "raster_kriging": {"prediction_mean", "uncertainty_mean", "loo_rmse"},
    "spatial_error_model": {"lambda", "rmse", "aic"},
    "raster_local_hotspots": {"significant_pixels", "significant_fraction"},
    "raster_forecast": {"forecast_mean", "hindcast_rmse", "hindcast_skill"},
    "raster_temporal_inference": {"significant_pixels", "significant_fraction"},
    "terrain_optical_association": {
        "pearson_r",
        "r_squared",
        "cv_rmse",
        "baseline_rmse",
        "cv_skill",
    },
    "landcover_classification": {
        "overall_accuracy",
        "macro_recall",
        "macro_f1",
        "mean_iou",
        "majority_baseline_accuracy",
    },
    "lidar_quality": {"input_points", "unique_points", "median_z_m"},
    "lidar_geometry": {
        "valid_neighborhoods",
        "mean_roughness_m",
        "mean_planarity",
    },
    "lidar_canopy": {"supported_returns", "return_fraction_above_threshold"},
    "lidar_surface_change": {
        "shared_cells",
        "net_volume_m3",
        "gain_volume_m3",
        "loss_volume_m3",
    },
    "hydrology_runoff_scenario": {
        "runoff_depth_mm",
        "generated_runoff_volume_m3",
        "runoff_fraction",
        "runoff_volume_residual_m3",
    },
    "hydrology_hand": {
        "supported_pixels",
        "low_relative_height_fraction",
        "low_relative_height_area_m2",
    },
    "landscape_metrics": {
        "class_count",
        "patch_count",
        "largest_patch_fraction",
        "shannon_diversity",
        "patch_density_per_km2",
    },
    "landcover_transition": {"changed_fraction", "changed_pixels"},
    "landcover_agreement": {"overall_accuracy", "kappa"},
    "raster_spatial_stat": {"observed", "p_two_sided"},
    "raster_association": {"pearson_r", "r_squared"},
    "raster_trend": {
        "ols_mean_per_day",
        "sen_mean_per_day",
        "increasing_pixels",
        "decreasing_pixels",
    },
    "raster_seasonal_break": {
        "break_fraction",
        "break_pixels",
        "eligible_pixels",
    },
    "optical_profile": {
        "index_mean",
        "index_sd",
        "selected_fraction",
        "selected_area_m2",
        "valid_fraction",
    },
    "optical_change": {
        "mean_change",
        "mean_absolute_change",
        "gain_pixels",
        "loss_pixels",
        "valid_fraction",
    },
    "terrain_multiscale": {"common_pixels", "tri_scale_difference_m"},
    "terrain_uncertainty": {
        "slope_sd_deg",
        "slope_low_deg",
        "slope_high_deg",
        "mean_mc_standard_error_deg",
    },
    "hydrology_sensitivity": {
        "maximum_log1p_difference",
        "minimum_threshold_iou",
    },
    "terrain_morphology": {
        "mean_slope_deg",
        "mean_tri_m",
        "mean_tpi_m",
        "mean_laplacian_per_m",
        "aspect_resultant",
        "gradient_pixels",
    },
    "hydrology_conditioning": {
        "before_terminal_cells",
        "after_terminal_cells",
        "conditioned_cells",
        "fill_volume_m3",
        "unresolved_pits",
        "excavation_volume_m3",
    },
    "hydrology_flow": {
        "maximum_contributing_area_m2",
        "terminal_cells",
        "conservation_error_cells",
    },
    "hydrology_network": {
        "channel_cells",
        "channel_length_m",
        "dominant_basin_fraction",
        "maximum_channel_order",
    },
    "measure": {"area_m2", "perimeter_m"},
    "spatial_select": {"matching_features", "returned_features"},
    "topology_qa": {"issue_count", "checked_features"},
    "terrain_summary": {"mean_slope_deg", "maximum_slope_deg", "valid_pixels"},
    "building_extraction": {
        "candidate_count",
        "mean_disagreement",
        "high_disagreement_fraction",
    },
    "building_reference_validation": {"f1", "precision", "recall", "matched"},
    "building_statistics": {
        "retained_candidates",
        "retained_candidate_coverage_fraction",
    },
    "spectral_index": {"classified_pixels", "valid_pixels"},
    "spectral_change": {"gain_pixels", "loss_pixels", "valid_pixels"},
    "terrain_sensitivity": {"absolute_mean_slope_difference_deg"},
    "terrain_autocorrelation": {"moran_i", "p_two_sided"},
    "network_topology": {"weak_components", "edges", "nodes"},
    "building_sensitivity": {"union_iou", "candidate_count_difference"},
}


class Condition(Strict):
    source_step: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    metric: str = Field(min_length=1, max_length=80)
    operator: Literal["lt", "le", "gt", "ge", "eq", "ne"]
    threshold: float = Field(ge=-1e15, le=1e15)


class Step(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    tool: Literal[
        "measure",
        "spatial_select",
        "topology_qa",
        "terrain_summary",
        "spectral_index",
        "spectral_change",
        "building_extraction",
        "building_statistics",
        "spatial_statistics",
        "building_terrain",
        "building_reference_validation",
        "terrain_sensitivity",
        "terrain_autocorrelation",
        "network_topology",
        "building_sensitivity",
        "terrain_morphology",
        "hydrology_conditioning",
        "hydrology_flow",
        "hydrology_network",
        "terrain_multiscale",
        "terrain_uncertainty",
        "hydrology_sensitivity",
        "optical_profile",
        "optical_change",
        "landscape_metrics",
        "landcover_transition",
        "landcover_agreement",
        "raster_spatial_stat",
        "raster_association",
        "raster_trend",
        "raster_seasonal_break",
        "hydrology_runoff_scenario",
        "hydrology_hand",
        "lidar_quality",
        "lidar_geometry",
        "lidar_canopy",
        "lidar_surface_change",
        "terrain_optical_association",
        "landcover_classification",
        "sar_coherence",
        "hyperspectral_absorption",
        "sensor_fusion",
        "raster_kriging",
        "spatial_error_model",
        "raster_local_hotspots",
        "raster_forecast",
        "raster_temporal_inference",
        "hydrology_diffusive_wave",
        "distributed_runoff",
        "lidar_registration",
        "lidar_covariance_change",
        "lidar_stream_radius",
        "terrain_surface_geometry",
        "terrain_horizon",
        "raster_variogram",
        "raster_temporal_persistence",
    ]
    depends_on: list[str] = Field(default_factory=list, max_length=24)
    params: dict = Field(default_factory=dict)
    when: Condition | None = None

    @model_validator(mode="after")
    def validate_params(self):
        self.params = (
            TOOLS[self.tool][0]
            .model_validate(self.params)
            .model_dump(mode="json")
        )
        if len(self.depends_on) != len(set(self.depends_on)):
            raise ValueError("Duplicate dependency.")
        return self


class Criterion(Strict):
    step: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    metric: str = Field(min_length=1, max_length=80)
    operator: Literal["lt", "le", "gt", "ge", "eq", "ne"]
    threshold: float = Field(ge=-1e15, le=1e15)


class Hypothesis(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    statement: str = Field(min_length=2, max_length=300)
    criteria: list[Criterion] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def unique(self):
        keys = [
            (c.step, c.metric, c.operator, c.threshold) for c in self.criteria
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate hypothesis criterion.")
        return self


class ModelSelection(Strict):
    validation_steps: list[str] = Field(min_length=2, max_length=4)
    minimum_precision: float = Field(default=0.0, ge=0, le=1)
    minimum_recall: float = Field(default=0.0, ge=0, le=1)
    minimum_f1: float = Field(default=0.0, ge=0, le=1)
    tie_tolerance: float = Field(default=0.001, ge=0, le=0.1)
    protocol: Literal["paired_reference_v1"] = "paired_reference_v1"
    minimum_references: int = Field(default=30, ge=2, le=500)
    minimum_predictions: int = Field(default=10, ge=1, le=500)
    minimum_valid_fraction: float = Field(default=0.99, ge=0.8, le=1.0)
    confidence_level: Literal[0.90, 0.95, 0.99] = 0.95
    ranking: Literal["point_f1", "wilson_lower_f1"] = "point_f1"


class OptimizationPolicy(ModelSelection):
    validation_steps: list[str] = Field(min_length=2, max_length=12)
    max_trials: int = Field(default=4, ge=2, le=12)
    patience: int = Field(default=2, ge=1, le=12)
    minimum_gain: float = Field(default=0.005, gt=0, le=0.2)
    minimum_f1: float = Field(default=0.90, ge=0, le=1)
    minimum_precision: float = Field(default=0.85, ge=0, le=1)
    minimum_recall: float = Field(default=0.85, ge=0, le=1)
    small_recall_target: float | None = Field(default=None, ge=0, le=1)
    minimum_small_references: int = Field(default=5, ge=1, le=500)
    # Counts full candidate model passes, not actual tile operations or GPU time.
    max_model_passes: int | None = Field(default=None, ge=1, le=24)
    resource_tie_break: bool = True

    @model_validator(mode="after")
    def budget(self):
        if (
            self.max_trials > len(self.validation_steps)
            or self.patience >= self.max_trials
        ):
            raise ValueError(
                "Optimization trial budget or patience exceeds its approved candidate pool."
            )
        return self


class FigureRequest(Strict):
    kind: Literal[tuple(REGISTRY)]
    source_step: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")


class RequiredGate(Strict):
    source_tool: Literal[tuple(TOOLS)]
    metric: str = Field(min_length=1, max_length=80)
    operator: Literal["lt", "le", "gt", "ge", "eq", "ne"]
    threshold: float = Field(ge=-1e15, le=1e15)

    @model_validator(mode="after")
    def registered(self):
        if self.metric not in GATE_METRICS.get(self.source_tool, set()):
            raise ValueError(
                "Requirement gate must use a registered upstream metric."
            )
        return self


class ScientificRequirement(Strict):
    tool: Literal[tuple(TOOLS)]
    quote: str | None = Field(default=None, min_length=1, max_length=2000)
    params: dict = Field(default_factory=dict, max_length=24)
    depends_on_tools: list[Literal[tuple(TOOLS)]] = Field(
        default_factory=list, max_length=24
    )
    unconditional: bool = False
    gate: RequiredGate | None = None

    @model_validator(mode="after")
    def known_parameters(self):
        if set(self.params) - set(TOOLS[self.tool][0].model_fields) or set(
            self.params
        ) & {"source_step", "comparison_step"}:
            raise ValueError(
                "Requirements must name registered non-ID parameters; use tool dependencies for edges."
            )
        # Validate explicit requirement fields independently without injecting
        # defaults or demanding unspecified cross-field dependencies.
        for name, value in self.params.items():
            field = TOOLS[self.tool][0].model_fields[name]
            TypeAdapter(field.rebuild_annotation()).validate_python(
                value, strict=True
            )
        if len(json.dumps(self.params, allow_nan=False)) > 8192:
            raise ValueError("Requirement parameter budget exceeded.")
        if len(set(self.depends_on_tools)) != len(self.depends_on_tools):
            raise ValueError("Duplicate required dependency.")
        if self.unconditional and self.gate:
            raise ValueError(
                "A required step cannot be both unconditional and gated."
            )
        return self


class ResearchRequirements(Strict):
    steps: list[ScientificRequirement] = Field(min_length=1, max_length=24)
    forbidden_tools: list[Literal[tuple(TOOLS)]] = Field(
        default_factory=list, max_length=len(TOOLS)
    )
    allow_additional_tools: bool = True
    figure_policy: Literal["all_steps", "selected", "professional"] | None = (
        None
    )
    required_figures: list[Literal[tuple(REGISTRY)]] = Field(
        default_factory=list, max_length=144
    )

    @model_validator(mode="after")
    def coherent(self):
        required = {r.tool for r in self.steps}
        if required & set(self.forbidden_tools):
            raise ValueError(
                "Conflicting required and forbidden scientific tools."
            )
        if len(set(self.forbidden_tools)) != len(self.forbidden_tools) or len(
            set(self.required_figures)
        ) != len(self.required_figures):
            raise ValueError("Duplicate forbidden tool or required figure.")
        return self


class Plan(Strict):
    title: str = Field(min_length=1, max_length=180)
    steps: list[Step] = Field(min_length=1, max_length=24)
    hypotheses: list[Hypothesis] = Field(default_factory=list, max_length=6)
    model_selection: ModelSelection | None = None
    optimization: OptimizationPolicy | None = None
    holdout: bool = False
    figures: list[FigureRequest] = Field(
        default_factory=list, max_length=144, exclude_if=lambda value: not value
    )
    figure_policy: Literal["selected", "all_steps", "professional"] = Field(
        default="selected", exclude_if=lambda value: value == "selected"
    )
    intent_requirements: ResearchRequirements | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def graph(self):
        by_id = {s.id: s for s in self.steps}
        if len(by_id) != len(self.steps):
            raise ValueError("Duplicate step ID.")
        if self.figures:
            if len({(x.kind, x.source_step) for x in self.figures}) != len(
                self.figures
            ):
                raise ValueError("Duplicate scientific figure.")
            for figure in self.figures:
                source = by_id.get(figure.source_step)
                if source is None or source.tool != REGISTRY[figure.kind][0]:
                    raise ValueError(
                        "Figure requires its registered scientific source step."
                    )
        for step in self.steps:
            if any(d not in by_id or d == step.id for d in step.depends_on):
                raise ValueError("Unknown or self dependency.")
            if step.when:
                source = step.when.source_step
                if (
                    source not in step.depends_on
                    or step.when.metric
                    not in GATE_METRICS.get(by_id[source].tool, set())
                ):
                    raise ValueError(
                        "Conditional gate must reference a verified metric of a direct dependency."
                    )
            if step.tool in (
                "building_statistics",
                "spatial_statistics",
                "building_terrain",
                "building_reference_validation",
                "building_sensitivity",
            ):
                source = step.params["source_step"]
                kind = (
                    "spatial_select"
                    if step.tool == "spatial_statistics"
                    else "building_extraction"
                )
                if source not in step.depends_on or by_id[source].tool != kind:
                    raise ValueError(
                        "Statistics requires the matching upstream result."
                    )
                if step.tool == "building_sensitivity":
                    other = step.params["comparison_step"]
                    if (
                        other == source
                        or other not in step.depends_on
                        or by_id[other].tool != "building_extraction"
                    ):
                        raise ValueError(
                            "Sensitivity requires two distinct building extraction dependencies."
                        )
                    if by_id[source].params == by_id[other].params:
                        raise ValueError(
                            "Sensitivity requires a changed extraction parameter or route."
                        )
        if self.figure_policy in ("all_steps", "professional"):
            if set(DEFAULTS) != set(TOOLS) or set(PROFESSIONAL_DEFAULTS) != set(
                TOOLS
            ):
                raise ValueError(
                    "Scientific figure registry does not cover all tools."
                )
            resolved_specs(self.model_dump(mode="json"))
        if len({h.id for h in self.hypotheses}) != len(self.hypotheses):
            raise ValueError("Duplicate hypothesis identity.")
        for hypothesis in self.hypotheses:
            for criterion in hypothesis.criteria:
                if (
                    criterion.step not in by_id
                    or criterion.metric
                    not in GATE_METRICS.get(by_id[criterion.step].tool, set())
                ):
                    raise ValueError(
                        "Hypothesis must reference a registered metric of a planned step."
                    )
        if self.holdout:
            if (
                self.optimization
                or self.model_selection
                or self.hypotheses
                or set(by_id) != {"extract", "validate"}
            ):
                raise ValueError(
                    "Holdout requires exactly one locked extraction and validation pair."
                )
            if (
                by_id["extract"].tool != "building_extraction"
                or by_id["validate"].tool != "building_reference_validation"
                or by_id["extract"].depends_on
                or by_id["validate"].depends_on != ["extract"]
                or any(s.when for s in self.steps)
            ):
                raise ValueError("Invalid holdout workflow.")
        if self.optimization and (self.model_selection or self.hypotheses):
            raise ValueError(
                "Optimization uses its own preregistered objectives, not independent selection or hypotheses."
            )
        selection = self.optimization or self.model_selection
        if selection:
            ids = selection.validation_steps
            if len(set(ids)) != len(ids) or any(
                s not in by_id
                or by_id[s].tool != "building_reference_validation"
                for s in ids
            ):
                raise ValueError(
                    "Selection requires distinct building reference validation steps."
                )
            variants = [by_id[by_id[s].params["source_step"]] for s in ids]
            if len({s.id for s in variants}) != len(ids) or len(
                {canonical_hash(s.params) for s in variants}
            ) != len(ids):
                raise ValueError(
                    "Selection requires distinct extraction variants."
                )
            if len({by_id[s].params["iou_threshold"] for s in ids}) != 1:
                raise ValueError(
                    "Selection requires the same reference IoU threshold."
                )
            if any(
                by_id[s].when
                or by_id[s].depends_on != [by_id[s].params["source_step"]]
                for s in ids
            ) or any(s.when or s.depends_on for s in variants):
                raise ValueError(
                    "Selection requires unconditional independent extraction variants and their direct validations."
                )
            if self.optimization and set(by_id) != set(ids) | {
                s.id for s in variants
            }:
                raise ValueError(
                    "Optimization plans contain only approved extraction/validation trial pairs."
                )
        done = set()
        while len(done) < len(by_id):
            ready = {
                s.id
                for s in self.steps
                if s.id not in done and set(s.depends_on) <= done
            }
            if not ready:
                raise ValueError("Cyclic research plan.")
            done.update(ready)
        if self.intent_requirements is not None:
            from .research_requirements import require_coverage

            require_coverage(self, self.intent_requirements)
        return self


def catalog():
    return [
        {
            "name": name,
            "description": desc,
            "parameters": schema.model_json_schema(),
            "conditional_metrics": sorted(GATE_METRICS.get(name, set())),
        }
        for name, (schema, desc) in TOOLS.items()
    ]


def vector_fingerprint(project_id):
    """Bound project content, layer membership and visibility at each read.
    This detects changed inputs; it is not a historical version archive.
    """
    import hashlib
    from storage.workspace import _schema, _default

    digest = hashlib.sha256()
    with _connect() as conn:
        _required_project(conn, project_id)
        _schema(conn)
        conn.execute("BEGIN IMMEDIATE")
        _default(conn, project_id)
        total = 0
        for query in (
            "SELECT * FROM features WHERE project_id=? ORDER BY id LIMIT 25001",
            "SELECT * FROM geo_layers WHERE project_id=? ORDER BY id LIMIT 25001",
            "SELECT * FROM geo_layer_members WHERE project_id=? ORDER BY feature_id LIMIT 25001",
            "SELECT r.feature_id,MAX(r.revision) AS revision FROM geo_feature_revisions r JOIN features f ON f.id=r.feature_id WHERE f.project_id=? GROUP BY r.feature_id ORDER BY r.feature_id LIMIT 25001",
        ):
            count = 0
            digest.update(query.encode())
            for row in conn.execute(query, (project_id,)):
                count += 1
                data = json.dumps(
                    dict(row),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
                total += len(data)
                if count > 25000 or total > 32_000_000:
                    raise StorageError(
                        "Research vector snapshot exceeds the bounded project budget."
                    )
                digest.update(len(data).to_bytes(8, "big"))
                digest.update(data)
    return digest.hexdigest()


def freeze_context(project_id, supplied, plan):
    """Resolve only user-approved inputs, never LLM-supplied geometry or paths."""
    from imagery.store import image_file
    from imagery.raster import metadata
    from shapely.geometry import shape

    with _connect() as conn:
        _required_project(conn, project_id)
        if supplied.feature_id:
            row = conn.execute(
                "SELECT geometry,name FROM features WHERE project_id=? AND id=?",
                (project_id, supplied.feature_id),
            ).fetchone()
            if row is None:
                raise StorageError("AOI feature not found in this project.")
            area = json.loads(row["geometry"])
            origin = {"feature_id": supplied.feature_id, "name": row["name"]}
        else:
            area, origin = supplied.area, {"source": "user-provided AOI"}
    if (
        not isinstance(area, dict)
        or set(area) != {"type", "coordinates"}
        or len(json.dumps(area, allow_nan=False).encode()) > 48_000
    ):
        raise ValueError(
            "Research AOI must be bounded GeoJSON geometry (48 KB maximum)."
        )
    measured = measure_geometry(area)
    if area["type"] not in ("Polygon", "MultiPolygon"):
        raise ValueError("Research AOI must be a polygon or multipolygon.")
    if measured["bounds"][2] - measured["bounds"][0] > 170:
        raise ValueError("Antimeridian-spanning AOI is unsupported.")
    used = {s.tool for s in plan.steps}
    needed = {}
    from .research_raster import MODES, PAIRED

    if used & (
        {
            "spectral_index",
            "spectral_change",
            "optical_profile",
            "optical_change",
            "terrain_optical_association",
            "landcover_classification",
        }
        | set(MODES)
    ):
        needed["image"] = supplied.image_id
    building_role = (
        "building_image" if supplied.separate_building_image else "image"
    )
    if "building_extraction" in used:
        needed[building_role] = (
            supplied.building_image_id
            if supplied.separate_building_image
            else supplied.image_id
        )
    if used & {
        "terrain_summary",
        "building_terrain",
        "terrain_sensitivity",
        "terrain_autocorrelation",
        "terrain_morphology",
        "hydrology_conditioning",
        "hydrology_flow",
        "hydrology_network",
        "terrain_multiscale",
        "terrain_uncertainty",
        "hydrology_sensitivity",
        "hydrology_runoff_scenario",
        "hydrology_hand",
        "terrain_optical_association",
        "hydrology_diffusive_wave",
        "terrain_surface_geometry",
        "terrain_horizon",
    }:
        if not supplied.dem_meters_confirmed:
            raise ValueError("Explicitly confirm DEM elevations in meters.")
        needed["dem"] = supplied.dem_id
    if used & (
        {"spectral_change", "optical_change", "landcover_classification"}
        | PAIRED
    ):
        needed["after_image"] = supplied.after_image_id
    assets = {}
    for role, uid in needed.items():
        if not uid:
            raise ValueError("Missing selected " + role + " raster.")
        path = image_file(uid)
        info = metadata(path)
        footprint = shape(
            {
                "type": "Polygon",
                "coordinates": [[*info["corners"], info["corners"][0]]],
            }
        )
        if not footprint.intersects(shape(area)):
            raise ValueError("Selected " + role + " does not overlap the AOI.")
        assets[role] = {
            "id": uid,
            "sha256": verified_digest(path),
            "bands": info["bands"],
            "crs": info["crs"],
            "width": info["width"],
            "height": info["height"],
            "covers_aoi": footprint.covers(shape(area)),
        }
        if role in ("image", "after_image") and used & {
            "optical_profile",
            "optical_change",
            "terrain_optical_association",
            "landcover_classification",
        }:
            from imagery.research_optical_composite import frozen_temporal_semantics

            semantics = frozen_temporal_semantics(
                path, supplied.optical_period_composite_confirmed
            )
            if semantics:
                assets[role]["temporal_semantics"] = semantics
    if "optical_change" in used:
        from imagery.research_optical_composite import verify_pair_semantics

        verify_pair_semantics(
            assets["image"].get("temporal_semantics"),
            assets["after_image"].get("temporal_semantics"),
        )
    if "dem" in assets and assets["dem"]["bands"] != 1:
        raise ValueError("DEM requires one elevation band.")
    if used & {"spectral_index", "spectral_change"}:
        if (
            not supplied.spectral_bands
            or not supplied.full_image_spectral_confirmed
        ):
            raise ValueError(
                "Confirm spectral band semantics and full-image scope."
            )
        if (
            "spectral_change" in used
            and supplied.spectral_bands.index != "ndvi"
        ):
            raise ValueError(
                "The existing temporal spectral engine compares NDVI."
            )
        for role in ("image", "after_image"):
            if (
                role in assets
                and max(
                    supplied.spectral_bands.first_band,
                    supplied.spectral_bands.second_band,
                )
                > assets[role]["bands"]
            ):
                raise ValueError("Spectral bands exceed the selected image.")
    if used & {"optical_profile", "optical_change"}:
        from .research_optical import ROLES

        cfg = supplied.optical_config
        if cfg is None:
            raise ValueError(
                "Confirm calibrated optical band roles and QA policy."
            )
        for step in plan.steps:
            if step.tool in ("optical_profile", "optical_change"):
                if set(ROLES[step.params["index"]]) - set(cfg.bands):
                    raise ValueError(
                        "Missing approved optical band roles for "
                        + step.params["index"]
                    )
                for role in (
                    ("image", "after_image")
                    if step.tool == "optical_change"
                    else ("image",)
                ):
                    if (
                        max([*cfg.bands.values(), cfg.qa_band or 0])
                        > assets[role]["bands"]
                    ):
                        raise ValueError(
                            "Optical band mapping exceeds selected image."
                        )
                    if not assets[role]["covers_aoi"]:
                        raise ValueError(
                            "Optical research requires imagery covering the full AOI."
                        )
    if used & {"terrain_optical_association", "landcover_classification"}:
        from .research_optical import ROLES

        cfg = supplied.optical_config
        if cfg is None:
            raise ValueError(
                "Confirm calibrated optical band roles and quality policy."
            )
        if (
            max([*cfg.bands.values(), cfg.qa_band or 0])
            > assets["image"]["bands"]
            or not assets["image"]["covers_aoi"]
        ):
            raise ValueError(
                "Cross-domain optical imagery must cover AOI and provide approved bands."
            )
        for step in plan.steps:
            if step.tool == "terrain_optical_association":
                if (
                    set(ROLES[step.params["index"]]) - set(cfg.bands)
                    or not assets["dem"]["covers_aoi"]
                ):
                    raise ValueError(
                        "Missing approved optical roles or full DEM coverage."
                    )
            elif step.tool == "landcover_classification":
                lc = supplied.raster_config
                if (
                    lc is None
                    or lc.mode != "categorical"
                    or max(lc.bands) > assets["after_image"]["bands"]
                    or not assets["after_image"]["covers_aoi"]
                ):
                    raise ValueError(
                        "Confirm aligned positive categorical training labels in the selected after/reference raster."
                    )
    if used & set(MODES):
        cfg = supplied.raster_config
        if cfg is None:
            raise ValueError(
                "Confirm native raster semantics, band roles and units."
            )
        for step in plan.steps:
            if step.tool not in MODES:
                continue
            if cfg.mode != MODES[step.tool]:
                raise ValueError(
                    "Raster input mode differs from requested tool."
                )
            if (
                step.tool in ("sar_coherence", "sensor_fusion")
                and len(cfg.bands) != 4
            ):
                raise ValueError("Four ordered physical input bands required.")
            if step.tool == "distributed_runoff" and len(cfg.bands) != 2:
                raise ValueError(
                    "Distributed runoff needs rainfall mm and curve number bands."
                )
            if step.tool == "raster_kriging" and len(cfg.bands) != 2:
                raise ValueError(
                    "Kriging needs target and sparse observations."
                )
            if (
                step.tool == "spatial_error_model"
                and not 2 <= len(cfg.bands) <= 5
            ):
                raise ValueError(
                    "Spatial model needs response and 1–4 predictors."
                )
            if step.tool == "hyperspectral_absorption" and (
                not 6 <= len(cfg.bands) <= 24
                or len(cfg.wavelengths_nm) != len(cfg.bands)
            ):
                raise ValueError(
                    "Hyperspectral research needs approved wavelength metadata."
                )
            if step.tool == "raster_local_hotspots" and len(cfg.bands) != 1:
                raise ValueError("Local statistics need one continuous band.")
            if (
                step.tool == "raster_forecast"
                and len(cfg.bands) < step.params["minimum_observations"] + 2
            ):
                raise ValueError(
                    "Forecast validation needs at least two future holdout dates."
                )
            if step.tool == "raster_temporal_inference" and (
                len(cfg.bands) < 12
                or step.params["block_length"] > len(cfg.bands) // 3
            ):
                raise ValueError(
                    "Block inference needs 12+ dates and valid block length."
                )
            if step.tool == "raster_association" and len(cfg.bands) != 2:
                raise ValueError(
                    "Association requires exactly two continuous bands."
                )
            if (
                step.tool in ("raster_spatial_stat", "raster_variogram")
                and len(cfg.bands) != 1
            ):
                raise ValueError(
                    "Spatial statistic requires exactly one continuous band."
                )
            if step.tool == "raster_seasonal_break" and (
                len(cfg.bands) < 2 * step.params["min_segment"]
                or cfg.times_days[-1] - cfg.times_days[0]
                < 2 * step.params["period"]
            ):
                raise ValueError(
                    "Seasonal break needs two complete periods and two minimum-length segments."
                )
            for role in (
                ("image", "after_image") if step.tool in PAIRED else ("image",)
            ):
                if (
                    max(cfg.bands) > assets[role]["bands"]
                    or not assets[role]["covers_aoi"]
                ):
                    raise ValueError(
                        "Native raster science requires full AOI coverage and approved available bands."
                    )
    cloud_assets = {}
    from .research_cloud import TOOLS as CLOUD_TOOLS, PAIRED as CLOUD_PAIRED, approved_asset, dense_eligible

    if used & CLOUD_TOOLS:
        if not supplied.cloud_id:
            raise ValueError("Choose a project point cloud.")
        dense = dense_eligible(used & CLOUD_TOOLS)
        cloud_assets["cloud"] = approved_asset(
            project_id,
            supplied.cloud_id,
            streaming=not bool((used & CLOUD_TOOLS) - {"lidar_stream_radius"}),
            dense=dense,
        )
        if used & CLOUD_PAIRED:
            if not supplied.reference_cloud_id:
                raise ValueError("Choose a separate reference point cloud.")
            cloud_assets["reference_cloud"] = approved_asset(
                project_id, supplied.reference_cloud_id, dense=dense
            )
            a, b = cloud_assets["cloud"], cloud_assets["reference_cloud"]
            if a["epsg"] != b["epsg"] or a["datum"] != b["datum"]:
                raise ValueError(
                    "Point clouds require the same declared metric CRS and vertical datum."
                )
    network_layer = None
    if "network_topology" in used:
        if (
            not supplied.network_layer_id
            or not supplied.network_topology_confirmed
        ):
            raise ValueError(
                "Choose a pre-noded line network and confirm its endpoint and direction semantics."
            )
        from storage.workspace import layers

        layers(project_id)
        with _connect() as conn:
            row = conn.execute(
                "SELECT id,name FROM geo_layers WHERE project_id=? AND id=?",
                (project_id, supplied.network_layer_id),
            ).fetchone()
            if row is None:
                raise StorageError("Network layer not found in this project.")
            network_layer = dict(row)
    reference_layer = None
    if "building_reference_validation" in used:
        if (
            not supplied.reference_layer_id
            or not supplied.reference_complete_confirmed
        ):
            raise ValueError(
                "Explicitly choose a reference polygon layer and confirm its intended completeness."
            )
        from storage.workspace import layers

        layers(project_id)
        with _connect() as conn:
            row = conn.execute(
                "SELECT id,name FROM geo_layers WHERE project_id=? AND id=?",
                (project_id, supplied.reference_layer_id),
            ).fetchone()
            if row is None:
                raise StorageError("Reference layer not found in this project.")
            reference_layer = dict(row)
    models = []
    if "building_extraction" in used:
        from geospatial_vision.semantic import _manifest, models as installed

        if not supplied.model_ids or not installed()["runtime_available"]:
            raise ValueError(
                "Choose installed building models and install the vision runtime."
            )
        for identifier in supplied.model_ids:
            meta = _manifest(identifier)
            if (
                meta["task"] != "building_extraction"
                or meta["classes"] != ["background", "building"]
                or meta["output_type"]
                not in ("binary_logits", "binary_probability")
                or max(meta["bands"]) > assets[building_role]["bands"]
            ):
                raise ValueError(
                    "An approved model is incompatible with the building task or image bands."
                )
            path = meta["model_path"]
            models.append(
                {
                    "id": identifier,
                    "bands": meta["bands"],
                    "boundary": meta["boundary_channel"] is not None,
                    "distance": meta["distance_channel"] is not None,
                    "weights_sha256": verified_digest(path),
                    "manifest_sha256": verified_digest(
                        path.with_suffix(".json")
                    ),
                }
            )
        for step in plan.steps:
            if step.tool == "building_extraction":
                route_models(
                    models,
                    step.params["strategy"],
                    supplied.memory_mb,
                    step.params.get("model_index"),
                )
        selection = plan.optimization or plan.model_selection
        if selection:
            if not assets[building_role]["covers_aoi"]:
                raise ValueError(
                    "Model selection requires imagery covering the full AOI."
                )
            by_id = {s.id: s for s in plan.steps}
            identities = []
            band_sets = set()
            pass_costs = {}
            for sid in selection.validation_steps:
                args = by_id[by_id[sid].params["source_step"]].params
                a, b = route_models(
                    models,
                    args["strategy"],
                    supplied.memory_mb,
                    args.get("model_index"),
                )
                pass_costs[sid] = 1 + int(b is not None)
                band_sets.update(tuple(sorted(x["bands"])) for x in (a, b) if x)
                identities.append(
                    canonical_hash(
                        {
                            "models": sorted(
                                [
                                    (x["weights_sha256"], x["manifest_sha256"])
                                    for x in (a, b)
                                    if x
                                ]
                            ),
                            "parameters": {
                                k: v
                                for k, v in args.items()
                                if k not in ("strategy", "model_index")
                            },
                        }
                    )
                )
            if (
                plan.optimization
                and plan.optimization.max_model_passes is not None
                and pass_costs[selection.validation_steps[0]]
                > plan.optimization.max_model_passes
            ):
                raise ValueError(
                    "The baseline exceeds the approved model-pass budget."
                )
            if len(band_sets) != 1:
                raise ValueError(
                    "Reference comparison requires all candidate routes to use the same source bands."
                )
            if len(set(identities)) != len(identities):
                raise ValueError(
                    "Selection variants resolve to identical model bytes and parameters."
                )
    if "building_image" in assets:
        if (
            "image" in assets
            and assets["building_image"]["sha256"] == assets["image"]["sha256"]
        ):
            raise ValueError(
                "Separate building and optical assets have identical raster bytes."
            )
        if (
            "after_image" in assets
            and assets["building_image"]["sha256"]
            == assets["after_image"]["sha256"]
        ):
            raise ValueError(
                "Separate building and after-image assets have identical raster bytes."
            )
    return {
        "area": area,
        "area_origin": origin,
        "area_sha256": canonical_hash(area),
        "software": research_software(),
        "area_m2": measured["area_m2"],
        "assets": assets,
        "models": models,
        "spectral_bands": supplied.spectral_bands.model_dump()
        if supplied.spectral_bands
        else None,
        **(
            {"optical_config": supplied.optical_config.model_dump()}
            if supplied.optical_config
            else {}
        ),
        **(
            {"raster_config": supplied.raster_config.model_dump()}
            if supplied.raster_config
            else {}
        ),
        **({"cloud_assets": cloud_assets} if cloud_assets else {}),
        "max_pixels": supplied.max_pixels,
        "memory_mb": supplied.memory_mb,
        "reference_layer": reference_layer,
        "network_layer": network_layer,
        "vector_sha256": vector_fingerprint(project_id)
        if used
        & {
            "spatial_select",
            "topology_qa",
            "building_reference_validation",
            "network_topology",
        }
        else None,
    }


def route_models(models, strategy, memory_mb=64, model_index=None):
    """Use approved order and exact band compatibility; automatic policy is
    resource-conservative, not a claim of superior model accuracy."""
    if not models:
        raise ValueError("No approved compatible model.")
    if model_index is not None:
        if not 0 <= model_index < len(models):
            raise ValueError("Model index exceeds approved model choices.")
        primary = models[model_index]
        if strategy == "single" or (strategy == "auto" and memory_mb < 128):
            return primary, None
        secondary = next(
            (
                m
                for j, m in enumerate(models)
                if j != model_index
                and sorted(m["bands"]) == sorted(primary["bands"])
            ),
            None,
        )
        if secondary is not None:
            return primary, secondary
        if strategy == "auto":
            return primary, None
        raise ValueError(
            "Selected primary has no approved matching-band ensemble partner."
        )
    if strategy == "single" or (strategy == "auto" and memory_mb < 128):
        return models[0], None
    for i, primary in enumerate(models):
        secondary = next(
            (
                m
                for m in models[i + 1 :]
                if sorted(m["bands"]) == sorted(primary["bands"])
            ),
            None,
        )
        if secondary is not None:
            return primary, secondary
    if strategy == "auto":
        return models[0], None
    raise ValueError(
        "Ensemble requires two approved models with matching bands."
    )


def preset(name):
    if name == "building_optimization":
        steps = []
        ids = []
        for j, (threshold, area) in enumerate(
            (
                (0.5, 4.0),
                (0.35, 4.0),
                (0.65, 4.0),
                (0.5, 1.0),
                (0.35, 1.0),
                (0.65, 8.0),
            )
        ):
            extract = f"extract_{j}"
            validate = f"validate_{j}"
            steps.extend(
                [
                    {
                        "id": extract,
                        "tool": "building_extraction",
                        "params": {
                            "strategy": "single",
                            "model_index": 0,
                            "probability_threshold": threshold,
                            "minimum_area_m2": area,
                        },
                    },
                    {
                        "id": validate,
                        "tool": "building_reference_validation",
                        "depends_on": [extract],
                        "params": {"source_step": extract},
                    },
                ]
            )
            ids.append(validate)
        return Plan.model_validate(
            {
                "title": "Adaptive building calibration",
                "steps": steps,
                "optimization": {"validation_steps": ids},
            }
        )
    plans = {
        "site_assessment": (
            "Site assessment",
            [
                {"id": "area", "tool": "measure"},
                {"id": "features", "tool": "spatial_select"},
                {
                    "id": "statistics",
                    "tool": "spatial_statistics",
                    "depends_on": ["features"],
                    "params": {"source_step": "features"},
                },
                {"id": "topology", "tool": "topology_qa"},
                {"id": "terrain", "tool": "terrain_summary"},
            ],
        ),
        "building_inventory": (
            "Building candidate inventory",
            [
                {"id": "area", "tool": "measure"},
                {"id": "buildings", "tool": "building_extraction"},
                {
                    "id": "statistics",
                    "tool": "building_statistics",
                    "depends_on": ["buildings", "area"],
                    "params": {"source_step": "buildings"},
                },
            ],
        ),
        "change_detection": (
            "Spectral change study",
            [
                {"id": "before", "tool": "spectral_index"},
                {"id": "change", "tool": "spectral_change"},
            ],
        ),
        "terrain_research": (
            "Terrain method sensitivity and spatial structure",
            [
                {"id": "area", "tool": "measure"},
                {"id": "terrain", "tool": "terrain_summary"},
                {"id": "sensitivity", "tool": "terrain_sensitivity"},
                {
                    "id": "moran",
                    "tool": "terrain_autocorrelation",
                    "depends_on": ["terrain"],
                    "when": {
                        "source_step": "terrain",
                        "metric": "valid_pixels",
                        "operator": "ge",
                        "threshold": 3.0,
                    },
                },
            ],
        ),
        "natural_site_diagnosis": (
            "Natural landscape and vegetation diagnostic",
            [
                {"id": "area", "tool": "measure"},
                {"id": "terrain", "tool": "terrain_summary"},
                {
                    "id": "slope_methods",
                    "tool": "terrain_sensitivity",
                    "depends_on": ["terrain"],
                },
                {
                    "id": "drainage",
                    "tool": "hydrology_flow",
                    "params": {"routing": "d8"},
                },
                {
                    "id": "routing_review",
                    "tool": "hydrology_sensitivity",
                    "depends_on": ["drainage"],
                },
                {
                    "id": "vegetation",
                    "tool": "optical_profile",
                    "params": {"index": "ndvi"},
                },
                {
                    "id": "elevation_association",
                    "tool": "terrain_optical_association",
                    "depends_on": ["terrain", "vegetation"],
                    "params": {"common_terrain_support": True},
                },
                {
                    "id": "drainage_association",
                    "tool": "terrain_optical_association",
                    "depends_on": ["drainage", "vegetation"],
                    "params": {
                        "predictor": "log_flow",
                        "common_terrain_support": True,
                    },
                },
            ],
        ),
        "terrain_ecology": (
            "Terrain–optical ecology association",
            [
                {
                    "id": "elevation",
                    "tool": "terrain_optical_association",
                    "params": {"common_terrain_support": True},
                },
                {
                    "id": "slope",
                    "tool": "terrain_optical_association",
                    "params": {
                        "predictor": "slope",
                        "common_terrain_support": True,
                    },
                },
                {
                    "id": "drainage",
                    "tool": "terrain_optical_association",
                    "params": {
                        "predictor": "log_flow",
                        "common_terrain_support": True,
                    },
                },
            ],
        ),
        "landcover_model": (
            "Spatially blocked land-cover baseline",
            [{"id": "classifier", "tool": "landcover_classification"}],
        ),
        "lidar_research": (
            "Point cloud quality and local geometry",
            [
                {"id": "quality", "tool": "lidar_quality"},
                {"id": "geometry", "tool": "lidar_geometry"},
            ],
        ),
        "drainage_screening": (
            "Drainage-relative terrain screening",
            [
                {"id": "height", "tool": "hydrology_hand"},
                {"id": "routing", "tool": "hydrology_sensitivity"},
            ],
        ),
        "landscape_research": (
            "Landscape composition and categorical change",
            [
                {"id": "patches4", "tool": "landscape_metrics"},
                {
                    "id": "patches8",
                    "tool": "landscape_metrics",
                    "params": {"connectivity": 8},
                },
                {"id": "transition", "tool": "landcover_transition"},
            ],
        ),
        "raster_spatial": (
            "Native spatial structure",
            [
                {"id": "moran", "tool": "raster_spatial_stat"},
                {
                    "id": "geary",
                    "tool": "raster_spatial_stat",
                    "params": {"statistic": "global_geary"},
                },
            ],
        ),
        "raster_temporal": (
            "Native multi-date trend",
            [{"id": "trend", "tool": "raster_trend"}],
        ),
        "optical_ecology": (
            "Calibrated optical ecology screening",
            [
                {
                    "id": "vegetation",
                    "tool": "optical_profile",
                    "params": {"index": "ndvi"},
                },
                {
                    "id": "enhanced",
                    "tool": "optical_profile",
                    "params": {"index": "evi2"},
                },
                {
                    "id": "moisture",
                    "tool": "optical_profile",
                    "params": {"index": "ndmi"},
                },
                {
                    "id": "water",
                    "tool": "optical_profile",
                    "params": {"index": "mndwi", "threshold": 0.0},
                },
                {
                    "id": "burn",
                    "tool": "optical_profile",
                    "params": {"index": "nbr"},
                },
                {
                    "id": "soil",
                    "tool": "optical_profile",
                    "params": {"index": "bsi"},
                },
            ],
        ),
        "natural_uncertainty": (
            "Natural terrain and drainage sensitivity",
            [
                {"id": "scales", "tool": "terrain_multiscale"},
                {
                    "id": "offset",
                    "tool": "terrain_uncertainty",
                    "params": {"error_model": "common_offset"},
                },
                {"id": "independent", "tool": "terrain_uncertainty"},
                {
                    "id": "correlated",
                    "tool": "terrain_uncertainty",
                    "params": {"error_model": "gaussian_spatial"},
                },
                {"id": "routing", "tool": "hydrology_sensitivity"},
            ],
        ),
        "hydrology_research": (
            "Native-grid terrain and drainage research",
            [
                {"id": "morphology", "tool": "terrain_morphology"},
                {"id": "conditioning", "tool": "hydrology_conditioning"},
                {
                    "id": "d8",
                    "tool": "hydrology_flow",
                    "params": {"routing": "d8"},
                },
                {
                    "id": "dinf",
                    "tool": "hydrology_flow",
                    "params": {"routing": "dinf"},
                },
                {
                    "id": "mfd",
                    "tool": "hydrology_flow",
                    "params": {"routing": "mfd"},
                },
                {
                    "id": "network",
                    "tool": "hydrology_network",
                    "params": {"conditioning": "fill"},
                },
            ],
        ),
        "network_review": (
            "Pre-noded network review",
            [
                {"id": "area", "tool": "measure"},
                {"id": "network", "tool": "network_topology"},
            ],
        ),
        "vector_review": (
            "Project vector review",
            [
                {"id": "area", "tool": "measure"},
                {"id": "features", "tool": "spatial_select"},
                {"id": "qa", "tool": "topology_qa"},
                {
                    "id": "statistics",
                    "tool": "spatial_statistics",
                    "depends_on": ["features"],
                    "params": {"source_step": "features"},
                },
            ],
        ),
    }
    title, steps = plans[name]
    data = {"title": title, "steps": steps}
    if name == "natural_site_diagnosis":
        data["hypotheses"] = [
            {
                "id": "elevation_predictive_skill",
                "statement": "Elevation improves within-scene NDVI prediction relative to the spatially held-out training-mean baseline.",
                "criteria": [
                    {
                        "step": "elevation_association",
                        "metric": "cv_skill",
                        "operator": "gt",
                        "threshold": 0.0,
                    }
                ],
            },
            {
                "id": "drainage_predictive_skill",
                "statement": "Log contributing area improves within-scene NDVI prediction relative to the spatially held-out training-mean baseline.",
                "criteria": [
                    {
                        "step": "drainage_association",
                        "metric": "cv_skill",
                        "operator": "gt",
                        "threshold": 0.0,
                    }
                ],
            },
        ]
    if name == "vector_review":
        data["hypotheses"] = [
            {
                "id": "topology_quality",
                "statement": "The bounded topology review checks at least one feature and finds no issues.",
                "criteria": [
                    {
                        "step": "qa",
                        "metric": "checked_features",
                        "operator": "gt",
                        "threshold": 0.0,
                    },
                    {
                        "step": "qa",
                        "metric": "issue_count",
                        "operator": "eq",
                        "threshold": 0.0,
                    },
                ],
            }
        ]
    return Plan.model_validate(data)


def seal(project_id, plan, context):
    return canonical_hash(
        {
            "schema": "geofathom-research-plan-1",
            "project_id": project_id,
            "plan": plan.model_dump(mode="json"),
            "context": context,
        }
    )


def research_software():
    """Pin executable source and relevant numerical dependencies, not a Git label."""
    import hashlib
    import platform
    from pathlib import Path
    from importlib.metadata import version, PackageNotFoundError
    from orchestration.reproducibility import source_fingerprint

    digest = hashlib.sha256(source_fingerprint().encode())
    package_root = Path(__file__).resolve().parents[1]
    for path in sorted(package_root.rglob("*.py")):
        digest.update(
            path.relative_to(package_root).as_posix().encode()
            + b"\0"
            + path.read_bytes()
            + b"\0"
        )
    from .research_protocol import SKILL_PATH

    digest.update(
        SKILL_PATH.name.encode() + b"\0" + SKILL_PATH.read_bytes() + b"\0"
    )
    packages = {}
    for name in (
        "numpy",
        "shapely",
        "pyproj",
        "rasterio",
        "onnxruntime",
        "onnxruntime-gpu",
        "scipy",
        "scikit-image",
        "pydantic",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    from geometry.topology import _native

    lib = _native()
    binary = verified_digest(Path(lib._name)) if lib is not None else None
    return {
        "source_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": packages,
        "native_library_sha256": binary,
    }


def verified_digest(path):
    """Hash current bytes without the mutable catalog's metadata cache."""
    import hashlib
    import os
    from pathlib import Path
    from storage.snapshots import _identity

    path = Path(path)
    before = _identity(path)
    maximum = int(os.getenv("GEOFATHOM_SNAPSHOT_LIMIT_MB", "16384"))
    if not 64 <= maximum <= 32768 or before[2] > maximum * 1024 * 1024:
        raise ValueError(
            "Research input exceeds the configured snapshot budget."
        )
    digest = hashlib.sha256()
    read = 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            read += len(block)
            if read > before[2]:
                raise ValueError("Research source changed while hashing.")
            digest.update(block)
    if read != before[2] or _identity(path) != before:
        raise ValueError("Research source changed while hashing.")
    return digest.hexdigest()
