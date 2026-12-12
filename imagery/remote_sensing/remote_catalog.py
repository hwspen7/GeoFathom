"""Remote sensing scientific methods and explicit input semantics."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    id: str
    group: str
    title: str
    roles: tuple
    parameters: tuple
    unit: str
    assumption: str


# Role tuples are (semantic name, required physical quantity).
def refl(*names):
    return tuple((name, 'reflectance') for name in names)


def numeric(*names):
    return tuple((name, 'numeric') for name in names)


def p(name, label, default, minimum, maximum, integer=False):
    return (name, label, default, minimum, maximum, integer)


def m(id, group, title, roles, unit, assumption, parameters=()):
    return Method(id, group, title, roles, parameters, unit, assumption)


OPT = 'Calibrated comparable reflectance; no atmospheric correction or implicit band alignment.'
T = p('threshold', 'Change threshold', 0.1, 0, 1e100)
TIME = (
    p('time1', 'First acquisition time', 0, -1e6, 1e6),
    p('time2', 'Second acquisition time', 1, -1e6, 1e6),
    p('time3', 'Third acquisition time', 2, -1e6, 1e6),
    p('time4', 'Fourth acquisition time', 3, -1e6, 1e6),
)
TIMES = numeric('date1', 'date2', 'date3', 'date4')
CLASSES = (('before', 'class'), ('after', 'class'))
SPECTRUM = refl('blue', 'green', 'red', 'nir')
HYPER_IDS = {
    'spectral_absorption_depth',
    'spectral_absorption_center',
    'spectral_absorption_area',
    'spectral_endmembers',
}
SERIES_IDS = {
    'series_median',
    'series_count',
    'series_slope',
    'series_amplitude',
    'series_harmonic_rmse',
    'series_break_time',
    'series_break_jump',
    'series_break_strength',
    'season_peak',
    'season_start',
    'season_end',
    'season_duration',
    'segmented_count',
    'segmented_first_break',
}
CV = (
    p('block_m', 'Block width (m)', 100, 1, 100000),
    p('folds', 'Spatial fold count', 5, 3, 10, True),
    p('buffer_blocks', 'Training exclusion buffer (blocks)', 0, 0, 1, True),
)
THERMAL_ROLES = (
    ('radiance', 'radiance'),
    ('emissivity', 'emissivity'),
    ('transmittance', 'transmittance'),
    ('upwelling', 'radiance'),
    ('downwelling', 'radiance'),
)
SAR_TERRAIN = (
    ('sigma0', 'power'),
    ('incidence', 'slope'),
    ('slope', 'slope'),
    ('aspect', 'aspect'),
)
SAR_GEOM = (
    p('look_azimuth', 'Sensor-facing azimuth (grid degrees)', 90, 0, 360),
    p('margin_deg', 'Layover/shadow margin (degrees)', 1, 0, 10),
)
CORRELATIONS = tuple(
    p(
        'rho' + str(i) + str(j),
        'Correlation of thermal inputs ' + str(i + 1) + ' and ' + str(j + 1),
        0,
        -1,
        1,
    )
    for i in range(5)
    for j in range(i + 1, 5)
)
SEASON = (
    p('period', 'Season period (time units)', 365, 0.0001, 1e6),
    p('season_fraction', 'Relative seasonal threshold', 0.2, 0.01, 0.99),
    p('min_amplitude', 'Minimum harmonic amplitude', 0.01, 1e-10, 1e6),
)
SEGMENT = (
    p('min_segment', 'Minimum observations per segment', 3, 2, 16, True),
    p('penalty', 'SSE penalty per breakpoint', 0.05, 1e-12, 1e100),
)
COMPLEX = (
    ('master_real', 'numeric'),
    ('master_imag', 'numeric'),
    ('slave_real', 'numeric'),
    ('slave_imag', 'numeric'),
)
SHADOW = (
    p('solar_zenith', 'Solar zenith (degrees)', 30, 0, 85),
    p('solar_azimuth', 'Solar azimuth (grid degrees)', 135, 0, 360),
    p('cloud_height_m', 'Cloud height above ground (m)', 1000, 0, 20000),
    p('dark_nir', 'Maximum dark-land NIR', 0.15, 0, 1),
)
FUSION = numeric('first', 'second', 'first_sd', 'second_sd')
FUSION_P = (p('correlation', 'Error correlation', 0, -0.999, 0.999),)
CANOPY = (
    p('extinction', 'Directional extinction coefficient', 0.5, 0.001, 10),
    p('clumping', 'Clumping factor', 1, 0.001, 1),
    p('par_extinction', 'PAR extinction coefficient', 0.5, 0.001, 10),
)
CLUSTER = (
    p('clusters', 'Number of clusters', 4, 2, 16, True),
    p('iterations', 'Maximum iterations', 100, 10, 300, True),
    p('seed', 'Random seed', 42, 0, 2147483647, True),
)
SPECTRAL_COV = (p('shrinkage', 'Covariance shrinkage', 0.05, 0.001, 1),)
LUT_SD = tuple(
    p(r + '_sd', r + ' reflectance standard deviation', 0.02, 0.00001, 1)
    for r in ('blue', 'green', 'red', 'nir')
) + (
    p('max_chi2', 'Maximum library misfit', 25, 0.01, 1e8),
)
LUT_IDS = {'lai_library_mean', 'lai_library_sd', 'lai_library_misfit'}
GLOBAL_HYPER_IDS = {'spectral_rx', 'spectral_mnf'}
DUAL_COV = (
    ('c11', 'power'),
    ('c22', 'power'),
    ('c12_real', 'signed_power'),
    ('c12_imag', 'signed_power'),
)
BRDF_P = (
    p('solar_zenith', 'Source solar zenith', 35, 0, 80),
    p('view_zenith', 'Source view zenith', 10, 0, 80),
    p('relative_azimuth', 'Source relative azimuth', 90, 0, 360),
    p('target_solar_zenith', 'Target solar zenith', 35, 0, 80),
    p('target_view_zenith', 'Target view zenith', 0, 0, 80),
    p('target_relative_azimuth', 'Target relative azimuth', 0, 0, 360),
    p('min_model', 'Minimum modeled reflectance', 0.001, 1e-8, 1),
)
CLOUD_CV = (
    p('block_m', 'Block width (m)', 100, 1, 100000),
    p('folds', 'Spatial folds', 5, 3, 10, True),
    p('buffer_blocks', 'Exclusion buffer (blocks)', 0, 0, 1, True),
    p('iterations', 'Boosting iterations', 100, 10, 200, True),
    p('leaves', 'Maximum leaves', 15, 3, 31, True),
)
PHASE_P = (
    p('reference_row', 'Reference pixel row (zero-based)', 0, 0, 2000000, True),
    p(
        'reference_col',
        'Reference pixel column (zero-based)',
        0,
        0,
        2000000,
        True,
    ),
    p('reference_phase', 'Known reference phase (rad)', 0, -1e6, 1e6),
    p('min_coherence', 'Minimum coherence', 0.3, 0.001, 1),
    p('max_iterations', 'Maximum solver iterations', 2000, 100, 5000, True),
)
JOINT_IDS = {
    'joint_lai',
    'joint_cab',
    'joint_lai_sd',
    'joint_cab_sd',
    'joint_parameter_correlation',
    'joint_effective_hypotheses',
}
LUT_IDS |= JOINT_IDS
JOINT_P = LUT_SD + (
    p('band_correlation', 'Common band error correlation', 0, -0.32, 0.95),
)
TWO_ANCHOR = refl(
    'fine_before',
    'coarse_before',
    'fine_after',
    'coarse_after',
    'coarse_target',
)
TWO_P = (
    p('block_cells', 'Coarse block width in fine cells', 2, 2, 32, True),
    p('radius', 'Neighborhood radius', 2, 1, 8, True),
    p('spectral_sd', 'Spectral similarity SD', 0.1, 0.001, 1),
    p('spatial_sd', 'Spatial weight SD', 2, 0.1, 20),
    p('target_fraction', 'Relative target time', 0.5, 0.001, 0.999),
)
METHODS = (
    m(
        'joint_lai',
        'Biophysical',
        'Joint Bayesian LAI posterior mean',
        SPECTRUM,
        'm2/m2',
        'Joint LAI/chlorophyll spectral library and correlated Gaussian errors.',
        JOINT_P,
    ),
    m(
        'joint_cab',
        'Biophysical',
        'Joint Bayesian chlorophyll posterior mean',
        SPECTRUM,
        'ug/cm2',
        'Joint LAI/Cab posterior marginal mean.',
        JOINT_P,
    ),
    m(
        'joint_lai_sd',
        'Biophysical',
        'Joint retrieval LAI posterior SD',
        SPECTRUM,
        'm2/m2',
        'Conditional marginal uncertainty.',
        JOINT_P,
    ),
    m(
        'joint_cab_sd',
        'Biophysical',
        'Joint retrieval chlorophyll posterior SD',
        SPECTRUM,
        'ug/cm2',
        'Conditional marginal uncertainty.',
        JOINT_P,
    ),
    m(
        'joint_parameter_correlation',
        'Biophysical',
        'Posterior LAI–chlorophyll correlation',
        SPECTRUM,
        'index',
        'Per-pixel posterior parameter tradeoff diagnostic.',
        JOINT_P,
    ),
    m(
        'joint_effective_hypotheses',
        'Biophysical',
        'Effective posterior library hypotheses',
        SPECTRUM,
        'count',
        'Inverse concentration of discrete posterior masses; depends on library discretization.',
        JOINT_P,
    ),
    m(
        'fusion_two_anchor',
        'Fusion',
        'Two-anchor support-constrained temporal fusion',
        TWO_ANCHOR,
        'reflectance',
        'Bracketing reference pairs, exact coarse support constraint; not ESTARFM.',
        TWO_P,
    ),
    m(
        'fusion_anchor_disagreement',
        'Fusion',
        'Two-anchor fusion disagreement',
        TWO_ANCHOR,
        'reflectance',
        'Absolute difference between independent anchor predictions; not calibrated uncertainty.',
        TWO_P,
    ),
    m(
        'cloud_calibrated_probability',
        'Quality',
        'Spatially calibrated cloud probability',
        refl('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
        + (('training', 'class'),),
        'fraction',
        'Independent outer validation and inner temperature calibration; user supplied labels.',
        CLOUD_CV,
    ),
    m(
        'shadow_calibrated_probability',
        'Quality',
        'Spatially calibrated shadow probability',
        refl('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
        + (('training', 'class'),),
        'fraction',
        'Independent outer validation and inner temperature calibration; user supplied labels.',
        CLOUD_CV,
    ),
    m(
        'insar_phase_wls',
        'Radar',
        'Reference-anchored weighted phase reconstruction',
        (('phase', 'wrapped_phase'), ('coherence', 'fraction')),
        'radian',
        'Connected coherent phase gradients; weighted sparse least-squares, anchored reference; residuals may indicate inconsistency.',
        PHASE_P,
    ),
    m(
        'insar_relative_range',
        'Radar',
        'Conditional relative radar line-of-sight range',
        (('phase', 'wrapped_phase'), ('coherence', 'fraction')),
        'm',
        'Reference-relative WLS phase scaled by wavelength/(4π); external orbit/topography/atmosphere corrections and sign convention required.',
        PHASE_P
        + (
            p('wavelength_m', 'Radar wavelength (m)', 0.055465, 0.001, 10),
            p('range_sign', 'Phase-to-range sign (+1 or -1)', 1, -1, 1, True),
        ),
    ),
    m(
        'sar_dual_entropy',
        'Radar',
        'Dual-pol covariance entropy',
        DUAL_COV,
        'fraction',
        'Normalized two-eigenvalue entropy of a calibrated Hermitian covariance; not quad-pol H/A/alpha.',
    ),
    m(
        'sar_dual_purity',
        'Radar',
        'Dual-pol covariance purity',
        DUAL_COV,
        'fraction',
        'Normalized eigenvalue contrast of positive semidefinite covariance.',
    ),
    m(
        'sar_dual_minor_fraction',
        'Radar',
        'Dual-pol minor eigenvalue fraction',
        DUAL_COV,
        'fraction',
        'Fraction of covariance power in minor eigenmode.',
    ),
    m(
        'brdf_ross_li',
        'Preprocessing',
        'RossThick LiSparse reciprocal BRDF normalization',
        refl('reflectance', 'f_iso', 'f_vol', 'f_geo'),
        'reflectance',
        'Externally fitted band coefficients; source/target constant viewing geometries; c-factor correction.',
        BRDF_P,
    ),
    m(
        'fusion_support_temporal',
        'Fusion',
        'Support-constrained spatiotemporal reflectance fusion',
        refl('fine_before', 'coarse_before', 'coarse_after'),
        'reflectance',
        'Coarse inputs replicated on exact nested native support; local weighted temporal transfer with coarse mean conservation; not STARFM.',
        (
            p(
                'block_cells',
                'Coarse block width in fine cells',
                2,
                2,
                32,
                True,
            ),
            p('radius', 'Neighborhood radius', 2, 1, 8, True),
            p('spectral_sd', 'Spectral similarity SD', 0.1, 0.001, 1),
            p('spatial_sd', 'Spatial weight SD (cells)', 2, 0.1, 20),
        ),
    ),
    m(
        'cloud_probability_model',
        'Quality',
        'Spatially validated boosted cloud probability',
        refl('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
        + (('training', 'class'),),
        'fraction',
        'Labels 1 clear, 2 cloud, 3 shadow, 0 unlabeled; user-trained boosting and spatial out-of-fold diagnostics.',
        CLOUD_CV,
    ),
    m(
        'shadow_probability_model',
        'Quality',
        'Spatially validated boosted shadow probability',
        refl('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
        + (('training', 'class'),),
        'fraction',
        'Same supervised three-class model; probabilities conditional on supplied label sample.',
        CLOUD_CV,
    ),
    m(
        'spectral_rx',
        'Spectral',
        'Regularized global RX spectral anomaly',
        refl('band1', 'band2', 'band3', 'band4', 'band5', 'band6'),
        'index',
        'Global regularized covariance Mahalanobis distance, 6–64 wavelengths; descriptive anomaly score.',
        SPECTRAL_COV,
    ),
    m(
        'spectral_mnf',
        'Spectral',
        'Minimum noise fraction component',
        refl('band1', 'band2', 'band3', 'band4', 'band5', 'band6'),
        'index',
        'Noise covariance from adjacent spectral differences; generalized eigenanalysis, globally fitted.',
        SPECTRAL_COV + (p('component', 'MNF component', 1, 1, 64, True),),
    ),
    m(
        'spectral_matched_filter',
        'Spectral',
        'Regularized target spectral matched filter',
        SPECTRUM + (('calibration', 'class'),),
        'index',
        'Mask 1=background, 2=target. Background covariance and target mean estimated from supplied spectra.',
        SPECTRAL_COV,
    ),
    m(
        'lai_library_mean',
        'Biophysical',
        'Bayesian spectral library LAI posterior mean',
        SPECTRUM,
        'm2/m2',
        'Supplied simulated or measured spectral library with LAI and prior masses; independent Gaussian band errors.',
        LUT_SD,
    ),
    m(
        'lai_library_sd',
        'Biophysical',
        'Bayesian spectral library LAI posterior SD',
        SPECTRUM,
        'm2/m2',
        'Conditional posterior spread of finite supplied library.',
        LUT_SD,
    ),
    m(
        'lai_library_misfit',
        'Biophysical',
        'Minimum spectral library chi-square misfit',
        SPECTRUM,
        'index',
        'Minimum squared standardized spectral residual; diagnostic for out-of-library conditions.',
        LUT_SD,
    ),
    m(
        'align_area_mean',
        'Preprocessing',
        'Exact nested-grid area mean',
        (('target', 'template'), ('source', 'numeric')),
        'source_band',
        'Same projected metre CRS and exact integer nested grids; no spatial sharpening; valid support threshold.',
        (p('minimum_coverage', 'Minimum valid source fraction', 0.8, 0.01, 1),),
    ),
    m(
        'align_area_coverage',
        'Preprocessing',
        'Nested-grid valid support fraction',
        (('target', 'template'), ('source', 'numeric')),
        'fraction',
        'Fraction of contributing native source cells with finite measurements; target footprint contained in source.',
        (p('minimum_coverage', 'Diagnostic support threshold', 0.8, 0.01, 1),),
    ),
    m(
        'continuous_reference_error',
        'Validation',
        'Independent continuous reference residuals',
        numeric('prediction', 'reference'),
        'source',
        'Paired aligned same-quantity measurements; bias, RMSE, MAE, NMAD, correlation and mask disagreement; reference independence externally established.',
    ),
    m(
        'binary_reference_error',
        'Validation',
        'Binary cloud/quality reference error map',
        (('prediction', 'class'), ('reference', 'class')),
        'class',
        '0 TN, 1 FP, 2 FN, 3 TP; both reference classes required; precision, recall, F1, IoU and balanced accuracy.',
    ),
    m(
        'fusion_gls',
        'Fusion',
        'Covariance-aware multi-sensor fusion',
        FUSION,
        'source',
        'Two aligned observations of same quantity and supplied standard deviations; correlated GLS.',
        FUSION_P,
    ),
    m(
        'fusion_gls_sd',
        'Fusion',
        'Fused estimate standard uncertainty',
        FUSION,
        'source',
        'Conditional GLS uncertainty; supplied errors and correlation.',
        FUSION_P,
    ),
    m(
        'fusion_discrepancy',
        'Fusion',
        'Standardized inter-sensor discrepancy',
        FUSION,
        'index',
        'Signed difference normalized by propagated difference uncertainty; not a calibrated p-value.',
        FUSION_P,
    ),
    m(
        'canopy_lai',
        'Biophysical',
        'Effective canopy LAI from gap fraction',
        (('gap', 'fraction'),),
        'm2/m2',
        'Beer-Lambert directional gap inversion with externally supplied extinction and clumping; no automatic optical LAI retrieval.',
        CANOPY,
    ),
    m(
        'canopy_fpar_proxy',
        'Biophysical',
        'Conditional canopy PAR absorption proxy',
        (('gap', 'fraction'),),
        'fraction',
        'Gap-derived LAI and supplied PAR extinction, ignores scattering and background absorption.',
        CANOPY,
    ),
    m(
        'spectral_kmeans',
        'Classification',
        'Unsupervised standardized spectral K-means',
        SPECTRUM,
        'class',
        'Deterministic seeded cluster fitting on complete spectra; cluster IDs are not semantic classes.',
        CLUSTER,
    ),
    m(
        'spectral_kmeans_distance',
        'Classification',
        'Spectral cluster residual distance',
        SPECTRUM,
        'index',
        'Standardized distance to nearest fitted cluster center; not calibrated anomaly probability.',
        CLUSTER,
    ),
    m(
        'cloud_shadow_candidates',
        'Quality',
        'Geometric dark-land cloud-shadow candidates',
        (('cloud', 'class'), ('nir', 'reflectance'), ('land', 'class')),
        'class',
        'Cloud mask 1=candidate, land mask 1=land; supplied cloud height and solar geometry, 1=shadow candidate.',
        SHADOW,
    ),
    m(
        'cloud_shadow_clear',
        'Quality',
        'Candidate cloud/shadow clear mask',
        (('cloud', 'class'), ('nir', 'reflectance'), ('land', 'class')),
        'class',
        'Cloud mask 1=candidate, land mask 1=land; output 1=retain, 0=cloud or projected dark-land shadow candidate.',
        SHADOW,
    ),
    m(
        'sar_calibrated_power',
        'Radar',
        'LUT-based SAR amplitude power calibration',
        (
            ('amplitude', 'numeric'),
            ('gain', 'positive_gain'),
            ('noise', 'power'),
        ),
        'linear_power',
        'Supplied interpolated amplitude gain and calibrated noise power; explicit convention, not mission metadata parsing.',
    ),
    m(
        'insar_wrapped_phase',
        'Radar',
        'Coregistered SLC interferometric phase',
        COMPLEX,
        'radian',
        'Coregistered complex inputs, master times conjugate slave; no orbit/topography subtraction or unwrapping.',
    ),
    m(
        'insar_coherence',
        'Radar',
        'Local complex interferometric coherence',
        COMPLEX,
        'fraction',
        'Common valid SLC support, local sample coherence; no unwrapping or displacement inversion.',
        (
            p('radius', 'Window radius (cells)', 2, 1, 10, True),
            p('min_samples', 'Minimum paired samples', 5, 2, 441, True),
        ),
    ),
    m(
        'cloud_candidates',
        'Quality',
        'Spectral bright-cloud candidates',
        refl('blue', 'green', 'red', 'nir', 'swir1'),
        'class',
        '1=candidate cloud, 0=not candidate; threshold-based diagnostic, not validated cloud truth.',
        (
            p('visible_min', 'Minimum visible reflectance', 0.35, 0, 1),
            p('whiteness_max', 'Maximum visible whiteness', 0.12, 0, 1),
            p('swir_min', 'Minimum SWIR reflectance', 0.18, 0, 1),
        ),
    ),
    m(
        'spatial_nested_svm',
        'Classification',
        'Nested spatial SVM model selection',
        SPECTRUM + (('training', 'class'),),
        'class',
        'Outer spatial folds excluded from inner hyperparameter tuning; fixed three-C candidate grid and training-only scaling.',
        (
            p('block_m', 'Block width (m)', 100, 1, 100000),
            p('folds', 'Spatial folds', 5, 4, 10, True),
            p('buffer_blocks', 'Block exclusion buffer', 0, 0, 1, True),
            p('c', 'Central C', 10, 0.01, 1000),
            p('gamma', 'RBF gamma', 0.25, 0.0001, 100),
        ),
    ),
    m(
        'register_subpixel',
        'Preprocessing',
        'Subpixel translation refinement',
        numeric('reference', 'candidate') + (('calibration', 'class'),),
        'source',
        'Bounded integer correlation followed by continuous bilinear refinement on fixed complete stable support; mask 2 is held-out radiometric validation.',
        (
            p('max_shift', 'Maximum shift (pixels)', 4, 1, 16, True),
            p('min_overlap', 'Minimum calibration overlap', 0.8, 0.5, 1),
            p('min_correlation', 'Minimum peak correlation', 0.8, 0.1, 1),
            p('peak_margin', 'Minimum peak separation', 0.03, 0.0001, 1),
        ),
    ),
    m(
        'season_peak',
        'Time Series',
        'Harmonic seasonal peak phase',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'time',
        'Phase relative to first acquisition, modulo period; detrended seasonal model.',
        SEASON,
    ),
    m(
        'season_start',
        'Time Series',
        'Harmonic season onset phase',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'time',
        'Relative amplitude threshold rising crossing, modulo period.',
        SEASON,
    ),
    m(
        'season_end',
        'Time Series',
        'Harmonic season end phase',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'time',
        'Relative amplitude threshold falling crossing, modulo period.',
        SEASON,
    ),
    m(
        'season_duration',
        'Time Series',
        'Harmonic season duration',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'time',
        'Duration above relative seasonal threshold; detrended first harmonic approximation.',
        SEASON,
    ),
    m(
        'segmented_count',
        'Time Series',
        'Penalized multiple mean-shift count',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'count',
        'Exact penalized least-squares multiple mean shifts; not a significance test.',
        SEGMENT,
    ),
    m(
        'segmented_first_break',
        'Time Series',
        'First penalized mean-shift time',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'time',
        'First selected split midpoint; no break becomes NoData.',
        SEGMENT,
    ),
    m(
        'lst_correlated_uncertainty',
        'Thermal',
        'Correlated physical LST uncertainty',
        THERMAL_ROLES
        + (
            ('radiance_sd', 'radiance_sd'),
            ('emissivity_sd', 'fraction_sd'),
            ('transmittance_sd', 'fraction_sd'),
            ('upwelling_sd', 'radiance_sd'),
            ('downwelling_sd', 'radiance_sd'),
        ),
        'K',
        'Constant 5x5 correlation matrix in order radiance, emissivity, transmittance, upwelling, downwelling; per-pixel SDs; first-order conditional.',
        (
            p('k1', 'K1 radiance constant', 774.8853, 0.000001, 1e7),
            p('k2', 'K2 temperature constant', 1321.0789, 0.000001, 1e7),
        )
        + CORRELATIONS,
    ),
    m(
        'spectral_absorption_depth',
        'Spectral',
        'Continuum-removed maximum absorption depth',
        refl('band1', 'band2', 'band3', 'band4', 'band5', 'band6'),
        'fraction',
        '6–64 positive wavelength values in nm; complete spectra and upper convex continuum.',
    ),
    m(
        'spectral_absorption_center',
        'Spectral',
        'Continuum-removed absorption center',
        refl('band1', 'band2', 'band3', 'band4', 'band5', 'band6'),
        'nm',
        'Deepest sampled absorption band; featureless spectra excluded.',
    ),
    m(
        'spectral_absorption_area',
        'Spectral',
        'Continuum-removed integrated absorption',
        refl('band1', 'band2', 'band3', 'band4', 'band5', 'band6'),
        'nm',
        'Trapezoidal integration of continuum-removed absorption in physical wavelength units.',
    ),
    m(
        'spectral_endmembers',
        'Spectral',
        'Successive projection endmember candidates',
        refl('band1', 'band2', 'band3', 'band4', 'band5', 'band6'),
        '',
        'Separable linear mixing and full rank assumptions; returns candidate spectra, not verified pure classes.',
        (p('endmembers', 'Number of endmember candidates', 3, 2, 8, True),),
    ),
    m(
        'lst_uncertainty',
        'Thermal',
        'Physical LST propagated uncertainty',
        THERMAL_ROLES
        + (
            ('radiance_sd', 'radiance_sd'),
            ('emissivity_sd', 'fraction_sd'),
            ('transmittance_sd', 'fraction_sd'),
            ('upwelling_sd', 'radiance_sd'),
            ('downwelling_sd', 'radiance_sd'),
        ),
        'K',
        'Independent first-order input uncertainties; no covariance or structural model discrepancy.',
        (
            p('k1', 'K1 radiance constant', 774.8853, 0.000001, 1e7),
            p('k2', 'K2 temperature constant', 1321.0789, 0.000001, 1e7),
        ),
    ),
    m(
        'sar_terrain_volume',
        'Radar',
        'Angular SAR volume-scattering slope correction',
        SAR_TERRAIN,
        'linear_power',
        'Angular volume scattering model with supplied sensor-facing azimuth; active layover and shadow removed; not area-based RTC.',
        SAR_GEOM,
    ),
    m(
        'sar_terrain_validity',
        'Radar',
        'Angular SAR terrain validity mask',
        SAR_TERRAIN,
        'class',
        'Local angular active layover/shadow mask; passive distortion not reconstructed.',
        SAR_GEOM,
    ),
    m(
        'register_translation',
        'Preprocessing',
        'Integer translation co-registration',
        numeric('reference', 'candidate') + (('calibration', 'class'),),
        'source',
        'Exhaustive normalized cross-correlation in stable mask; same nominal grid; no wrap or subpixel accuracy claim.',
        (
            p('max_shift', 'Maximum shift (pixels)', 4, 1, 16, True),
            p('min_overlap', 'Minimum calibration overlap', 0.8, 0.5, 1),
            p('min_correlation', 'Minimum peak correlation', 0.8, 0.1, 1),
            p('peak_margin', 'Minimum peak separation', 0.03, 0.0001, 1),
        ),
    ),
    m(
        'spatial_rf_cv',
        'Classification',
        'Random forest with spatial cross-validation',
        SPECTRUM + (('training', 'class'),),
        'class',
        'Fixed hyperparameters, every labeled pixel held out once, final map refit; no external accuracy claim.',
        CV
        + (
            p('trees', 'Number of trees', 64, 16, 256, True),
            p('max_depth', 'Maximum tree depth', 12, 2, 30, True),
            p('min_leaf', 'Minimum leaf samples', 2, 1, 30, True),
            p('seed', 'Random seed', 42, 0, 2147483647, True),
        ),
    ),
    m(
        'spatial_svm_cv',
        'Classification',
        'RBF SVM with spatial cross-validation',
        SPECTRUM + (('training', 'class'),),
        'class',
        'Training-only scaling in every spatial fold, fixed hyperparameters, final map refit.',
        CV
        + (
            p('c', 'Regularization C', 10, 0.01, 1000),
            p('gamma', 'RBF gamma', 0.25, 0.0001, 100),
        ),
    ),
    m(
        'spatial_lda_cv',
        'Classification',
        'Shrinkage LDA with spatial cross-validation',
        SPECTRUM + (('training', 'class'),),
        'class',
        'Equal prior, training-only covariance, every labeled pixel held out once.',
        CV + (p('shrinkage', 'Covariance shrinkage', 0.1, 0.001, 1),),
    ),
    m(
        'atmospheric_reflectance',
        'Preprocessing',
        'Conditional Lambertian atmospheric correction',
        refl('toa', 'path')
        + (('transmission', 'transmittance'), ('spherical_albedo', 'fraction')),
        'reflectance',
        'Supplied band atmospheric path reflectance, combined transmission and spherical albedo; no aerosol retrieval.',
    ),
    m(
        'robust_harmonization',
        'Preprocessing',
        'Robust cross-scene radiometric harmonization',
        refl('candidate', 'reference') + (('calibration', 'class'),),
        'reflectance',
        'Stable mask 1 fits Huber regression, mask 2 evaluates independent labeled pixels.',
        (
            p('huber_k', 'Huber tuning constant', 1.345, 0.5, 5),
            p('iterations', 'Maximum iterations', 80, 10, 200, True),
        ),
    ),
    m(
        'irmad',
        'Change',
        'Iteratively reweighted MAD',
        refl(
            'red_before',
            'nir_before',
            'swir_before',
            'red_after',
            'nir_after',
            'swir_after',
        ),
        'index',
        'Chi-square survival reweighting of canonical alteration; convergence reported; no calibrated significance.',
        (
            p('iterations', 'Maximum iterations', 60, 2, 100, True),
            p(
                'tolerance',
                'Canonical correlation tolerance',
                0.0001,
                1e-8,
                0.01,
            ),
        ),
    ),
    m(
        'cloud_buffer',
        'Quality',
        'Conservative cloud and invalid-pixel buffer',
        (('qa', 'class'),),
        'class',
        'Binary clear mask, Euclidean disk in pixel units; original NoData retained.',
        (p('radius', 'Buffer radius (cells)', 2, 1, 20, True),),
    ),
    m(
        'series_break_time',
        'Time Series',
        'Single mean-shift breakpoint time',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'time',
        'Least-squares single mean shift; actual time midpoint; descriptive.',
        (p('min_segment', 'Minimum observations per segment', 3, 2, 16, True),),
    ),
    m(
        'series_break_jump',
        'Time Series',
        'Single breakpoint mean shift',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'source',
        'After minus before segment mean at best split.',
        (p('min_segment', 'Minimum observations per segment', 3, 2, 16, True),),
    ),
    m(
        'series_break_strength',
        'Time Series',
        'Single breakpoint explained variance',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'fraction',
        'Fraction of centered sum of squares explained by one split; not a p-value.',
        (p('min_segment', 'Minimum observations per segment', 3, 2, 16, True),),
    ),
    m(
        'sar_gamma_map',
        'Radar',
        'Gamma MAP adaptive speckle filtering',
        (('power', 'power'),),
        'linear_power',
        'Calibrated intensity; Gamma multiplicative noise with specified equivalent number of looks.',
        (
            p('radius', 'Window radius (cells)', 2, 1, 10, True),
            p('enl', 'Equivalent number of looks', 4, 1, 1000),
        ),
    ),
    m(
        'sar_log_change',
        'Radar',
        'Paired SAR log-ratio change',
        (('before', 'power'), ('after', 'power')),
        'dB',
        'Comparable acquisition geometry, polarization and power calibration; positive paired observations.',
    ),
    m(
        'sar_gamma0_flat',
        'Radar',
        'Flat-earth sigma0 to gamma0',
        (('sigma0', 'power'), ('incidence', 'slope')),
        'linear_power',
        'Sigma0 divided by cosine of incidence angle; flat-earth normalization only, not terrain flattening.',
    ),
    m(
        'mad_distance',
        'Change',
        'Canonical multivariate alteration distance',
        refl(
            'red_before',
            'nir_before',
            'swir_before',
            'red_after',
            'nir_after',
            'swir_after',
        )
        + (('calibration', 'class'),),
        'index',
        'Canonical correlation on designated stable pixels; three standardized alteration components; descriptive distance, no calibrated probability.',
    ),
    m(
        'surface_temperature_rte',
        'Thermal',
        'Atmosphere-corrected single-channel LST',
        (
            ('radiance', 'radiance'),
            ('emissivity', 'emissivity'),
            ('transmittance', 'transmittance'),
            ('upwelling', 'radiance'),
            ('downwelling', 'radiance'),
        ),
        'K',
        'External band-specific atmospheric radiance and transmittance required.',
        (
            p('k1', 'K1 radiance constant', 774.8853, 0.000001, 1e7),
            p('k2', 'K2 temperature constant', 1321.0789, 0.000001, 1e7),
        ),
    ),
    m(
        'topographic_c',
        'Preprocessing',
        'Terrain illumination C correction',
        (
            ('reflectance', 'reflectance'),
            ('slope', 'slope'),
            ('aspect', 'aspect'),
            ('calibration', 'class'),
        ),
        'reflectance',
        'Calibration mask=1 in homogeneous cover; grid-referenced solar geometry; shaded cells excluded.',
        (
            p('solar_zenith', 'Solar zenith (degrees)', 30, 0, 85),
            p('solar_azimuth', 'Solar azimuth (grid degrees)', 135, 0, 360),
            p('min_cosine', 'Minimum illumination cosine', 0.1, 0.01, 1),
        ),
    ),
    m(
        'ndvi_uncertainty',
        'Optical',
        'NDVI propagated standard uncertainty',
        refl('nir', 'red')
        + (('nir_sd', 'nonnegative'), ('red_sd', 'nonnegative')),
        'index',
        'First-order delta method; supplied reflectance SDs and same-cell correlation.',
        (
            p('correlation', 'NIR/red error correlation', 0, -1, 1),
            p('min_sum', 'Minimum absolute band sum', 0.01, 1e-8, 1),
        ),
    ),
    m(
        'change_vector',
        'Change',
        'Multiband change vector magnitude',
        refl(
            'red_before',
            'nir_before',
            'swir_before',
            'red_after',
            'nir_after',
            'swir_after',
        ),
        'reflectance',
        'Euclidean length of paired spectral change vector.',
    ),
    m(
        'change_mahalanobis',
        'Change',
        'Stable-reference covariance change distance',
        refl(
            'red_before',
            'nir_before',
            'swir_before',
            'red_after',
            'nir_after',
            'swir_after',
        )
        + (('calibration', 'class'),),
        'index',
        'Stable calibration mask=1, covariance shrinkage; descriptive multivariate distance.',
    ),
    m(
        'spatial_lda',
        'Classification',
        'Regularized LDA with spatial holdout',
        SPECTRUM + (('training', 'class'),),
        'class',
        'Equal-prior shared covariance classifier; disjoint spatial blocks and optional training buffer.',
        (
            p('block_m', 'Block width (m)', 100, 1, 100000),
            p('folds', 'Spatial fold count', 5, 3, 10, True),
            p('heldout_fold', 'Held-out fold', 0, 0, 9, True),
            p(
                'buffer_blocks',
                'Training exclusion buffer (blocks)',
                0,
                0,
                1,
                True,
            ),
            p('shrinkage', 'Covariance shrinkage', 0.1, 0.001, 1),
        ),
    ),
    m(
        'series_median',
        'Time Series',
        'Multi-acquisition median composite',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'source',
        '6–64 aligned acquisitions; at least two valid observations.',
    ),
    m(
        'series_count',
        'Time Series',
        'Multi-acquisition observation count',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'count',
        '6–64 aligned acquisitions; count of quality-screened observations.',
    ),
    m(
        'series_slope',
        'Time Series',
        'Multi-acquisition linear trend',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'source/time',
        '6–64 aligned acquisitions with actual times and per-pixel missingness.',
    ),
    m(
        'series_amplitude',
        'Time Series',
        'Seasonal harmonic amplitude',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'source',
        'Linear trend plus first harmonic, fixed period; at least six valid observations.',
        (p('period', 'Seasonal period (time units)', 365, 0.0001, 1e6),),
    ),
    m(
        'series_harmonic_rmse',
        'Time Series',
        'Seasonal model residual RMSE',
        numeric('date1', 'date2', 'date3', 'date4', 'date5', 'date6'),
        'source',
        'In-sample seasonal model residual; not forecast validation.',
        (p('period', 'Seasonal period (time units)', 365, 0.0001, 1e6),),
    ),
    m(
        'true_color',
        'Spectral',
        'True-color reflectance composite',
        refl('red', 'green', 'blue'),
        'reflectance',
        'Calibrated [0,1] reflectance RGB channels; common validity mask, no display stretch.',
    ),
    m(
        'false_color',
        'Spectral',
        'False-color NIR / red / green composite',
        refl('nir', 'red', 'green'),
        'reflectance',
        'Calibrated [0,1] reflectance channels assigned to RGB in NIR/red/green order; no display stretch.',
    ),
    m(
        'calibrated_reflectance',
        'Preprocessing',
        'Calibrated reflectance export',
        refl('band'),
        'reflectance',
        'Explicit source scale and offset; no atmospheric correction.',
    ),
    m(
        'align_continuous',
        'Preprocessing',
        'Align continuous band (bilinear)',
        (('target', 'template'), ('source', 'numeric')),
        'source_band',
        'Explicit reprojection to target grid; target NoData retained; no QA in this alignment operation.',
    ),
    m(
        'align_categorical',
        'Preprocessing',
        'Align categorical band (nearest)',
        (('target', 'template'), ('source', 'class')),
        'class',
        'Nearest-neighbor reprojection to target grid; target NoData retained; no QA in this alignment operation.',
    ),
    m(
        'ndvi_change',
        'Change',
        'NDVI change (after minus before)',
        refl('nir_before', 'red_before', 'nir_after', 'red_after'),
        'index',
        'Paired comparable surface reflectance; separate acquisition quality masks recommended.',
    ),
    m(
        'dnbr',
        'Change',
        'Differenced NBR (before minus after)',
        refl('nir_before', 'swir_before', 'nir_after', 'swir_after'),
        'index',
        'Pre-fire NBR minus post-fire NBR; not automatically calibrated burn severity.',
    ),
    m(
        'sar_lee',
        'Radar',
        'Lee-type adaptive speckle filter',
        (('power', 'power'),),
        'linear_power',
        'Local multiplicative noise model with supplied equivalent number of looks; not a terrain correction.',
        (
            p('radius', 'Window radius (cells)', 2, 1, 10, True),
            p('enl', 'Equivalent number of looks', 4, 1, 1000),
        ),
    ),
    m(
        'temporal_sen',
        'Time Series',
        'Theil–Sen temporal slope',
        TIMES,
        'source/time',
        'Median pairwise slope at supplied acquisition times; requires at least three valid observations.',
        TIME,
    ),
    m(
        'temporal_trend_se',
        'Time Series',
        'OLS temporal slope standard error',
        TIMES,
        'source/time',
        'Conditional classical OLS standard error, at least three valid observations; independent homoscedastic residual assumption.',
        TIME,
    ),
    m(
        'spectral_unmix',
        'Spectral',
        'Fully constrained spectral abundance',
        SPECTRUM + (('training', 'class'),),
        'fraction',
        'Endmember class means from labeled pixels; nonnegative fractions sum to one, selected class abundance.',
        (p('target_class', 'Target endmember class', 1, 1, 65535, True),),
    ),
    m(
        'spectral_unmix_rmse',
        'Spectral',
        'Spectral mixture reconstruction RMSE',
        SPECTRUM + (('training', 'class'),),
        'reflectance',
        'Residual RMSE of fully constrained linear mixture fit; not independent classification accuracy.',
    ),
    m(
        'stratified_accuracy',
        'Classification',
        'Map-stratified area-adjusted accuracy',
        (('prediction', 'class'), ('reference', 'class')),
        '',
        'Reference NoData outside validation sample; assumes simple random sampling within each mapped class, reports area-adjusted matrix and OA SE; design must be user-verified.',
    ),
    m('ndvi', 'Optical', 'NDVI — vegetation', refl('nir', 'red'), 'index', OPT),
    m(
        'evi',
        'Optical',
        'EVI — enhanced vegetation',
        refl('nir', 'red', 'blue'),
        'index',
        OPT,
    ),
    m(
        'evi2',
        'Optical',
        'EVI2 — two-band enhanced vegetation',
        refl('nir', 'red'),
        'index',
        OPT,
    ),
    m(
        'savi',
        'Optical',
        'SAVI — soil adjusted vegetation',
        refl('nir', 'red'),
        'index',
        OPT,
        (p('soil_l', 'Soil adjustment L', 0.5, 0, 1),),
    ),
    m(
        'msavi2',
        'Optical',
        'MSAVI2 — modified soil adjustment',
        refl('nir', 'red'),
        'index',
        OPT,
    ),
    m(
        'gndvi',
        'Optical',
        'GNDVI — green vegetation',
        refl('nir', 'green'),
        'index',
        OPT,
    ),
    m(
        'ndre',
        'Optical',
        'NDRE — red-edge vegetation',
        refl('nir', 'rededge'),
        'index',
        OPT,
    ),
    m(
        'ndwi',
        'Optical',
        'NDWI — open water (McFeeters)',
        refl('green', 'nir'),
        'index',
        OPT,
    ),
    m(
        'mndwi',
        'Optical',
        'MNDWI — modified water',
        refl('green', 'swir1'),
        'index',
        OPT,
    ),
    m(
        'ndmi',
        'Optical',
        'NDMI — vegetation moisture',
        refl('nir', 'swir1'),
        'index',
        OPT,
    ),
    m(
        'nbr',
        'Optical',
        'NBR — normalized burn ratio',
        refl('nir', 'swir2'),
        'index',
        OPT,
    ),
    m(
        'nbr2',
        'Optical',
        'NBR2 — SWIR burn ratio',
        refl('swir1', 'swir2'),
        'index',
        OPT,
    ),
    m(
        'ndbi',
        'Optical',
        'NDBI — built-up index',
        refl('swir1', 'nir'),
        'index',
        OPT,
    ),
    m(
        'bsi',
        'Optical',
        'BSI — bare soil',
        refl('swir1', 'red', 'nir', 'blue'),
        'index',
        OPT,
    ),
    m('ndsi', 'Optical', 'NDSI — snow', refl('green', 'swir1'), 'index', OPT),
    m(
        'arvi',
        'Optical',
        'ARVI — atmospherically resistant vegetation',
        refl('nir', 'red', 'blue'),
        'index',
        OPT,
    ),
    m(
        'osavi',
        'Optical',
        'OSAVI — optimized soil adjusted vegetation',
        refl('nir', 'red'),
        'index',
        OPT,
    ),
    m(
        'simple_ratio',
        'Optical',
        'Simple NIR / red ratio',
        refl('nir', 'red'),
        'index',
        OPT,
    ),
    m(
        'nirv',
        'Optical',
        'NIRv — NIR vegetation reflectance',
        refl('nir', 'red'),
        'reflectance',
        OPT,
    ),
    m(
        'ci_green',
        'Optical',
        'Green chlorophyll index',
        refl('nir', 'green'),
        'index',
        OPT,
    ),
    m(
        'sentinel_clear',
        'Quality',
        'Sentinel-2 SCL conservative clear mask',
        (('qa', 'class'),),
        'class',
        'Retains only SCL 4 vegetation, 5 non-vegetated, 6 water; 0 is NoData.',
    ),
    m(
        'landsat_clear',
        'Quality',
        'Landsat 8/9 Collection 2 QA_PIXEL clear mask',
        (('qa', 'class'),),
        'class',
        'Rejects fill, dilated cloud, cirrus, cloud, shadow and snow (bits 0–5); water retained.',
    ),
    m(
        'landsat_unsaturated',
        'Quality',
        'Landsat QA_RADSAT conservative mask',
        (('qa', 'class'),),
        'class',
        'Only zero flags are retained; rejects any saturation or other flagged condition.',
    ),
    m(
        'difference',
        'Change',
        'After minus before',
        numeric('before', 'after'),
        'source',
        'Comparable quantity and identical units; complete paired observations.',
    ),
    m(
        'relative_change',
        'Change',
        'Relative change (%)',
        numeric('before', 'after'),
        'percent',
        '100*(after-before)/abs(before); zero baseline becomes NoData.',
    ),
    m(
        'change_classes',
        'Change',
        'Thresholded change classes',
        numeric('before', 'after'),
        'class',
        '0 stable, 1 decrease, 2 increase; strict threshold in source units.',
        (T,),
    ),
    m(
        'transition_matrix',
        'Change',
        'Categorical transition matrix',
        CLASSES,
        '',
        'Class pairs and observed area; projected metre grid, no design-based area adjustment.',
    ),
    m(
        'brightness_temperature',
        'Thermal',
        'Planck brightness temperature',
        (('radiance', 'radiance'),),
        'K',
        'At-sensor radiance and sensor-specific K1/K2; not land surface temperature.',
        (
            p('k1', 'K1 radiance constant', 774.8853, 0.000001, 1e7),
            p('k2', 'K2 temperature constant (K)', 1321.0789, 0.000001, 1e7),
        ),
    ),
    m(
        'emissivity_temperature',
        'Thermal',
        'Emissivity-corrected temperature approximation',
        (('temperature', 'kelvin'), ('emissivity', 'emissivity')),
        'K',
        'Single-wavelength emissivity correction of brightness temperature; not a full atmospheric LST retrieval.',
        (p('wavelength_um', 'Effective wavelength (µm)', 10.9, 3, 20),),
    ),
    m(
        'temperature_celsius',
        'Thermal',
        'Kelvin to Celsius',
        (('temperature', 'kelvin'),),
        'degC',
        'Physical conversion, not a new retrieval.',
    ),
    m(
        'sar_db',
        'Radar',
        'Linear radar power to dB',
        (('power', 'power'),),
        'dB',
        'Calibrated linear power, not amplitude; zero becomes NoData.',
    ),
    m(
        'sar_linear',
        'Radar',
        'Radar dB to linear power',
        (('backscatter', 'db'),),
        'linear_power',
        'Inverse power logarithm; not radiometric calibration.',
    ),
    m(
        'sar_ratio',
        'Radar',
        'Cross/co-polarized power ratio',
        (('cross', 'power'), ('co', 'power')),
        'ratio',
        'Comparable calibrated linear power; zero co-polarized denominator excluded.',
    ),
    m(
        'dualpol_rvi',
        'Radar',
        'Dual-pol radar vegetation index proxy',
        (('cross', 'power'), ('co', 'power')),
        'index',
        '4*cross/(co+cross), a dual-pol proxy, not full-polarimetric RVI.',
    ),
    m(
        'temporal_mean',
        'Time Series',
        'Four-date mean',
        TIMES,
        'source',
        'Comparable quantity and units; available observations, at least two per pixel.',
    ),
    m(
        'temporal_median',
        'Time Series',
        'Four-date median composite',
        TIMES,
        'source',
        'Comparable quantity and units; available observations, at least two per pixel.',
    ),
    m(
        'temporal_count',
        'Time Series',
        'Valid observation count',
        TIMES,
        'count',
        'Counts finite, quality-screened acquisitions; zero is valid count.',
    ),
    m(
        'temporal_trend',
        'Time Series',
        'OLS temporal slope',
        TIMES,
        'source/time',
        'Actual numeric acquisition times; per-pixel OLS on at least three valid observations.',
        TIME,
    ),
    m(
        'pca',
        'Spectral',
        'Four-band PCA component',
        SPECTRUM,
        'reflectance',
        'Complete-case centered covariance PCA; signs anchored by largest loading; no standardization.',
        (p('component', 'Principal component', 1, 1, 4, True),),
    ),
    m(
        'spectral_angle',
        'Spectral',
        'Spectral angle between acquisitions',
        refl(
            'red_before',
            'nir_before',
            'swir_before',
            'red_after',
            'nir_after',
            'swir_after',
        ),
        'degrees',
        'Three comparable spectral bands per acquisition; angular difference, not classification.',
    ),
    m(
        'minimum_distance',
        'Classification',
        'Supervised minimum-distance classification',
        SPECTRUM + (('training', 'class'),),
        'class',
        'Positive integer training labels; class centroids in reflectance space, no independent accuracy implied.',
    ),
    m(
        'classification_accuracy',
        'Classification',
        'Classification reference agreement',
        (('prediction', 'class'), ('reference', 'class')),
        '',
        'Paired independent reference labels supplied by user; unweighted confusion matrix, overall accuracy, precision, recall and kappa; not area-adjusted.',
    ),
)
GAMMA_PARAMS = (
    p('enl_before', 'Before equivalent looks', 4, 0.1, 1000),
    p('enl_after', 'After equivalent looks', 4, 0.1, 1000),
    p('confidence', 'Confidence level', 0.95, 0.5, 0.999),
)
OVERLAP_PARAMS = (
    p('minimum_coverage', 'Minimum valid area fraction', 0.8, 0, 1),
)
METHODS = METHODS + (
    m(
        'sar_gamma_change_p',
        'Radar',
        'Gamma intensity change p-value',
        (('before', 'power'), ('after', 'power')),
        'probability',
        'Independent Gamma multilook intensity with supplied ENL; pointwise two-sided F test.',
        GAMMA_PARAMS,
    ),
    m(
        'sar_gamma_ratio_low',
        'Radar',
        'Gamma change lower confidence bound',
        (('before', 'power'), ('after', 'power')),
        'dB',
        'Pointwise independent Gamma ratio confidence lower bound.',
        GAMMA_PARAMS,
    ),
    m(
        'sar_gamma_ratio_high',
        'Radar',
        'Gamma change upper confidence bound',
        (('before', 'power'), ('after', 'power')),
        'dB',
        'Pointwise independent Gamma ratio confidence upper bound.',
        GAMMA_PARAMS,
    ),
    m(
        'align_overlap_mean',
        'Alignment',
        'Exact non-nested area-weighted alignment',
        numeric('target', 'source'),
        'source',
        'Same projected metre CRS; exact overlap of rectangular cells, valid support only.',
        OVERLAP_PARAMS,
    ),
    m(
        'align_overlap_coverage',
        'Alignment',
        'Exact non-nested valid area fraction',
        numeric('target', 'source'),
        'fraction',
        'Same projected metre CRS; includes partial extent and missing data.',
        OVERLAP_PARAMS,
    ),
)
QUALITY_ROLES = tuple(
    (f'observation{i}', 'reflectance') for i in range(1, 4)
) + tuple((f'quality{i}', 'fraction') for i in range(1, 4))
QUALITY_P = (
    p('minimum_observations', 'Minimum supported acquisitions', 2, 1, 3, True),
)
METHODS = METHODS + tuple(
    m(
        i,
        'Time Series',
        title,
        QUALITY_ROLES,
        unit,
        'Supplied quality weights; missing and zero-weight observations omitted.',
        QUALITY_P,
    )
    for i, title, unit in (
        (
            'quality_weighted_mean',
            'Quality-weighted reflectance composite',
            'reflectance',
        ),
        (
            'quality_weighted_sd',
            'Quality-weighted reflectance spread',
            'reflectance',
        ),
        (
            'quality_effective_count',
            'Quality-weighted effective observation count',
            'count',
        ),
    )
)
ATMOS_ROLES = refl('toa', 'path') + (
    ('transmission', 'transmittance'),
    ('spherical_albedo', 'fraction'),
)
ATMOS_ERRORS = (
    ('toa_sd', 'fraction_sd'),
    ('path_sd', 'fraction_sd'),
    ('transmission_sd', 'fraction_sd'),
    ('spherical_albedo_sd', 'fraction_sd'),
)
ATMOS_CONDITION = (
    p('min_denominator', 'Minimum inversion denominator', 0.01, 1e-8, 1),
)
ATMOS_CORR = tuple(
    p(
        'rho' + str(i) + str(j),
        'Correlation of atmospheric inputs '
        + str(i + 1)
        + ' and '
        + str(j + 1),
        0,
        -1,
        1,
    )
    for i in range(4)
    for j in range(i + 1, 4)
)
METHODS = METHODS + (
    m(
        'atmospheric_reflectance_sd',
        'Preprocessing',
        'Correlated atmospheric reflectance uncertainty',
        ATMOS_ROLES + ATMOS_ERRORS,
        'reflectance',
        'First-order Lambertian inversion uncertainty with supplied SD and positive-semidefinite correlations.',
        ATMOS_CONDITION + ATMOS_CORR,
    ),
    m(
        'atmospheric_reflectance_condition',
        'Preprocessing',
        'Atmospheric inversion sensitivity norm',
        ATMOS_ROLES,
        'unitless',
        'Euclidean norm of local inversion Jacobian; not a condition number or uncertainty estimate.',
        ATMOS_CONDITION,
    ),
)
WISHART_ROLES = tuple(
    (r + '_' + epoch, q) for epoch in ('before', 'after') for r, q in DUAL_COV
)
WISHART_P = (
    p('looks_before', 'Before equivalent looks', 8, 4, 1000),
    p('looks_after', 'After equivalent looks', 8, 4, 1000),
)
METHODS = METHODS + (
    m(
        'sar_wishart_statistic',
        'Radar',
        'Dual-pol complex Wishart change statistic',
        WISHART_ROLES,
        'index',
        'Independent positive-definite complex covariance estimates; likelihood ratio statistic.',
        WISHART_P,
    ),
    m(
        'sar_wishart_p',
        'Radar',
        'Dual-pol Wishart asymptotic p-value',
        WISHART_ROLES,
        'probability',
        'Asymptotic chi-square with four degrees of freedom; supplied effective looks; pointwise.',
        WISHART_P,
    ),
)
LOS_ROLES = (
    ('first_los', 'distance_m'),
    ('second_los', 'distance_m'),
    ('first_sd', 'distance_sd_m'),
    ('second_sd', 'distance_sd_m'),
    ('first_incidence', 'slope'),
    ('second_incidence', 'slope'),
    ('first_azimuth', 'aspect'),
    ('second_azimuth', 'aspect'),
)
LOS_PARAMS = (
    p('north_m', 'Prescribed north displacement (m)', 0, -1000, 1000),
    p('north_sd_m', 'Independent north uncertainty (m)', 0.02, 0, 1000),
    p('los_correlation', 'LOS error correlation', 0, -0.999, 0.999),
    p('max_condition', 'Maximum east/up geometry condition', 50, 1, 1000),
)
METHODS = METHODS + tuple(
    m(
        i,
        'Radar',
        title,
        LOS_ROLES,
        unit,
        'Two simultaneous LOS tracks, positive toward sensor; local ENU look geometry; prescribed north motion and uncertainty.',
        LOS_PARAMS,
    )
    for i, title, unit in (
        ('insar_east_displacement', 'Two-track east displacement', 'm'),
        ('insar_up_displacement', 'Two-track up displacement', 'm'),
        ('insar_east_sd', 'Two-track east displacement uncertainty', 'm'),
        ('insar_up_sd', 'Two-track up displacement uncertainty', 'm'),
        (
            'insar_east_up_correlation',
            'Two-track east/up error correlation',
            'unitless',
        ),
        (
            'insar_geometry_condition',
            'Two-track geometry condition number',
            'unitless',
        ),
    )
)
BY_ID = {x.id: x for x in METHODS}
assert len(BY_ID) == len(METHODS)
# Only operators with a proven finite dependency radius are eligible for tiles.
WINDOWED_IDS = {m.id for m in METHODS if m.group == 'Optical'} | {
    'calibrated_reflectance',
    'ndvi_change',
    'dnbr',
    'difference',
    'relative_change',
    'change_classes',
    'surface_temperature_rte',
    'brightness_temperature',
    'temperature_celsius',
    'lst_uncertainty',
    'lst_correlated_uncertainty',
    'sar_db',
    'sar_linear',
    'sar_ratio',
    'dualpol_rvi',
    'sar_log_change',
    'sar_lee',
    'sar_gamma_map',
    'cloud_buffer',
    'sentinel_clear',
    'landsat_clear',
    'landsat_unsaturated',
    'fusion_gls',
    'fusion_gls_sd',
    'fusion_discrepancy',
    'canopy_lai',
    'canopy_fpar_proxy',
}
WINDOWED_HALO = {'sar_lee', 'sar_gamma_map', 'cloud_buffer'}
HYPER_IDS |= GLOBAL_HYPER_IDS
WINDOWED_CUBES = SERIES_IDS | (
    HYPER_IDS - {'spectral_endmembers'} - GLOBAL_HYPER_IDS
)
WINDOWED_IDS |= {
    'atmospheric_reflectance_sd',
    'atmospheric_reflectance_condition',
    'sar_wishart_statistic',
    'sar_wishart_p',
}
WINDOWED_IDS |= {
    'insar_east_displacement',
    'insar_up_displacement',
    'insar_east_sd',
    'insar_up_sd',
    'insar_east_up_correlation',
    'insar_geometry_condition',
}
WINDOWED_IDS |= WINDOWED_CUBES | {
    'sar_gamma_change_p',
    'sar_gamma_ratio_low',
    'sar_gamma_ratio_high',
    'quality_weighted_mean',
    'quality_weighted_sd',
    'quality_effective_count',
}


def windowed_roles(operation, times):
    import math
    from analysis.science_raster import require

    if operation in WINDOWED_CUBES:
        require(
            6 <= len(times) <= 64
            and all(math.isfinite(t) for t in times)
            and all(b > a for a, b in zip(times, times[1:])),
            'Provide 6–64 increasing finite axis values.',
        )
        spectral = operation in HYPER_IDS
        require(not spectral or times[0] > 0, 'Wavelengths must be positive.')
        return tuple(
            (
                ('band' if spectral else 'date') + str(i + 1),
                'reflectance' if spectral else 'numeric',
            )
            for i in range(len(times))
        )
    require(
        not times, 'Axis values only accepted for variable-axis disk methods.'
    )
    return BY_ID[operation].roles


assert WINDOWED_IDS <= set(BY_ID)


def catalog():
    return [
        {
            'id': x.id,
            'group': x.group,
            'title': x.title,
            'roles': [{'id': r, 'quantity': q} for r, q in x.roles],
            'parameters': [
                dict(
                    zip(
                        (
                            'name',
                            'label',
                            'default',
                            'minimum',
                            'maximum',
                            'integer',
                        ),
                        v,
                    )
                )
                for v in x.parameters
            ],
            'unit': x.unit,
            'assumption': x.assumption,
            'variable_series': x.id in SERIES_IDS or x.id in HYPER_IDS,
            'axis': 'wavelength' if x.id in HYPER_IDS else 'time',
            'windowed': x.id in WINDOWED_IDS,
            'library': x.id in LUT_IDS,
            'joint_library': x.id in JOINT_IDS,
        }
        for x in METHODS
    ]
