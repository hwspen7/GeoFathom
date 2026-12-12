"""Scientific figure recipes and explicit input requirements.

The native terrain gallery supplies 24 data-dependent quick recipes; this catalog adds 16 basic and 178 professional recipes. A recipe is never enabled without its required data.
"""

# ID, display name, family, source type, required field bindings.
RECIPES = (
    ('multi_line', 'Multiple line series', 'Statistics', 'table', 'x columns'),
    ('grouped_bar', 'Grouped columns', 'Statistics', 'table', 'x columns'),
    ('stacked_bar', 'Stacked columns', 'Statistics', 'table', 'x columns'),
    ('horizontal_bar', 'Horizontal comparison', 'Statistics', 'table', 'x y'),
    ('lollipop', 'Lollipop comparison', 'Statistics', 'table', 'x y'),
    ('pie', 'Composition pie', 'Statistics', 'table', 'x y'),
    (
        'errorbar',
        'Asymmetric error bars',
        'Uncertainty',
        'table',
        'x y low high',
    ),
    (
        'uncertainty_band',
        'Profile / response uncertainty band',
        'Uncertainty',
        'table',
        'x y low high',
    ),
    ('stem', 'Stem plot', 'Statistics', 'table', 'x y'),
    ('step', 'Step plot', 'Statistics', 'table', 'x y'),
    (
        'violin',
        'Grouped violin distribution',
        'Distribution',
        'table',
        'y group',
    ),
    ('kde', 'Kernel density estimate', 'Distribution', 'table', 'y'),
    ('rug', 'Rug distribution', 'Distribution', 'table', 'y'),
    ('strip', 'Grouped strip distribution', 'Distribution', 'table', 'y group'),
    (
        'overlay_hist',
        'Overlaid group histograms',
        'Distribution',
        'table',
        'y group',
    ),
    (
        'normal_fit',
        'Histogram with normal reference density',
        'Distribution',
        'table',
        'y',
    ),
    (
        'correlation_matrix',
        'Pearson correlation matrix',
        'Relationships',
        'table',
        'columns',
    ),
    (
        'scatter_matrix',
        'Scatterplot matrix',
        'Relationships',
        'table',
        'columns',
    ),
    ('residual_fit', 'Residual versus fitted', 'Diagnostics', 'table', 'x y'),
    ('hexbin', 'Hexagonal frequency map', 'Relationships', 'table', 'x y'),
    ('bubble', 'Bubble scatter', 'Relationships', 'table', 'x y z'),
    (
        'scale_location',
        'Scale-location regression diagnostic',
        'Diagnostics',
        'table',
        'x y',
    ),
    (
        'parallel_coordinates',
        'Parallel coordinates',
        'Scenarios',
        'table',
        'columns',
    ),
    ('pareto', 'Pareto dominance and trade-offs', 'Scenarios', 'table', 'x y'),
    ('radar', 'Normalized scenario radar', 'Scenarios', 'table', 'x columns'),
    (
        'rank_change',
        'Scenario ranking slopegraph',
        'Scenarios',
        'table',
        'x y z',
    ),
    (
        'tornado',
        'One-factor impact tornado',
        'Sensitivity',
        'table',
        'x y low high',
    ),
    (
        'sobol',
        'Sobol first and total order indices',
        'Sensitivity',
        'table',
        'x y columns',
    ),
    (
        'morris',
        'Morris elementary effects',
        'Sensitivity',
        'table',
        'x y columns',
    ),
    (
        'response_surface',
        'Two-factor response surface',
        'Sensitivity',
        'table',
        'x y z',
    ),
    (
        'hypsometric',
        'Hypsometric curve from elevation',
        'Terrain',
        'raster',
        '',
    ),
    ('time_trend', 'Time trend and fitted line', 'Time series', 'table', 'x y'),
    (
        'rolling_mean',
        'Time series moving average',
        'Time series',
        'table',
        'x y',
    ),
    ('seasonal_cycle', 'Mean seasonal cycle', 'Time series', 'table', 'x y'),
    (
        'seasonal_anomaly',
        'Seasonal anomaly series',
        'Time series',
        'table',
        'x y',
    ),
    ('autocorrelation', 'Lag autocorrelation', 'Time series', 'table', 'x y'),
    ('lag_scatter', 'Lag scatter diagram', 'Time series', 'table', 'x y'),
    (
        'seasonal_heatmap',
        'Cycle-by-phase heatmap',
        'Time series',
        'table',
        'x y',
    ),
    ('raster_continuous', 'Continuous georeferenced map', 'Maps', 'raster', ''),
    ('raster_classes', 'Categorical georeferenced map', 'Maps', 'raster', ''),
    (
        'raster_difference',
        'Signed spatial difference map',
        'Maps',
        'raster',
        '',
    ),
    (
        'raster_uncertainty',
        'Ensemble standard deviation map',
        'Uncertainty',
        'raster',
        '',
    ),
    (
        'raster_exceedance',
        'Ensemble exceedance probability map',
        'Uncertainty',
        'raster',
        '',
    ),
    (
        'raster_significant_change',
        'Conditional significant change map',
        'Uncertainty',
        'raster',
        '',
    ),
    ('raster_contours', 'Georeferenced contour map', 'Maps', 'raster', ''),
    ('raster_hillshade', 'DEM hillshade', 'Terrain', 'raster', ''),
    ('raster_slope', 'DEM slope magnitude map', 'Terrain', 'raster', ''),
    ('raster_matrix', 'Aligned map matrix', 'Scenarios', 'raster', ''),
    (
        'terrain_surface',
        'Three-dimensional terrain surface',
        '3D',
        'raster',
        '',
    ),
    (
        'terrain_wireframe',
        'Three-dimensional terrain wireframe',
        '3D',
        'raster',
        '',
    ),
    ('scatter_3d', 'Three-dimensional point scatter', '3D', 'table', 'x y z'),
    (
        'raster_profile',
        'Aligned raster transect profiles',
        'Terrain',
        'raster',
        'x y',
    ),
)
from .studio_domain_catalog import ALL as DOMAIN_RECIPES, BASIC_IDS, OPTIONS as DOMAIN_OPTIONS, MIN_RASTERS as DOMAIN_MIN_RASTERS, NOTES as DOMAIN_NOTES
from .studio_research import RECIPES as RESEARCH_RECIPES, MIN_RASTERS as RESEARCH_MIN, NOTES as RESEARCH_NOTES
from .studio_vector import RECIPES as VECTOR_RECIPES, MIN_RASTERS as VECTOR_MIN, NOTES as VECTOR_NOTES

RECIPES = RECIPES + DOMAIN_RECIPES + RESEARCH_RECIPES + VECTOR_RECIPES
BY_ID = {item[0]: item for item in RECIPES}
OPTIONS = {
    'rolling_mean': ('Window (samples)', 5, 2, 1000),
    'seasonal_cycle': ('Period (samples)', 12, 2, 366),
    'seasonal_anomaly': ('Period (samples)', 12, 2, 366),
    'seasonal_heatmap': ('Period (samples)', 12, 2, 366),
    'lag_scatter': ('Lag (samples)', 1, 1, 1000),
    'autocorrelation': ('Maximum lag (samples)', 20, 1, 1000),
    'raster_exceedance': (
        'Exceedance threshold (quantity unit)',
        0,
        -1e12,
        1e12,
    ),
    'raster_significant_change': (
        'Two-sided normal critical multiplier',
        1.96,
        0.1,
        10,
    ),
    'raster_contours': ('Contour levels', 12, 2, 50),
}
MIN_RASTERS = {
    'raster_difference': 2,
    'raster_uncertainty': 2,
    'raster_exceedance': 2,
    'raster_significant_change': 3,
    'raster_matrix': 2,
}
NOTES = {
    'errorbar': 'Low/high are supplied bounds, not inferred confidence limits.',
    'uncertainty_band': 'Supply pointwise lower/upper bounds; no simultaneous coverage claim.',
    'kde': 'Gaussian KDE with normal-reference bandwidth; requires a nonconstant sample.',
    'normal_fit': 'Descriptive Gaussian fit; not a normality test.',
    'correlation_matrix': 'Complete-case Pearson coefficients; no spatial independence or p-value claim.',
    'parallel_coordinates': 'Each metric is min-max normalized independently; constant axes map to 0.5.',
    'radar': 'Independent min-max normalization across scenarios; no composite score.',
    'pareto': 'Set each objective direction. Computes nondominated observed candidates, not a continuous optimizer.',
    'rank_change': 'Ranks two numeric outcomes; tied values use average ranks.',
    'tornado': 'Supply one baseline and low/high experimental response for each parameter; ranked by absolute response span.',
    'sobol': 'x = A response, y = B response; selected columns = A with each corresponding B factor substituted. Rows must be aligned independent sample pairs from an appropriate design. Saltelli first-order / Jansen total-order estimators; finite-sample estimates may fall outside [0,1].',
    'morris': 'x = trajectory identifier, y = response; selected columns = normalized parameter coordinates in [0,1]. Each ordered trajectory must vary each factor exactly once.',
    'response_surface': 'Actual design grid; missing evaluations remain masked. Contours and surfaces interpolate visually only within complete cells.',
    'seasonal_cycle': 'Regular numeric time steps; period is in samples and first observation is phase 1.',
    'seasonal_anomaly': 'Subtracts observed phase mean, not an independently estimated seasonal model.',
    'seasonal_heatmap': 'Regular numeric time steps; incomplete final cycle is masked.',
    'raster_difference': 'First raster is baseline, second candidate. Candidate minus baseline on common cells.',
    'raster_uncertainty': 'Sample standard deviation over aligned ensemble realizations; common valid cells only.',
    'raster_exceedance': 'Fraction of aligned ensemble realizations strictly exceeding threshold, not a calibrated probability.',
    'raster_significant_change': 'Input order: baseline, candidate, standard deviation of their difference. Uses supplied conditional normal error model; no multiple-testing correction.',
    'raster_matrix': 'Aligned rasters with the same physical quantity; common color scale.',
    'raster_classes': 'Numeric class codes, not continuous interpolation.',
    'raster_hillshade': 'Projected meter grid and meter elevations; azimuth 315°, altitude 45°.',
    'raster_slope': 'Projected meter grid and meter elevations; central finite-difference slope in degrees.',
    'hypsometric': 'Fraction of observed valid area above normalized elevation; requires nonconstant elevations.',
    'terrain_surface': 'Regular-grid visualization, decimated only for rendering; no new elevation data.',
    'terrain_wireframe': 'Regular-grid visualization, decimated only for rendering.',
    'raster_profile': 'Supply a path coordinate CSV in the exact projected raster CRS. Samples native pixels without interpolation; preserves NoData gaps.',
}
OPTIONS.update(DOMAIN_OPTIONS)
MIN_RASTERS.update(DOMAIN_MIN_RASTERS)
NOTES.update(DOMAIN_NOTES)
NOTES.update(RESEARCH_NOTES)
MIN_RASTERS.update(RESEARCH_MIN)
MIN_RASTERS.update(VECTOR_MIN)
NOTES.update(VECTOR_NOTES)


def catalog():
    return [
        {
            'id': i,
            'title': t,
            'family': f,
            'source': s,
            'fields': r.split(),
            'note': NOTES.get(i, ''),
            'option': OPTIONS.get(i),
            'minimum_rasters': MIN_RASTERS.get(i, 1),
            'tier': 'basic' if i in BASIC_IDS else 'professional',
        }
        for i, t, f, s, r in RECIPES
    ]
