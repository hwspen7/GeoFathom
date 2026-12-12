"""Deterministic, evidence-derived applicability diagnostics for every tool.

These are not confidence scores or scientific certification. Numerical
resolution, baseline skill, input coverage and independent accuracy remain
separate axes so successful execution cannot silently imply fitness for use.
"""

from math import isfinite


def diagnose(tool, metrics, result, params):
    flags = []
    coverage = None
    numerics = 'not_assessed'
    skill = 'not_assessed'

    def flag(code, message, action):
        flags.append(dict(code=code, message=message, next_action=action))

    if 'valid_fraction' in metrics:
        coverage = metrics['valid_fraction']
        if coverage < 1:
            flag(
                'partial_support',
                f'Analysis uses {coverage:.1%} of the declared covered cells.',
                'Inspect the native QA/NoData mask and the spatial distribution of missing observations.',
            )
    if tool == 'hydrology_diffusive_wave':
        numerics = (
            'tolerance_met'
            if metrics.get('refinement_target_met') == 1
            else 'tolerance_not_met'
        )
        if numerics == 'tolerance_not_met':
            flag(
                'unresolved_time_step',
                'The approved coarse/fine depth tolerance was not met.',
                'Increase the approved temporal resolution or reduce the scenario scope and repeat; do not treat this as a resolved event prediction.',
            )
        if metrics.get('limited_cell_steps', 0) > 0:
            flag(
                'positivity_limiter_active',
                'Donor-volume limiting was needed during transport.',
                'Inspect the coarse/fine comparison and storm timeline before interpreting local peak depths.',
            )
    if tool == 'terrain_optical_association':
        skill = (
            'baseline_gain'
            if metrics.get('cv_skill', 0) > 0
            else 'no_baseline_gain'
        )
        rows = result.get('fold_results', [])
        if not rows or not all(r['sse'] < r['baseline_sse'] for r in rows):
            flag(
                'unstable_spatial_skill',
                'At least one held-out spatial fold did not improve on the training-mean baseline.',
                'Inspect each fold and obtain a new geographic validation cohort before generalizing.',
            )
    elif tool == 'landcover_classification':
        skill = (
            'baseline_gain'
            if metrics.get('overall_accuracy', 0)
            > metrics.get('majority_baseline_accuracy', 1)
            else 'no_baseline_gain'
        )
        recalls = result.get('class_recall', [])
        if any(r == 0 for r in recalls):
            flag(
                'unrecovered_reference_class',
                'At least one reference class has zero held-out recall.',
                'Inspect class-specific confusion and acquire representative training labels; do not report overall accuracy as class completeness.',
            )
        rows = result.get('fold_results', [])
        if not rows or not all(
            r['correct'] > r['baseline_correct'] for r in rows
        ):
            flag(
                'unstable_spatial_skill',
                'At least one classification fold did not exceed its majority-class baseline.',
                'Review regional class support and compare a frozen model on untouched regions.',
            )
    elif tool == 'raster_forecast':
        skill = (
            'baseline_gain'
            if metrics.get('hindcast_skill', 0) > 0
            else 'no_baseline_gain'
        )
    if skill == 'no_baseline_gain':
        flag(
            'no_predictive_baseline_gain',
            'The observed validation does not show improvement over its declared simple baseline.',
            'Retain the baseline or redesign the model using development data; preserve the untouched evaluation set.',
        )
    if tool == 'lidar_registration' and metrics.get(
        'after_rmse_m', float('inf')
    ) >= metrics.get('before_rmse_m', 0):
        flag(
            'no_registration_gain',
            'Alignment residual did not decrease.',
            'Inspect overlap, geometry and initial alignment; residuals are not independent control-point accuracy.',
        )
    accuracy = 'not_independently_established'
    unresolved = any(
        f['code']
        in (
            'unresolved_time_step',
            'no_predictive_baseline_gain',
            'unrecovered_reference_class',
        )
        for f in flags
    )
    return dict(
        schema='geofathom-analysis-diagnostics-1',
        integrity='verified',
        coverage_fraction=coverage,
        numerical_resolution=numerics,
        predictive_skill=skill,
        independent_accuracy=accuracy,
        applicability='needs_review'
        if unresolved
        else 'conditional_on_declared_inputs',
        flags=flags,
        qualification='Evidence-based diagnostics, not a universal reliability score. External accuracy and physical-model assumptions require separate validation.',
    )
