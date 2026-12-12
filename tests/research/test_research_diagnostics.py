from intelligence.research_diagnostics import diagnose


def test_bad_model_and_unresolved_solver_are_not_hidden_by_completion():
    bad = diagnose(
        'landcover_classification',
        {
            'overall_accuracy': 0.9,
            'majority_baseline_accuracy': 0.95,
            'valid_fraction': 0.4,
        },
        {
            'class_recall': [1, 0],
            'fold_results': [dict(correct=9, baseline_correct=10)],
        },
        {},
    )
    assert (
        bad['applicability'] == 'needs_review'
        and bad['predictive_skill'] == 'no_baseline_gain'
    )
    assert {f['code'] for f in bad['flags']} == {
        'partial_support',
        'unrecovered_reference_class',
        'unstable_spatial_skill',
        'no_predictive_baseline_gain',
    }
    wave = diagnose(
        'hydrology_diffusive_wave',
        {'refinement_target_met': 0, 'limited_cell_steps': 3},
        {},
        {},
    )
    assert (
        wave['applicability'] == 'needs_review'
        and wave['numerical_resolution'] == 'tolerance_not_met'
    )


def test_numerical_success_never_promotes_independent_accuracy():
    good = diagnose(
        'terrain_optical_association',
        {'cv_skill': 0.8, 'valid_fraction': 1},
        {'fold_results': [dict(sse=1, baseline_sse=3)]},
        {},
    )
    assert good['predictive_skill'] == 'baseline_gain' and good['flags'] == []
    assert good['independent_accuracy'] == 'not_independently_established'
    descriptive = diagnose('measure', {'area_m2': 4}, {}, {})
    assert (
        descriptive['predictive_skill'] == 'not_assessed'
        and descriptive['numerical_resolution'] == 'not_assessed'
    )
