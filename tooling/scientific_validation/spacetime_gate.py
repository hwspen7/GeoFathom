"""Reject missing, skipped or failed per-method scientific evidence."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import sys
import xml.etree.ElementTree as ET
from analysis.spacetime_routes import METHODS


def main(path):
    tests = ET.parse(path).getroot().iter('testcase')
    passed = {
        x.attrib['name']
        for x in tests
        if not any(
            x.find(k) is not None for k in ('failure', 'error', 'skipped')
        )
    }
    expected = {f'test_every_spacetime_method_reference[{k}]' for k in METHODS}
    expected |= {
        'test_irregular_time_qa_calibration_and_alignment',
        'test_state_space_against_batch_gaussian_conditioning',
        'test_actual_science_figures_render',
        'test_kriging_independent_dense_reference_and_holdout_isolation',
        'test_harmonic_no_change_and_gap_boundary',
        'test_hotspot_independent_score_and_panel_absorbed_covariate',
        'test_panel_against_full_dummy_regression',
        'test_advanced_figures_actual_products',
        'test_universal_kriging_augmented_reference',
        'test_rts_batch_gaussian_and_fitted_holdout_isolation',
        'test_gtwr_direct_weighted_reference_and_holdout',
        'test_extreme_likelihood_and_event_gap_reference',
        'test_disk_cube_window_reference_and_global_fit',
        'test_multibreak_no_change_and_extreme_shape_independence',
        'test_joint_parameter_selection_and_nested_validation',
        'test_extreme_bootstrap_seed_and_order',
        'test_global_disk_priority_tile_invariance[st_universal_mean]',
        'test_global_disk_priority_tile_invariance[st_universal_sd]',
    }
    from analysis.spacetime_disk import METHODS as disk_methods

    expected |= {
        f'test_disk_pixel_method_parity[{k}]'
        for k in disk_methods
        if not k.startswith('st_universal_')
    }
    missing = sorted(expected - passed)
    if missing:
        raise SystemExit('Missing passing evidence: ' + ', '.join(missing))
    print(
        f'Spatiotemporal method references: {len(METHODS)}/{len(METHODS)}; all mandatory scientific workflow tests passed.'
    )


if __name__ == '__main__':
    main(sys.argv[1])
