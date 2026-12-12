import numpy as np
import pytest
from intelligence.research_hydrodynamics import simulate
from intelligence.research_plan import DiffusiveWaveArgs


def test_delayed_storm_preserves_event_mass_at_every_recorded_time():
    opts = DiffusiveWaveArgs(
        rainfall_mm=100,
        curve_number=100,
        duration_s=100,
        steps=20,
        runoff_timing='cumulative_scs',
        rainfall_weights=[0, 1],
    ).model_dump()
    result = simulate(
        np.zeros((10, 10)), np.ones((10, 10), bool), 2, 3, opts, lambda: None
    )
    for row in result['water_budget_timeseries']:
        expected = 0.1 * max(0, (row['time_s'] - 50) / 50) * 600
        assert row['stored_volume_m3'] == pytest.approx(expected, abs=1e-10)
        assert row['input_volume_m3'] == pytest.approx(expected, abs=1e-10)
    assert (
        result['generated_volume_m3'] == pytest.approx(60)
        and result['mass_residual_m3'] < 1e-10
    )
    assert result['refinement_target_met'] == 1


def test_initial_abstraction_precedes_event_runoff_and_invalid_weights_rejected():
    opts = DiffusiveWaveArgs(
        rainfall_mm=2,
        curve_number=70,
        steps=10,
        runoff_timing='cumulative_scs',
        rainfall_weights=[2, 1, 0],
    ).model_dump()
    result = simulate(
        np.zeros((8, 8)), np.ones((8, 8), bool), 1, 1, opts, lambda: None
    )
    assert result['generated_volume_m3'] == 0 and all(
        r['stored_volume_m3'] == 0 for r in result['water_budget_timeseries']
    )
    for weights in [[0, 0], [-1, 2], [float('nan')]]:
        with pytest.raises(ValueError):
            DiffusiveWaveArgs(
                rainfall_mm=100,
                curve_number=75,
                runoff_timing='cumulative_scs',
                rainfall_weights=weights,
            )
    with pytest.raises(ValueError):
        DiffusiveWaveArgs(
            rainfall_mm=100, curve_number=75, rainfall_weights=[1, 2]
        )


def test_decimal_duration_ends_at_exact_approved_time():
    opts = DiffusiveWaveArgs(
        rainfall_mm=10, curve_number=100, duration_s=1000.1, steps=27
    ).model_dump()
    assert (opts['duration_s'] / (2 * opts['steps'])) * (
        2 * opts['steps']
    ) > opts['duration_s']
    result = simulate(
        np.zeros((8, 8)), np.ones((8, 8), bool), 1, 1, opts, lambda: None
    )
    assert result['water_budget_timeseries'][-1]['time_s'] == opts['duration_s']
    assert all(
        row['time_s'] <= opts['duration_s']
        for row in result['water_budget_timeseries']
    )
    assert result['mass_residual_m3'] < 1e-10
