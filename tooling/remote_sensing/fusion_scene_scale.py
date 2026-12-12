"""Scene-scale serial/parallel raster parity and observed process memory.

Engineering fixtures only. This is not independent regional accuracy.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time

import numpy as np
import psutil
import rasterio
from rasterio.transform import from_origin

from imagery.fusion_cube import build
from imagery.remote_windowed import digest, windows


def _run(root, size=1024, shared_errors=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dates = [0, 2, 5, 9, 14, 20]
    roles = ['red', 'nir', 'vv', 'vh', 'dtm', 'dsm']
    quantities = [
        'reflectance',
        'reflectance',
        'gamma0',
        'gamma0',
        'dtm',
        'dsm',
    ]
    units = [
        'reflectance',
        'reflectance',
        'linear_power',
        'linear_power',
        'm',
        'm',
    ]
    epochs = []
    for i, day in enumerate(dates):
        path = root / f'acquisition-{i}.tif'
        if path.exists():
            raise ValueError('Use a new scene-scale working directory.')
        values = [
            0.2,
            0.4 + 0.002 * day,
            0.2,
            0.04 + 0.001 * day,
            100.0,
            112.0 + 0.05 * day,
        ]
        date = (
            datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
        ).isoformat()
        with rasterio.open(
            path,
            'w',
            driver='GTiff',
            width=size,
            height=size,
            count=6,
            dtype='float64',
            crs='EPSG:32617',
            transform=from_origin(500000, 4500000, 10, 10),
            compress='deflate',
            nodata=np.nan,
        ) as dst:
            for j, (value, unit) in enumerate(zip(values, units), 1):
                dst.set_band_unit(j, unit)
                for win in windows(size, size, 256):
                    dst.write(
                        np.full((int(win.height), int(win.width)), value),
                        j,
                        window=win,
                    )
            dst.update_tags(
                ACQUISITION_DATETIME=date, FIXTURE='engineering_not_real_region'
            )
        identity = digest(path)
        channels = {}
        for band, (role, quantity, unit) in enumerate(
            zip(roles, quantities, units), 1
        ):
            c = dict(
                source=dict(path=str(path), sha256=identity, band=band),
                sd=0.01 if band <= 4 else 0.1,
                quantity=quantity,
                unit=unit,
                sensor='fixture-' + quantity,
                evidence='Analytic scene-scale engineering fixture; not real calibration.',
                datetime=date,
            )
            if band >= 5:
                c['datum'] = 'NAVD88'
            if quantity == 'gamma0':
                c.update(relative_orbit=42, orbit_state='ascending')
            if shared_errors:
                c['shared_errors'] = {
                    'common-'
                    + quantity: (0.002 if band <= 4 else 0.25)
                    * (1 + day * 0.01)
                }
            channels[role] = c
        epochs.append(dict(id=f'epoch-{i}', datetime=date, channels=channels))
    config = dict(
        target=epochs[0]['channels']['red']['source'],
        epochs=epochs,
        products=['ndvi', 'radar_db_ratio', 'canopy_height'],
        pair_correlation=dict(ndvi=0.0, radar_db_ratio=0.0, canopy_height=0.0),
        temporal_correlation=np.eye(6).tolist(),
        temporal_error_evidence='Independent analytic fixture errors; engineering benchmark only.',
        tile=64,
        workers=1,
        memory_mb=128,
        disk_budget_mb=2048,
    )
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.02):
            peak[0] = max(peak[0], process.memory_info().rss)

    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()
    try:
        started = time.monotonic()
        first = build(config, root / 'serial.tif')
        serial_seconds = time.monotonic() - started
        config['workers'] = 2
        started = time.monotonic()
        second = build(config, root / 'parallel.tif')
        parallel_seconds = time.monotonic() - started
        mismatches = 0
        compared = 0
        with (
            rasterio.open(root / 'serial.tif') as a,
            rasterio.open(root / 'parallel.tif') as b,
        ):
            for win in windows(size, size, 128):
                for band in range(1, a.count + 1):
                    x = a.read(band, window=win)
                    y = b.read(band, window=win)
                    mismatches += int(
                        np.count_nonzero(
                            ~((x == y) | (np.isnan(x) & np.isnan(y)))
                        )
                    )
                    compared += x.size
                slope = next(
                    e['band']
                    for e in first['band_layout']
                    if e.get('product') == 'canopy_height'
                    and e['statistic'] == 'slope'
                )
                if not np.allclose(
                    a.read(slope, window=win), 0.05, atol=1e-12, rtol=0
                ):
                    raise AssertionError(
                        'Analytic surface-height slope mismatch.'
                    )
        if mismatches or first['joint_valid_pixels'] != [size * size] * 6:
            raise AssertionError('Scene-scale parity or support failure.')
    finally:
        stop.set()
        watcher.join()
    if peak[0] - baseline > 192 * 1024**2:
        raise AssertionError(
            'Measured process workspace growth exceeded 192 MiB.'
        )
    return dict(
        schema='geofathom-fusion-scene-scale-1',
        passed=True,
        shape=[size, size],
        epochs=6,
        physical_products=3,
        compared_values=compared,
        mismatched_values=mismatches,
        serial_seconds=serial_seconds,
        parallel_seconds=parallel_seconds,
        observed_process_peak_rss_bytes=peak[0],
        observed_process_rss_growth_bytes=max(0, peak[0] - baseline),
        estimated_parallel_workspace_bytes=second['estimated_workspace_bytes'],
        max_inflight_tiles=second['max_inflight_tiles'],
        shared_error_groups=second['shared_error_groups'],
        qualification='Actual tiled CPU execution and sampled whole-process RSS; synthetic engineering inputs, no independent scientific accuracy or GPU performance.',
    )


def run(root, size=1024, shared_errors=False):
    # Include verification reads in the same bounded native cache policy.
    with rasterio.Env(GDAL_CACHEMAX=16 * 1024**2):
        return _run(root, size, shared_errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--size', type=int, default=1024, choices=[512, 1024, 2048])
    p.add_argument('--shared-errors', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a new report path.')
    result = run(a.work, a.size, a.shared_errors)
    with a.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
