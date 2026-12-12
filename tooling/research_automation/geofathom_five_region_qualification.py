"""External geographic challenge runner; does not modify GeoFathom source.
Run from the frozen GeoFathom repository using its .venv interpreter.
This is engineering/visual acceptance, not independent numerical accuracy.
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
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path
from collections import Counter

import httpx
import numpy as np
import rasterio
from rasterio.windows import from_bounds, Window
from rasterio.warp import transform_bounds
from pyproj import CRS, Transformer
from shapely.geometry import box, shape, mapping
from shapely.ops import transform

FROZEN = '2d34dda5422a8342d00c3e97c681d9d4f2bc0fd4'
CASES = [
    dict(
        name='01-los-angeles-eaton-canyon',
        bbox=[-118.112, 34.175, -118.070, 34.211],
        family='terrain',
        tasks=[
            'terrain_summary',
            'terrain_morphology',
            'terrain_multiscale',
            'terrain_sensitivity',
            'terrain_uncertainty',
        ],
        request='Use Horn slope, compare Horn with Zevenbergen-Thorne, compare TRI/TPI at radii 1, 2, 4 cells, and propagate an assumed independent 0.5 m DEM error with 32 realizations and seed 42. The assumed error is sensitivity, not measured accuracy.',
        maps=['elevation_map', 'slope_map'],
        extra=[],
    ),
    dict(
        name='02-vancouver-fraser-delta',
        bbox=[-123.145, 49.123, -123.09, 49.155],
        family='hydrology',
        tasks=[
            'hydrology_conditioning',
            'hydrology_flow',
            'hydrology_network',
            'hydrology_sensitivity',
            'hydrology_hand',
            'hydrology_runoff_scenario',
        ],
        request='Use fill conditioning, D8 contributing area and Strahler channel network at 100 cells; compare D8, D-infinity and MFD; HAND at 2 m and 100 cells; assume uniform 50 mm rainfall and curve number 75. Treat results only as DSM-based drainage and runoff screening, not flood prediction or surveyed bare-earth terrain.',
        maps=[
            'contributing_area_map',
            'dominant_basin_map',
            'relative_drainage_height_map',
        ],
        extra=[],
    ),
    dict(
        name='03-boston-seaport',
        bbox=[-71.0505, 42.3465, -71.0435, 42.3515],
        family='buildings',
        tasks=[
            'building_extraction',
            'building_statistics',
            'building_extraction',
            'building_sensitivity',
        ],
        request='Perform two building extraction steps using the approved first and second models separately (model_index 0 and 1, strategy single, threshold 0.5, minimum area 4 m2, watershed). Compute statistics of the first extraction and compare both extractions using building_sensitivity with correct dependency IDs. Do not represent candidates or inter-model agreement as reference accuracy.',
        maps=['building_footprint_map'],
        extra=[
            'Building density heatmap',
            'Building-size distribution',
            'Source imagery overlay',
        ],
    ),
    dict(
        name='04-new-york-jamaica-bay',
        bbox=[-73.848, 40.610, -73.824, 40.635],
        family='optical',
        tasks=['optical_profile', 'optical_profile', 'optical_profile'],
        request='Compute NDVI at threshold 0.3, NDWI at 0.0 and GNDVI at 0.3 on the same calibrated, QA-masked acquisition. Compare spatial support, distributions, index thresholds and ecological interpretation. Indices are not a verified land-cover classifier.',
        maps=['optical_index_map'],
        extra=[
            'Verified land-cover thematic classification',
            'Spectral profile by reference class',
        ],
    ),
    dict(
        name='05-san-francisco-marin-headlands',
        bbox=[-122.5066, 37.8279, -122.5055, 37.8290],
        family='lidar',
        tasks=['lidar_quality', 'lidar_geometry', 'lidar_stream_radius'],
        request='Analyze exact LiDAR return quality, local PCA geometry with 16 neighbors, and streaming exact radius neighborhoods (tile width 10 m, radius 2 m). Distinguish observed return statistics from terrain or canopy ground truth.',
        maps=['lidar_point_map'],
        extra=[
            'Spatial point-density map',
            'Three-dimensional structural figure',
        ],
    ),
]


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
        encoding='utf-8',
    )


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def response(r):
    if not r.is_success:
        raise RuntimeError(
            f'HTTP {r.status_code} {r.request.url.path}: {r.text[:1000]}'
        )
    return r


def post(c, route, body):
    return response(c.post(route, json=body)).json()


def get(c, route):
    return response(c.get(route)).json()


def upload_raster(c, path):
    require(
        path.stat().st_size <= 64 * 1024**2, 'GeoTIFF exceeds upload budget'
    )
    with path.open('rb') as f:
        asset = response(
            c.post(
                '/imagery/upload', files={'file': (path.name, f, 'image/tiff')}
            )
        ).json()
    require(asset['sha256'] == digest(path), 'Uploaded raster bytes differ')
    return asset


def upload_cloud(c, root, path, epsg, datum):
    with path.open('rb') as f:
        asset = response(
            c.post(
                root + '/clouds',
                params={'epsg': epsg, 'vertical_datum': datum},
                files={'cloud': (path.name, f, 'application/octet-stream')},
            )
        ).json()
    require(asset['sha256'] == digest(path), 'Uploaded cloud bytes differ')
    return asset


def dem_context(c, case, folder):
    d = post(
        c, '/imagery/dem/fetch', {'bbox': case['bbox'], 'resolution_m': 30}
    )
    save(folder / 'dem-acquisition.json', d)
    require(
        d['valid_coverage_pct'] >= 95 and d['valid_cells'] > 0,
        'DEM coverage below 95%',
    )
    return {'dem_id': d['asset']['id'], 'dem_meters_confirmed': True}, {
        'dem': d['asset']['sha256']
    }


def native_window(src, bbox):
    require(
        src.crs is not None and src.transform.b == 0 and src.transform.d == 0,
        'Unsupported source grid',
    )
    bounds = transform_bounds('EPSG:4326', src.crs, *bbox, densify_pts=21)
    w = from_bounds(*bounds, transform=src.transform)
    c0, r0 = int(np.floor(w.col_off)), int(np.floor(w.row_off))
    c1, r1 = int(np.ceil(w.col_off + w.width)), int(
        np.ceil(w.row_off + w.height)
    )
    require(
        c0 >= 0 and r0 >= 0 and c1 <= src.width and r1 <= src.height,
        'Single native tile does not cover full AOI',
    )
    require(
        0 < (c1 - c0) * (r1 - r0) <= 4_000_000,
        'Native imagery crop exceeds 4 million cells',
    )
    return Window(c0, r0, c1 - c0, r1 - r0)


def naip(c, public, case, folder):
    local = os.getenv('GEOFATHOM_BOSTON_NAIP')
    if local:
        source = local
        require(Path(local).is_file(), 'Specified NAIP path is missing')
        provenance = {
            'provider': 'operator-supplied NAIP',
            'source': str(Path(local).resolve()),
            'source_sha256': digest(Path(local)),
        }
    else:
        endpoint = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
        found = response(
            public.post(
                endpoint,
                json={
                    'collections': ['naip'],
                    'bbox': case['bbox'],
                    'limit': 100,
                },
            )
        ).json()
        aoi = box(*case['bbox'])
        items = [
            i
            for i in found['features']
            if i.get('geometry')
            and shape(i['geometry']).covers(aoi)
            and 'image' in i.get('assets', {})
        ]
        require(items, 'No single NAIP scene covering the preregistered AOI')
        item = sorted(
            items,
            key=lambda i: (i['properties'].get('datetime') or '', i['id']),
            reverse=True,
        )[0]
        asset = item['assets']['image']['href']
        signed = response(
            public.get(
                'https://planetarycomputer.microsoft.com/api/sas/v1/sign',
                params={'href': asset},
            )
        ).json()
        source = signed['href']
        provenance = {
            'provider': 'Microsoft Planetary Computer / USDA NAIP',
            'item': item['id'],
            'datetime': item['properties'].get('datetime'),
            'asset': asset,
        }
    path = folder / 'naip-native-aoi.tif'
    with rasterio.open(source) as src:
        win = native_window(src, case['bbox'])
        require(
            src.count >= 3 and src.dtypes[0] == 'uint8',
            'Expected native RGB uint8 NAIP',
        )
        data = src.read([1, 2, 3], window=win)
        valid = np.all(src.read_masks([1, 2, 3], window=win) > 0, axis=0)
        require(valid.mean() >= 0.95, 'NAIP crop coverage below 95%')
        profile = {
            'driver': 'GTiff',
            'width': int(win.width),
            'height': int(win.height),
            'count': 3,
            'dtype': 'uint8',
            'crs': src.crs,
            'transform': src.window_transform(win),
            'compress': 'deflate',
        }
        with (
            rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
            rasterio.open(path, 'w', **profile) as dst,
        ):
            dst.write(data)
            dst.write_mask(valid.astype('uint8') * 255)
            from rasterio.enums import ColorInterp

            dst.colorinterp = (
                ColorInterp.red,
                ColorInterp.green,
                ColorInterp.blue,
            )
        provenance.update(
            grid=str(profile['transform']),
            crs=src.crs.to_string(),
            native_window=list(win.flatten()),
            crop_sha256=digest(path),
            resampling='none',
        )
    save(folder / 'naip-acquisition.json', provenance)
    asset = upload_raster(c, path)
    catalog = get(c, '/vision/models/segmentation')
    save(folder / 'model-catalog.json', catalog)
    models = [
        m['id']
        for m in catalog['models']
        if m.get('task') == 'building_extraction'
        and m.get('classes') == ['background', 'building']
        and m.get('output_type') in ('binary_logits', 'binary_probability')
        and m.get('bands')
        and max(m['bands']) <= 3
    ]
    require(
        catalog['runtime_available'] and len(models) >= 2,
        'Two compatible installed building models required',
    )
    models = sorted(models)[:2]
    return {'image_id': asset['id'], 'model_ids': models}, {
        'image': asset['sha256']
    }


def optical(c, root, case, folder):
    discovery = post(
        c,
        root + '/data/discover',
        {
            'bbox': case['bbox'],
            'collection': 'sentinel-2-l2a',
            'start_date': '2025-05-01',
            'end_date': '2025-10-31',
            'max_cloud_percent': 15,
            'min_bbox_overlap': 0.99,
            'limit': 12,
        },
    )
    save(folder / 'optical-discovery.json', discovery)
    require(
        discovery['candidates'],
        'No eligible Sentinel-2 scene in fixed interval',
    )
    scene = discovery['candidates'][0]
    roles = {}
    evidence = {}
    for role in ('green', 'red', 'nir', 'scl'):
        request = {'item': scene['id'], 'role': role}
        manifest = post(c, root + '/data/acquisition/resolve', request)
        if role != 'scl':
            require(
                manifest.get('catalog_calibration'),
                'Reflectance calibration not explicitly supplied by catalog',
            )
        download = post(
            c,
            root + '/data/acquisition/download',
            {
                **request,
                'manifest_sha256': manifest['manifest_sha256'],
                'confirm_download': True,
            },
        )
        evidence[role] = download
        a = download['asset']
        roles[role] = {'image_id': a['id'], 'sha256': a['sha256'], 'band': 1}
        if role != 'scl':
            roles[role].update(
                encoding='explicit', **manifest['catalog_calibration']
            )
        save(folder / 'optical-acquisition.json', evidence)
    qa = roles.pop('scl')
    qa['scheme'] = 'sentinel_clear'
    template = roles['red']
    assembled = post(
        c,
        root + '/data/assemble',
        {
            'template_id': template['image_id'],
            'template_sha256': template['sha256'],
            'bbox': case['bbox'],
            'bindings': roles,
            'qa': qa,
            'minimum_valid_fraction': 0.85,
            'acquisition_date': scene['acquisition_day_utc'],
            'confirm_same_acquisition_and_calibration': True,
        },
    )
    save(folder / 'optical-assembly.json', assembled)
    config = assembled['suggested_optical_config']
    config['reflectance_confirmed'] = True
    return {'image_id': assembled['asset']['id'], 'optical_config': config}, {
        'image': assembled['asset']['sha256']
    }


def lidar(c, public, root, case, folder):
    import laspy

    local = os.getenv('GEOFATHOM_MARIN_LIDAR')
    aoi = box(*case['bbox'])
    path = folder / 'marin-source.laz'
    if local:
        path = Path(local)
        require(path.is_file(), 'Specified LiDAR file missing')
        meta = {
            'provider': 'operator-supplied LAS/LAZ',
            'source': str(path.resolve()),
        }
    else:
        query = {
            'datasets': 'Lidar Point Cloud (LPC)',
            'bbox': ','.join(map(str, case['bbox'])),
            'max': 100,
            'outputFormat': 'JSON',
        }
        catalog = response(
            public.get(
                'https://tnmaccess.nationalmap.gov/api/v1/products',
                params=query,
            )
        ).json()
        save(folder / 'lidar-catalog.json', catalog)
        candidates = []
        for item in catalog.get('items', []):
            b = item.get('boundingBox') or {}
            url = item.get('downloadURL', '')
            try:
                covers = box(b['minX'], b['minY'], b['maxX'], b['maxY']).covers(
                    aoi
                )
            except (KeyError, TypeError, ValueError):
                covers = False
            if (
                covers
                and url.lower().endswith(('.laz', '.las'))
                and url.startswith('https://')
            ):
                candidates.append(item)
        require(
            candidates,
            'No single USGS LiDAR tile covering the fixed AOI; provide original source LAS/LAZ',
        )
        item = sorted(
            candidates,
            key=lambda i: (
                i.get('lastUpdated') or '',
                i.get('downloadURL') or '',
            ),
            reverse=True,
        )[0]
        url = item['downloadURL']
        path = folder / (
            'marin-source.las'
            if url.lower().endswith('.las')
            else 'marin-source.laz'
        )
        with public.stream('GET', url, follow_redirects=True) as r:
            response(r)
            total = 0
            with path.open('xb') as f:
                for chunk in r.iter_bytes(1024 * 1024):
                    total += len(chunk)
                    require(
                        total <= 512 * 1024**2,
                        'LiDAR source exceeds 512 MiB download budget',
                    )
                    f.write(chunk)
        meta = {'provider': 'USGS National Map', 'item': item}
    meta['source_sha256'] = digest(path)
    save(folder / 'lidar-acquisition.json', meta)
    clip = folder / 'marin-native-aoi.laz'
    with laspy.open(path) as reader:
        crs = reader.header.parse_crs()
        require(crs is not None, 'LiDAR embedded CRS missing')
        horizontal = next((v for v in crs.sub_crs_list if v.is_projected), crs)
        epsg = horizontal.to_epsg()
        require(
            epsg
            and horizontal.is_projected
            and all(
                abs(a.unit_conversion_factor - 1) < 1e-8
                for a in horizontal.axis_info[:2]
            ),
            'LiDAR requires projected metre CRS',
        )
        vertical = next((v for v in crs.sub_crs_list if v.is_vertical), None)
        meta.update(
            horizontal_epsg=epsg,
            embedded_crs=crs.to_wkt(),
            point_count=int(reader.header.point_count),
            coordinate_scales=reader.header.scales.tolist(),
            coordinate_offsets=reader.header.offsets.tolist(),
            embedded_vertical_crs=vertical.to_wkt() if vertical else None,
        )
        save(folder / 'lidar-acquisition.json', meta)
        if vertical:
            require(
                abs(vertical.axis_info[0].unit_conversion_factor - 1) < 1e-8,
                'LiDAR vertical units are not metres',
            )
            datum = vertical.name
        else:
            datum = os.getenv('GEOFATHOM_MARIN_VERTICAL_DATUM_METRES')
            require(
                datum,
                'No embedded vertical CRS; verify source metadata and set GEOFATHOM_MARIN_VERTICAL_DATUM_METRES only if heights are metres',
            )
        # Clip returns exactly in WGS84 rectangle; no thinning, resampling or reprojecting output points.
        inverse = Transformer.from_crs(horizontal, 4326, always_xy=True)
        w, s, e, n = case['bbox']
        count = 0
        with laspy.open(clip, mode='w', header=reader.header) as writer:
            for rec in reader.chunk_iterator(100_000):
                lon, lat = inverse.transform(
                    np.asarray(rec.x), np.asarray(rec.y)
                )
                keep = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
                count += int(keep.sum())
                require(
                    count <= 100_000,
                    'Fixed LiDAR AOI exceeds native PCA limit of 100,000 returns; no thinning allowed',
                )
                if keep.any():
                    writer.write_points(rec[keep])
        require(
            count >= 100, 'Insufficient observed LiDAR returns in fixed AOI'
        )
    meta.update(
        horizontal_epsg=epsg,
        vertical_datum=datum,
        selected_points=count,
        crop_sha256=digest(clip),
    )
    save(folder / 'lidar-acquisition.json', meta)
    asset = upload_cloud(c, root, clip, epsg, datum)
    return {'cloud_id': asset['id']}, {'cloud': asset['sha256']}


def run_case(c, public, case, folder, identity):
    from orchestration.reproducibility import canonical_hash
    from tooling.research_live_acceptance import check_publication, source_hashes
    from intelligence.research_figure_catalog import REGISTRY, RECIPES

    project = post(
        c,
        '/projects',
        {
            'name': 'Geographic challenge '
            + case['name']
            + ' '
            + str(int(time.time()))
        },
    )['id']
    root = f'/projects/{project}/research'
    software = get(c, root + '/copilot/qualification-identity')['software']
    if identity is not None:
        require(software == identity, 'Service fingerprint changed')
    save(
        folder / 'identity.json', {'project_id': project, 'software': software}
    )
    family = case['family']
    if family in ('terrain', 'hydrology'):
        inputs, hashes = dem_context(c, case, folder)
    elif family == 'buildings':
        inputs, hashes = naip(c, public, case, folder)
    elif family == 'optical':
        inputs, hashes = optical(c, root, case, folder)
    else:
        inputs, hashes = lidar(c, public, root, case, folder)
    context = {
        'area': mapping(box(*case['bbox'])),
        'max_pixels': 16_777_216,
        'memory_mb': 128,
        **inputs,
    }
    question = (
        'Conduct the approved scientific research at '
        + case['name']
        + '. Required exact tool multiset: '
        + ', '.join(case['tasks'])
        + '. '
        + case['request']
        + ' Produce a comprehensive illustrated publication with figure_policy all_steps. Do not add unrelated tools or unsupported figures.'
    )
    save(
        folder / 'preregistered-inputs.json',
        {
            'case': case,
            'context': context,
            'source_sha256': hashes,
            'question': question,
        },
    )
    proposal = post(
        c,
        root + '/plan',
        {'question': question, 'context': context, 'model_id': 'local-saluki'},
    )
    save(folder / 'proposal.json', proposal)
    plan = proposal['plan']
    planner = proposal['planner']
    require(
        proposal['status'] == 'requires_approval' and proposal['plan_sha256'],
        'Missing approval seal',
    )
    require(
        planner.get('provider')
        and planner.get('model')
        and planner.get('mode') not in ('explicit_preset', 'locked_holdout'),
        'Not live planning',
    )
    require(
        Counter(x['tool'] for x in plan['steps']) == Counter(case['tasks']),
        'Scientific tool scope differs from fixed task',
    )
    require(
        plan.get('figure_policy') == 'all_steps', 'Full figure policy missing'
    )
    require(
        not any(
            plan.get(k) for k in ('optimization', 'model_selection', 'holdout')
        )
        and all(s.get('when') is None for s in plan['steps']),
        'Unapproved adaptive or conditional plan',
    )
    require(
        source_hashes(proposal['context']) == hashes,
        'Approved input hashes differ',
    )
    # Reject wrong parameter choices before execution. Exact dependency IDs are verified by server contracts.
    steps = plan['steps']
    bytool = lambda t: [s['params'] for s in steps if s['tool'] == t]

    def params(tool, **expected):
        require(
            any(
                all(p.get(k) == v for k, v in expected.items())
                for p in bytool(tool)
            ),
            f'Preregistered parameters differ: {tool} {expected}',
        )

    if family == 'terrain':
        params('terrain_morphology', gradient_method='horn')
        params('terrain_multiscale', radii=[1, 2, 4])
        params(
            'terrain_uncertainty',
            sigma_m=0.5,
            samples=32,
            seed=42,
            error_model='independent',
        )
    elif family == 'hydrology':
        params('hydrology_conditioning', conditioning='fill')
        params('hydrology_flow', routing='d8', conditioning='fill')
        params(
            'hydrology_network',
            conditioning='fill',
            stream_cells=100,
            order_scheme='strahler',
        )
        params(
            'hydrology_hand',
            height_threshold_m=2.0,
            stream_cells=100,
            conditioning='fill',
        )
        params('hydrology_sensitivity', conditioning='fill', stream_cells=100)
        params(
            'hydrology_runoff_scenario',
            rainfall_mm=50.0,
            curve_number=75.0,
            conditioning='fill',
        )
    elif family == 'buildings':
        for i in (0, 1):
            params(
                'building_extraction',
                strategy='single',
                model_index=i,
                probability_threshold=0.5,
                minimum_area_m2=4.0,
                instance_mode='watershed',
            )
    elif family == 'optical':
        for index, threshold in [('ndvi', 0.3), ('ndwi', 0.0), ('gndvi', 0.3)]:
            params('optical_profile', index=index, threshold=threshold)
    else:
        params('lidar_geometry', neighbors=16)
        params('lidar_stream_radius', tile_width_m=10.0, radius_m=2.0)
    run = post(
        c,
        root + '/runs',
        {
            'question': question,
            'context': context,
            'plan': plan,
            'plan_sha256': proposal['plan_sha256'],
            'autonomous': False,
        },
    )
    uid = run['id']
    runroot = root + '/runs/' + uid
    deadline = time.monotonic() + 3600
    while True:
        require(
            time.monotonic() < deadline,
            'Scientific execution deadline exceeded',
        )
        state = post(c, runroot + '/advance', {})
        save(folder / 'state.json', state)
        print(case['name'], state['status'], flush=True)
        if state['status'] == 'completed':
            break
        require(
            state['status'] not in ('failed', 'cancelled'),
            'Research execution failed; see state.json',
        )
        time.sleep(2)
    report = get(c, runroot + '/report')
    save(folder / 'report.json', report)
    require(
        report['status'] == 'completed'
        and report['complete']
        and report['plan_sha256'] == proposal['plan_sha256'],
        'Incomplete or different approved report',
    )
    require(
        report['context']['software'] == software
        and source_hashes(report['context']) == hashes,
        'Executed inputs or software differ',
    )
    require(
        canonical_hash(
            {k: v for k, v in report.items() if k != 'report_sha256'}
        )
        == report['report_sha256'],
        'Report hash mismatch',
    )
    for section in report['sections']:
        require(
            section['status'] == 'completed'
            and section['verification'] == 'contract_and_input_identity_checked'
            and section['evidence']['execution_receipt'],
            'Unverified scientific step',
        )
    archive = folder / 'research.zip'
    with c.stream('GET', runroot + '/report', params={'format': 'zip'}) as r:
        response(r)
        total = 0
        with archive.open('xb') as f:
            for chunk in r.iter_bytes():
                total += len(chunk)
                require(
                    total <= 48_000_000, 'Publication exceeds archive budget'
                )
                f.write(chunk)
    data = archive.read_bytes()
    quality = check_publication(data, report)
    with zipfile.ZipFile(archive) as z:
        receipts = json.loads(z.read('figures/receipts.json'))
        for info in z.infolist():
            name = Path(info.filename)
            require(
                not name.is_absolute()
                and '..' not in name.parts
                and ':' not in info.filename
                and '\\' not in info.filename,
                'Unsafe archive member',
            )
        z.extractall(folder / 'publication')
    kinds = Counter(r['kind'] for r in receipts if r['status'] == 'rendered')
    missing = [k for k in case['maps'] if not kinds[k]]
    if family == 'optical' and kinds['optical_index_map'] != 3:
        missing.append('Three distinct optical index maps')
    if family == 'buildings' and kinds['building_footprint_map'] != 2:
        missing.append('Two model footprint maps')
    # Extra requested presentation capabilities are not currently registered. Do not substitute unrelated plots.
    missing += case['extra']
    result = {
        'name': case['name'],
        'run_id': uid,
        'project_id': project,
        'software': software,
        'scientific_execution': 'PASS',
        'publication_automation': 'PASS',
        'publication': quality,
        'figure_kinds': dict(kinds),
        'missing_requested_outputs': missing,
        'visual_review': 'PENDING',
        'independent_reference_accuracy': 'NOT_TESTED',
        'status': 'OUTPUT_GAPS' if missing else 'READY_FOR_VISUAL_REVIEW',
    }
    save(folder / 'result.json', result)
    return result, software


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    p.add_argument(
        '--replay-known-cases',
        action='store_true',
        help='Diagnostic replay after a failed frozen candidate; not a blind acceptance.',
    )
    args = p.parse_args()
    head = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True
    ).strip()
    # The runner may be committed on top of the frozen scientific candidate.
    # Permit exactly one runner-only addition; no engine or renderer changes.
    if head != FROZEN and not args.replay_known_cases:
        parent = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD^'], text=True
        ).strip()
        changes = subprocess.check_output(
            ['git', 'diff', '--name-status', FROZEN, head], text=True
        ).strip()
        require(
            parent == FROZEN
            and changes == 'A\tscripts/geofathom_five_region_qualification.py',
            'Wrong candidate commit or scientific source changed: ' + head,
        )
    require(
        not subprocess.check_output(
            ['git', 'status', '--porcelain', '--untracked-files=no'], text=True
        ).strip(),
        'Tracked source files are modified',
    )
    from intelligence.research_plan import research_software

    expected_software = research_software()
    mode = (
        'known_case_replay' if args.replay_known_cases else 'frozen_challenge'
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / 'challenge-definition.json',
        {'commit': head, 'mode': mode, 'cases': CASES},
    )
    token = os.getenv('GEOFATHOM_MODEL_ADMIN_TOKEN')
    headers = {'X-GeoFathom-Admin-Token': token} if token else {}
    results = []
    identity = None
    with (
        httpx.Client(
            base_url='http://127.0.0.1:8000',
            headers=headers,
            timeout=httpx.Timeout(1900, connect=30),
        ) as c,
        httpx.Client(timeout=httpx.Timeout(180, connect=30)) as public,
    ):
        probe = post(c, '/models/probe', {'model_id': 'local-saluki'})
        require(probe.get('live_call') is True, 'Live Saluki probe failed')
        save(out / 'model-probe.json', probe)
        # Freeze service fingerprint before first data acquisition, even if first case fails.
        project = post(
            c,
            '/projects',
            {
                'name': 'Five-region qualification identity '
                + str(int(time.time()))
            },
        )['id']
        identity = get(
            c, f'/projects/{project}/research/copilot/qualification-identity'
        )['software']
        save(out / 'service-identity.json', identity)
        require(
            identity == expected_software,
            'Running API software differs from local candidate; restart the API with the same environment.',
        )
        for case in CASES:
            folder = out / case['name']
            folder.mkdir()
            print('\n===== ' + case['name'] + ' =====', flush=True)
            try:
                result, _ = run_case(c, public, case, folder, identity)
            except Exception as e:
                result = {
                    'name': case['name'],
                    'status': 'FAILED_OR_BLOCKED',
                    'error': str(e),
                }
                save(folder / 'result.json', result)
                (folder / 'error.log').write_text(
                    traceback.format_exc(), encoding='utf-8'
                )
                print('FAILED_OR_BLOCKED:', str(e), flush=True)
            results.append(result)
            save(
                out / 'summary.json',
                {
                    'commit': head,
                    'mode': mode,
                    'results': results,
                    'visual_review': 'PENDING',
                    'independent_reference_accuracy': 'NOT_TESTED',
                },
            )
    executed = sum(r.get('scientific_execution') == 'PASS' for r in results)
    ready = sum(r['status'] == 'READY_FOR_VISUAL_REVIEW' for r in results)
    print(
        f'Execution and verified publication: {executed}/5; requested outputs complete: {ready}/5; visual review pending.'
    )
    print(out)
    return 0 if ready == 5 else 1


if __name__ == '__main__':
    sys.exit(main())
