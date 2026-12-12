"""Bounded regional source planning, atomic QA mosaics and dated cube recipes."""

from collections import defaultdict
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
import zipfile

import numpy as np
from pydantic import Field, model_validator
from shapely.geometry import box, shape
from shapely.errors import ShapelyError
import rasterio

from .fusion_cube import Strict
from .fusion_target import create
from .fusion_region import crop, mosaic, optical_mosaic
from .trusted_sources import API, instant, document, manifest
from . import research_acquisition as optical
from .research_acquisition import _canonical
from .remote_windowed import digest


class RegionalInput(Strict):
    bbox: list[float] = Field(min_length=4, max_length=4)
    start: str
    end: str
    epochs: int = Field(default=3, ge=3, le=12, strict=True)
    platform: str = Field(default='auto', pattern=r'^(auto|sentinel-2[abc])$')
    maximum_scene_cloud: float = Field(default=20, ge=0, le=100)
    resolution_m: float = Field(default=10, ge=10, le=100)
    include_dem: bool = True
    include_sar: bool = False
    maximum_sar_time_offset_hours: float = Field(default=72, ge=0, le=168)
    minimum_valid_fraction: float = Field(default=0.5, gt=0, le=1)
    download_budget_mb: int = Field(default=256, ge=16, le=2048, strict=True)

    @model_validator(mode='after')
    def bounded(self):
        from intelligence.research_discovery import _bbox

        w, s, e, n = _bbox(self.bbox)
        if max(e - w, n - s) > 0.2 or not -80 < s < n < 84:
            raise ValueError(
                'Regional preparation requires a bounded 0.2 degree UTM study area.'
            )
        if (
            not 0
            < (instant(self.end) - instant(self.start)).total_seconds()
            <= 350 * 86400
        ):
            raise ValueError(
                'Use an ordered acquisition interval of at most 350 days.'
            )
        return self


def catalog(client, provider, collection, bbox, start=None, end=None):
    base = (
        'https://earth-search.aws.element84.com/v1'
        if provider == 'optical'
        else API
    )
    query = dict(
        collections=collection, bbox=','.join(map(str, bbox)), limit=24
    )
    if start is not None:
        query['datetime'] = start + '/' + end
    url = base + '/search?' + urlencode(query)
    items = []
    seen = set()
    exhaustive = False
    for page in range(4):
        doc = document(client, url)
        if (
            not isinstance(doc, dict)
            or doc.get('type') != 'FeatureCollection'
            or not isinstance(doc.get('features'), list)
            or len(doc['features']) > 24
        ):
            raise ValueError('Invalid or unbounded regional catalog page.')
        for item in doc['features']:
            if (
                not isinstance(item, dict)
                or item.get('collection') != collection
                or not isinstance(item.get('id'), str)
            ):
                raise ValueError('Regional catalog item identity mismatch.')
            key = item['id']
            if key in seen:
                raise ValueError(
                    'Regional catalog repeats an acquisition across pages.'
                )
            seen.add(key)
            items.append(item)
        links = [
            x
            for x in doc.get('links', [])
            if isinstance(x, dict) and x.get('rel') == 'next'
        ]
        if not links:
            exhaustive = True
            break
        if len(links) != 1 or links[0].get('method', 'GET') != 'GET':
            raise ValueError(
                'Regional catalog requires one explicit GET pagination link.'
            )
        url = links[0].get('href', '')
        u = urlsplit(url)
        v = urlsplit(base)
        if (
            u.scheme != 'https'
            or u.netloc != v.netloc
            or u.path != v.path + '/search'
            or u.fragment
            or len(url) > 4096
        ):
            raise ValueError(
                'Catalog pagination leaves its approved search origin.'
            )
    return items, exhaustive


def footprints(items, bbox):
    aoi = box(*bbox)
    out = []
    for item in items:
        try:
            footprint = shape(item['geometry'])
            if (
                not footprint.is_valid
                or footprint.is_empty
                or footprint.geom_type not in ('Polygon', 'MultiPolygon')
                or not np.isfinite(footprint.bounds).all()
            ):
                continue
            overlap = footprint.intersection(aoi)
            if overlap.area > 0:
                out.append((item, overlap))
        except (ValueError, TypeError, KeyError, ShapelyError):
            continue
    return aoi, out


def cover(rows, aoi):
    # Greedy geometric coverage with deterministic cloud/ID tie breaking.
    remaining = aoi
    selected = []
    while remaining.area > aoi.area * 1e-6 and rows:
        scored = sorted(
            rows,
            key=lambda r: (
                -r[1].intersection(remaining).area,
                r[0].get('properties', {}).get('eo:cloud_cover', 0),
                r[0]['id'],
            ),
        )
        row = scored[0]
        if row[1].intersection(remaining).area <= 0:
            break
        selected.append(row[0])
        remaining = remaining.difference(row[1])
        rows = [x for x in rows if x[0]['id'] != row[0]['id']]
        if len(selected) > 8:
            raise ValueError(
                'One regional epoch exceeds eight overlapping source tiles.'
            )
    return selected, 1 - remaining.area / aoi.area


def plan(client, request):
    q = RegionalInput.model_validate(request)
    items, exhaustive = catalog(
        client, 'optical', 'sentinel-2-l2a', q.bbox, q.start, q.end
    )
    aoi, rows = footprints(items, q.bbox)
    groups = defaultdict(list)
    for item, footprint in rows:
        p = item.get('properties', {})
        cloud = p.get('eo:cloud_cover')
        time = p.get('datetime')
        try:
            date = instant(time)
        except (ValueError, TypeError):
            continue
        if (
            (q.platform != 'auto' and p.get('platform') != q.platform)
            or p.get('platform')
            not in ('sentinel-2a', 'sentinel-2b', 'sentinel-2c')
            or type(cloud) not in (int, float)
            or not np.isfinite(cloud)
            or not 0 <= cloud <= q.maximum_scene_cloud
            or not instant(q.start) <= date <= instant(q.end)
        ):
            continue
        groups[(p['platform'], date.date().isoformat())].append(
            (item, footprint)
        )
    eligible = []
    for (platform, day), parts in sorted(groups.items()):
        dates = [instant(x[0]['properties']['datetime']) for x in parts]
        if (max(dates) - min(dates)).total_seconds() > 900:
            continue
        selected, fraction = cover(parts, aoi)
        if fraction < 0.999999:
            continue
        try:
            bindings = [
                {
                    role: optical.manifest(item['id'], role, item)
                    for role in ['red', 'nir', 'scl']
                }
                for item in selected
            ]
            if any(
                b[r]['catalog_calibration'] is None
                for b in bindings
                for r in ['red', 'nir']
            ):
                continue
        except (ValueError, TypeError, KeyError, ShapelyError):
            continue
        eligible.append(
            dict(
                platform=platform,
                datetime=min(dates).isoformat(),
                day=day,
                optical=bindings,
                footprint_coverage=fraction,
            )
        )
    populations = defaultdict(list)
    for e in eligible:
        populations[e['platform']].append(e)
    selected_platform = (
        min(populations, key=lambda key: (-len(populations[key]), key))
        if populations
        else None
    )
    eligible = sorted(
        populations.get(selected_platform, []), key=lambda e: e['datetime']
    )
    if len(eligible) < q.epochs:
        raise ValueError(
            'Insufficient complete same-platform optical epochs in the bounded catalog search.'
        )
    indices = np.rint(np.linspace(0, len(eligible) - 1, q.epochs)).astype(int)
    epochs = [eligible[i] for i in indices]
    dem = []
    complete = {'optical': exhaustive}
    if q.include_dem:
        data, complete['dem'] = catalog(
            client, 'trusted', 'cop-dem-glo-30', q.bbox
        )
        _, parts = footprints(data, q.bbox)
        selected, fraction = cover(parts, aoi)
        if fraction < 0.999999:
            raise ValueError(
                'No complete trusted elevation footprint coverage.'
            )
        dem = [manifest('cop-dem-glo-30', i['id'], 'data', i) for i in selected]
    if q.include_sar:
        start = (
            instant(q.start) - timedelta(hours=q.maximum_sar_time_offset_hours)
        ).isoformat()
        end = (
            instant(q.end) + timedelta(hours=q.maximum_sar_time_offset_hours)
        ).isoformat()
        data, complete['sar'] = catalog(
            client, 'trusted', 'sentinel-1-rtc', q.bbox, start, end
        )
        _, parts = footprints(data, q.bbox)
        orbits = defaultdict(list)
        for item, footprint in parts:
            p = item.get('properties', {})
            if footprint.area < aoi.area * 0.999999 or str(
                p.get('platform')
            ).lower() not in ('sentinel-1a', 'sentinel-1b', 'sentinel-1c'):
                continue
            try:
                vv = manifest('sentinel-1-rtc', item['id'], 'vv', item)
                vh = manifest('sentinel-1-rtc', item['id'], 'vh', item)
                orbits[
                    (
                        str(p.get('platform')).lower(),
                        p['sat:relative_orbit'],
                        p['sat:orbit_state'],
                    )
                ].append((vv, vh))
            except (KeyError, TypeError, ValueError):
                continue
        candidates = []
        from scipy.optimize import linear_sum_assignment
        # Select dates jointly with radar availability, before presenting the
        # immutable plan. A sparse radar archive must not discard a feasible
        # three-date series merely because optical-only spacing chose others.
        for platform, observations in sorted(populations.items()):
            observations = sorted(observations, key=lambda e: e['datetime'])
            if len(observations) < q.epochs:
                continue
            for key, parts in sorted(orbits.items()):
                parts = sorted(parts, key=lambda pair: pair[0]['item'])
                if len(parts) < q.epochs:
                    continue
                cost = np.array(
                    [
                        [
                            abs(
                                (
                                    instant(e['datetime'])
                                    - instant(pair[0]['datetime'])
                                ).total_seconds()
                            )
                            / 3600
                            for pair in parts
                        ]
                        for e in observations
                    ]
                )
                bounded = np.where(
                    cost <= q.maximum_sar_time_offset_hours, cost, 1e12
                )
                row, col = linear_sum_assignment(bounded)
                matches = [
                    (int(r), int(c))
                    for r, c in zip(row, col)
                    if bounded[r, c] < 1e12
                ]
                if len(matches) < q.epochs:
                    continue
                positions = np.rint(
                    np.linspace(0, len(matches) - 1, q.epochs)
                ).astype(int)
                chosen = [matches[i] for i in positions]
                dates = [observations[r] for r, c in chosen]
                pairs = [parts[c] for r, c in chosen]
                span = (
                    instant(dates[-1]['datetime'])
                    - instant(dates[0]['datetime'])
                ).total_seconds()
                candidates.append(
                    (
                        -span,
                        float(sum(cost[r, c] for r, c in chosen)),
                        platform,
                        str(key),
                        dates,
                        pairs,
                    )
                )
        if not candidates:
            raise ValueError(
                'No unique same-platform/orbit SAR observations satisfy every optical epoch time tolerance.'
            )
        _, _, selected_platform, _, epochs, selected = min(
            candidates, key=lambda v: v[:4]
        )
        epochs = [dict(e) for e in epochs]
        for epoch, pair in zip(epochs, selected):
            epoch['sar'] = {'vv': pair[0], 'vh': pair[1]}
    result = dict(
        schema='geofathom-regional-acquisition-plan-1',
        selected_platform=selected_platform,
        request=q.model_dump(mode='json'),
        epochs=epochs,
        dem=dem,
        catalog_exhaustive=complete,
        qualification='Bounded footprint planning only; actual calibrated QA-valid coverage is measured during preparation. SAR scenes are unique and share platform/orbit/pass.',
    )
    assets = sum(
        len(e['optical']) * 3 + (2 if 'sar' in e else 0) for e in epochs
    ) + len(dem)
    if assets > 96:
        raise ValueError(
            'Regional acquisition exceeds 96 approved source assets.'
        )
    return {**result, 'plan_sha256': _canonical(result), 'asset_count': assets}


def execute(client, approved, output, cache, progress=None, check=lambda: None):
    q = RegionalInput.model_validate(approved['request'])
    expected = approved['plan_sha256']
    # Replan before any data transfer. Changed candidates require a new review.
    current = plan(client, q)
    if current != approved or current['plan_sha256'] != expected:
        raise ValueError('Regional plan changed after approval.')
    output = Path(output)
    if output.exists():
        raise ValueError('Regional archive output must be new.')
    receipts = []
    total = 0
    with TemporaryDirectory(
        prefix='.region-' + output.stem + '-', dir=output.parent
    ) as folder:
        root = Path(folder)
        create(q.bbox, q.resolution_m, root / 'target.tif')
        products = []

        def obtain(asset, name):
            nonlocal total
            check()
            remaining = q.download_budget_mb - total / 1024**2
            if remaining < 1:
                raise ValueError('Regional total transfer budget exhausted.')
            path = root / name
            r = crop(
                client,
                asset,
                q.bbox,
                path,
                cache,
                byte_budget_mb=min(64, int(remaining)),
                check=check,
            )
            total += r['source_identity']['transferred_bytes']
            receipts.append(r)
            if progress:
                progress(
                    min(0.8, 0.8 * len(receipts) / approved['asset_count'])
                )
            return path

        for i, epoch in enumerate(approved['epochs']):
            sources = {'red': [], 'nir': []}
            qa = []
            for j, bands in enumerate(epoch['optical']):
                for role in ['red', 'nir']:
                    sources[role].append(
                        obtain(bands[role], f'e{i}-p{j}-{role}.tif')
                    )
                qa.append(obtain(bands['scl'], f'e{i}-p{j}-qa.tif'))
            final = root / f'optical-epoch-{i}.tif'
            r = optical_mosaic(
                sources['red'],
                sources['nir'],
                qa,
                root / 'target.tif',
                final,
                minimum_fraction=q.minimum_valid_fraction,
                check=check,
            )
            with rasterio.open(final, 'r+') as dst:
                dst.update_tags(
                    ACQUISITION_DATETIME=epoch['datetime'],
                    SENSOR=approved['selected_platform'],
                )
            r['sha256'] = digest(final)
            products.append(
                dict(
                    path=final.name,
                    kind='optical',
                    datetime=epoch['datetime'],
                    band_roles={'red': 1, 'nir': 2},
                    qa_band=3,
                    sha256=digest(final),
                    mosaic=r,
                )
            )
            if 'sar' in epoch:
                for role in ['vv', 'vh']:
                    raw = obtain(
                        epoch['sar'][role], f'sar-native-{i}-{role}.tif'
                    )
                    path = root / f'sar-{i}-{role}.tif'
                    r = mosaic(
                        [raw],
                        root / 'target.tif',
                        path,
                        minimum_fraction=q.minimum_valid_fraction,
                        check=check,
                    )
                    products.append(
                        dict(
                            path=path.name,
                            kind='sar',
                            role=role,
                            datetime=epoch['sar'][role]['datetime'],
                            metadata=epoch['sar'][role]['metadata'],
                            sha256=digest(path),
                            mosaic=r,
                        )
                    )
        if approved['dem']:
            sources = [
                obtain(a, f'dem-native-{i}.tif')
                for i, a in enumerate(approved['dem'])
            ]
            path = root / 'dsm.tif'
            r = mosaic(
                sources,
                root / 'target.tif',
                path,
                minimum_fraction=q.minimum_valid_fraction,
                check=check,
            )
            products.append(
                dict(
                    path=path.name,
                    kind='dsm',
                    datum='EGM2008',
                    sha256=digest(path),
                    mosaic=r,
                )
            )

        def public(value):
            if isinstance(value, dict):
                return {
                    k: public(v)
                    for k, v in value.items()
                    if k != 'source_sha256'
                }
            if isinstance(value, list):
                return [public(v) for v in value]
            return value

        result = dict(
            schema='geofathom-regional-preparation-1',
            plan=approved,
            products=public(products),
            acquisitions=receipts,
            transferred_bytes=total,
            qualification='Prepared calibrated regional assets; independent instrument/model uncertainty must be supplied before scientific fusion. Native gaps retained; no ground-accuracy attestation.',
        )
        (root / 'manifest.json').write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        check()
        staged = root / 'region.zip'
        with zipfile.ZipFile(
            staged, 'w', compression=zipfile.ZIP_STORED
        ) as archive:
            archive.write(root / 'manifest.json', 'manifest.json')
            archive.write(root / 'target.tif', 'target.tif')
            for product in products:
                archive.write(root / product['path'], product['path'])
        result['sha256'] = digest(staged)
        # No-overwrite atomic publication on the destination filesystem.
        import os

        os.link(staged, output)
        return result
