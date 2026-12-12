"""Render every registered studio recipe, with independent numerical oracles."""

import base64
import csv
import io
import math
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from terrain.studio_catalog import RECIPES, BY_ID, catalog
from terrain.studio_data import (
    Table,
    FigureInputError,
    pareto_mask,
    average_rank,
    sobol_indices,
    morris_effects,
    rectangular_grid,
)
from terrain.studio_routes import StudioInput, RasterInput
from terrain.studio_render import render


def csv_text(headers, rows):
    f = io.StringIO()
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(rows)
    return f.getvalue()


def grid(name, values, x=500000, unit='m'):
    values = np.asarray(values, dtype=np.float32)
    with MemoryFile() as mem:
        with mem.open(
            driver='GTiff',
            height=values.shape[0],
            width=values.shape[1],
            count=1,
            dtype='float32',
            transform=from_origin(x, 4500000, 10, 10),
            crs='EPSG:32617',
            nodata=-9999,
        ) as ds:
            ds.write(values, 1)
            ds.update_tags(TERRAIN_UNIT=unit)
        return RasterInput(
            name=name, data=base64.b64encode(mem.read()).decode(), unit=unit
        )


@pytest.fixture(scope='module')
def raster_fixture():
    yy, xx = np.indices((12, 14))
    z = 100 + xx * 2 + yy + np.sin(xx / 3)
    return [
        grid('Baseline', z),
        grid('Candidate', z + 2),
        grid('Sigma', np.ones_like(z)),
    ], grid('Classes', (xx + yy) % 4, unit='class')


def table_input(recipe):
    rows = []
    for i in range(12):
        y = 4 + i * 0.8 + math.sin(i)
        rows.append(
            [
                i,
                'Scenario ' + str(i),
                ['North', 'South', 'East'][i % 3],
                y,
                3 + i * 0.4,
                y - 1,
                y + 2,
                2 + i % 4,
            ]
        )
    text = csv_text(
        ['time', 'name', 'group', 'value', 'other', 'lower', 'upper', 'size'],
        rows,
    )
    args = dict(
        recipe=recipe,
        csv=text,
        x='time',
        y='value',
        z='other',
        group='group',
        low='lower',
        high='upper',
        columns=['value', 'other'],
        width_mm=100,
        height_mm=80,
        dpi=120,
    )
    if recipe in {
        'grouped_bar',
        'stacked_bar',
        'horizontal_bar',
        'lollipop',
        'pie',
        'rank_change',
        'tornado',
        'radar',
    }:
        args['x'] = 'name'
    if recipe == 'bubble':
        args['z'] = 'size'
    if recipe == 'sobol':
        rng = np.random.default_rng(42)
        a, b = rng.random((2, 128, 2))
        f = lambda x: x[:, 0] + 2 * x[:, 1]
        hybrids = [
            np.column_stack((b[:, 0], a[:, 1])),
            np.column_stack((a[:, 0], b[:, 1])),
        ]
        args.update(
            csv=csv_text(
                ['A', 'B', 'factor1', 'factor2'],
                zip(f(a), f(b), f(hybrids[0]), f(hybrids[1])),
            ),
            x='A',
            y='B',
            columns=['factor1', 'factor2'],
        )
    if recipe == 'morris':
        points = [
            ('t1', 0, 0, 0),
            ('t1', 0.5, 0, 1),
            ('t1', 0.5, 0.5, 2.5),
            ('t2', 0.5, 0.5, 2.5),
            ('t2', 1, 0.5, 3.5),
            ('t2', 1, 1, 5),
        ]
        args.update(
            csv=csv_text(['trajectory', 'a', 'b', 'response'], points),
            x='trajectory',
            y='response',
            columns=['a', 'b'],
        )
    if recipe == 'response_surface':
        args.update(
            csv=csv_text(
                ['a', 'b', 'response'],
                [(i, j, i * i + j) for i in range(3) for j in range(4)],
            ),
            x='a',
            y='b',
            z='response',
        )
    if recipe in {
        'autocorrelation',
        'lag_scatter',
        'rolling_mean',
        'seasonal_cycle',
        'seasonal_anomaly',
        'seasonal_heatmap',
    }:
        args['parameter'] = 3
    return StudioInput(**args)


@pytest.mark.parametrize('recipe', list(BY_ID))
def test_every_recipe_renders_actual_data(recipe, raster_fixture):
    from terrain.studio_domain_catalog import IDS
    # Publication recipes require distinct interval bindings, paired rasters,
    # or actual vector geometry. Exercise them in the full-format matrix too.
    if recipe == 'research_time_fan':
        rows = [(i, i + 3, i, i + 6, i + 2, i + 4) for i in range(12)]
        body = StudioInput(
            recipe=recipe,
            csv=csv_text(
                [
                    'time',
                    'value',
                    'outer_lo',
                    'outer_hi',
                    'inner_lo',
                    'inner_hi',
                ],
                rows,
            ),
            x='time',
            y='value',
            columns=['outer_lo', 'outer_hi', 'inner_lo', 'inner_hi'],
            width_mm=160,
            height_mm=100,
        )
    elif recipe == 'research_spacetime_lag':
        rows = [(s, t, s + t, 12 + s + t) for s in (0, 1, 2) for t in (1, 2, 3)]
        body = StudioInput(
            recipe=recipe,
            csv=csv_text(['space', 'time', 'value', 'pairs'], rows),
            x='space',
            y='time',
            z='value',
            columns=['pairs'],
            width_mm=160,
            height_mm=100,
        )
    elif recipe in {
        'research_map_agreement',
        'research_map_bivariate',
        'research_map_change',
    }:
        body = StudioInput(
            recipe=recipe,
            rasters=raster_fixture[0][:2],
            width_mm=160,
            height_mm=100,
        )
    elif recipe in {'research_vector_map', 'research_vector_overlay'}:
        from pyproj import Transformer

        inverse = Transformer.from_crs(32617, 4326, always_xy=True)

        def coord(x, y):
            return list(inverse.transform(x, y))

        ring = [
            coord(x, y)
            for x, y in [
                (500010, 4499910),
                (500080, 4499910),
                (500080, 4499980),
                (500010, 4499980),
                (500010, 4499910),
            ]
        ]
        features = {
            'type': 'FeatureCollection',
            'features': [
                {
                    'type': 'Feature',
                    'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                    'properties': {'value': 2},
                },
                {
                    'type': 'Feature',
                    'geometry': {
                        'type': 'Point',
                        'coordinates': coord(500050, 4499950),
                    },
                    'properties': {'value': 3},
                },
            ],
        }
        body = StudioInput(
            recipe=recipe,
            vector_geojson=features,
            vector_attribute='value',
            vector_epsg=32617,
            rasters=raster_fixture[0][:1] if recipe.endswith('overlay') else [],
            width_mm=160,
            height_mm=100,
        )
    elif recipe in IDS:
        body = domain_input(recipe, raster_fixture)
    elif BY_ID[recipe][3] == 'table':
        body = table_input(recipe)
    else:
        rasters, classes = raster_fixture
        selected = (
            [classes]
            if recipe == 'raster_classes'
            else rasters[:3]
            if recipe == 'raster_significant_change'
            else rasters[:2]
            if recipe
            in {
                'raster_difference',
                'raster_uncertainty',
                'raster_exceedance',
                'raster_matrix',
            }
            else rasters[:1]
        )
        extra = (
            dict(
                csv='e,n\n500005,4499995\n500015,4499995\n500025,4499995',
                x='e',
                y='n',
            )
            if recipe == 'raster_profile'
            else {}
        )
        body = StudioInput(
            recipe=recipe,
            rasters=selected,
            width_mm=115,
            height_mm=90,
            dpi=120,
            **extra,
        )
    image, metadata, table = render(body)
    assert image[:8] == b'\x89PNG\r\n\x1a\n'
    assert len(image) > 2000
    assert metadata['recipe'] == recipe and metadata['used_count'] > 0
    assert metadata['family'] == BY_ID[recipe][2]
    assert metadata['layout']['canvas_pixels'][0] > 0
    assert metadata['layout']['layout_frozen'] and isinstance(
        metadata['layout']['preflight_passed'], bool
    )
    assert metadata['plot_table_rows'] == max(0, len(table) - 1)
    import json

    json.dumps({'metadata': metadata, 'table': table}, allow_nan=False)
    import os, json
    from pathlib import Path

    target = os.environ.get('GEOFATHOM_FIGURE_REVIEW_DIR')
    if target:
        folder = Path(target)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (recipe + '.png')).write_bytes(image)
        (folder / (recipe + '.json')).write_text(
            json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8'
        )
    # Verify vector output for each recipe, not only one representative plot.
    svg, svg_meta, svg_table = render(body.model_copy(update={'format': 'svg'}))
    assert (
        svg_table == table and svg_meta['used_count'] == metadata['used_count']
    )
    assert svg.startswith(b'<?xml') and b'<svg' in svg
    pdf, pdf_meta, pdf_table = render(body.model_copy(update={'format': 'pdf'}))
    assert (
        pdf_table == table and pdf_meta['used_count'] == metadata['used_count']
    )
    assert pdf.startswith(b'%PDF')
    from pypdf import PdfReader

    page = PdfReader(io.BytesIO(pdf)).pages[0]
    assert float(page.mediabox.width) == pytest.approx(
        body.width_mm / 25.4 * 72, abs=0.01
    )
    assert float(page.mediabox.height) == pytest.approx(
        body.height_mm / 25.4 * 72, abs=0.01
    )
    from PIL import Image

    with Image.open(io.BytesIO(image)) as rendered:
        assert abs(rendered.width - body.width_mm / 25.4 * body.dpi) <= 1
        assert abs(rendered.height - body.height_mm / 25.4 * body.dpi) <= 1
        assert rendered.info['dpi'][0] == pytest.approx(body.dpi, abs=0.1)
        assert np.asarray(rendered.convert('RGB')).std() > 1
    if BY_ID[recipe][3] == 'table':
        assert len(table) >= 2
    if recipe == 'raster_difference':
        assert metadata['mean'] == pytest.approx(2)
    if recipe == 'raster_uncertainty':
        assert metadata['mean'] == pytest.approx(math.sqrt(2))
    if recipe == 'raster_exceedance':
        assert metadata['mean'] == 1
    if recipe == 'raster_significant_change':
        assert metadata['mean'] == 1
    if recipe == 'morris':
        assert np.array([row[1:] for row in table[1:]]) == pytest.approx(
            np.array([[2, 0], [3, 0]])
        )
    if recipe == 'rank_change':
        assert table[1][1] == 12
    if recipe == 'pareto':
        assert table[1][-1] in (0, 1)


def test_catalog_count_and_unique_recipes():
    assert len(RECIPES) == len(BY_ID) == len(catalog()) == 208
    assert len({r['title'] for r in catalog()}) == 208


@pytest.mark.parametrize(
    'fmt,magic', [('svg', b'<?xml'), ('pdf', b'%PDF'), ('tiff', b'II*\x00')]
)
def test_publication_formats(fmt, magic):
    body = table_input('parallel_coordinates').model_copy(
        update={'format': fmt, 'dpi': 300}
    )
    data, _, _ = render(body)
    assert data.startswith(magic)


def test_numerical_pareto_matches_brute_force_including_ties():
    x = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 1.0])
    y = np.array([3.0, 3.0, 2.0, 4.0, 1.0, 5.0, 4.0])
    for mx in (False, True):
        for my in (False, True):
            a = -x if mx else x
            b = -y if my else y
            expected = [
                not any(
                    (a[j] <= a[i] and b[j] <= b[i])
                    and (a[j] < a[i] or b[j] < b[i])
                    for j in range(len(x))
                )
                for i in range(len(x))
            ]
            assert pareto_mask(x, y, mx, my).tolist() == expected
    assert average_rank(np.array([5.0, 5.0, 1.0])).tolist() == [1.5, 1.5, 3.0]


def test_sobol_additive_model_and_morris_linear_effects():
    rng = np.random.default_rng(8)
    a, b = rng.random((2, 30000, 2))
    f = lambda x: x[:, 0] + 2 * x[:, 1]
    first, total = sobol_indices(
        f(a),
        f(b),
        [
            f(np.column_stack((b[:, 0], a[:, 1]))),
            f(np.column_stack((a[:, 0], b[:, 1]))),
        ],
    )
    assert first == pytest.approx([0.2, 0.8], abs=0.03)
    assert total == pytest.approx([0.2, 0.8], abs=0.03)
    result = morris_effects(
        np.array(['a'] * 3 + ['b'] * 3),
        np.array([0, 1, 2.5, 2.5, 3.5, 5.0]),
        np.array([[0, 0], [0.5, 0], [0.5, 0.5], [0.5, 0.5], [1, 0.5], [1, 1]]),
    )
    assert result[0] == pytest.approx([2, 3])
    assert result[1] == pytest.approx([0, 0])


def test_strict_data_rejection_and_missing_values(raster_fixture):
    with pytest.raises(FigureInputError):
        Table('x,x\n1,2')
    with pytest.raises(FigureInputError):
        Table('x,y\n1')
    with pytest.raises(FigureInputError):
        Table('x\nNaN').numeric('x')
    a, _, n = Table('x,y\n1,2\n,3\n4,5').aligned(['x', 'y'])
    assert n == 2 and a[0].tolist() == [1, 4]
    with pytest.raises(FigureInputError):
        rectangular_grid(
            np.array([1, 2, 2]), np.array([1, 2, 3]), np.array([1, 2, 3])
        )
    with pytest.raises(FigureInputError):
        sobol_indices(np.ones(8), np.ones(8), [np.ones(8)])
    with pytest.raises(FigureInputError):
        morris_effects(
            np.array(['a'] * 3),
            np.ones(3),
            np.array([[0, 0], [0.5, 0.5], [1, 1]]),
        )
    rasters, _ = raster_fixture
    with pytest.raises(FigureInputError, match='must match'):
        render(
            StudioInput(
                recipe='raster_difference',
                rasters=[
                    rasters[0],
                    grid('Shifted', np.ones((12, 14)), x=500010),
                ],
            )
        )
    with pytest.raises(FigureInputError, match='contain'):
        render(
            StudioInput(
                recipe='uncertainty_band',
                csv='x,y,l,h\n1,2,3,4\n2,3,4,5',
                x='x',
                y='y',
                low='l',
                high='h',
            )
        )
    with pytest.raises(FigureInputError, match='equally spaced'):
        render(
            StudioInput(
                recipe='rolling_mean',
                csv='x,y\n1,2\n2,3\n4,5',
                x='x',
                y='y',
                parameter=2,
            )
        )


def test_api_catalog_render_metadata_and_validation():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from terrain.studio_routes import router

    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.get('/terrain/studio/catalog')
        assert response.status_code == 200
        assert (
            response.json()['additional_recipe_count']
            + response.json()['legacy_recipe_count']
            == 232
        )
        assert (
            response.json()['basic_recipe_count'] == 40
            and response.json()['professional_recipe_count'] == 192
        )
        response = client.post(
            '/terrain/studio/render', json=table_input('pareto').model_dump()
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert len(result['metadata']['csv_sha256']) == 64
        assert result['table'][0][-1] == 'nondominated'
        assert base64.b64decode(result['figure']).startswith(b'\x89PNG')
        assert (
            client.post(
                '/terrain/studio/render', json={'recipe': 'missing'}
            ).status_code
            == 422
        )
        assert (
            client.post(
                '/terrain/studio/render',
                json={'recipe': 'pie', 'csv': 'a,b\nX,-2', 'x': 'a', 'y': 'b'},
            ).status_code
            == 422
        )


def test_raster_table_exact_alignment_and_bounded_sampling(raster_fixture):
    from terrain.studio_data import raster_table

    rasters, _ = raster_fixture
    out = raster_table(rasters[:2], limit=20)
    receipt = out['metadata']
    assert (
        receipt['population_cells'] == 168
        and receipt['sample_cells'] <= 20
        and receipt['stride'] == 9
    )
    data = Table(out['csv'])
    assert len(data.rows) == receipt['sample_cells']
    assert np.allclose(
        data.numeric(data.names[3]) - data.numeric(data.names[2]), 2
    )
    assert data.numeric('grid_x')[0] == 500005
    assert data.numeric('grid_y')[0] == 4499995
    full = raster_table(rasters[:1])
    assert (
        full['metadata']['sampling'] == 'all_cells'
        and full['metadata']['sample_cells'] == 168
    )


@pytest.mark.parametrize('style', ['heatmap', 'filled', 'contour', 'surface'])
def test_response_views_use_identical_actual_design_and_mask_missing(style):
    rows = [
        (a, b, None if (a, b) == (4, 5) else a + 2 * b)
        for b in [0, 2, 5]
        for a in [0, 1, 4]
    ]
    body = StudioInput(
        recipe='response_surface',
        csv=csv_text(['a', 'b', 'response'], rows),
        x='a',
        y='b',
        z='response',
        response_style=style,
        optimum='max',
        width_mm=180,
        height_mm=130,
    )
    png, meta, table = render(body)
    assert png.startswith(b'\x89PNG')
    assert (
        meta['grid_positions'] == 9
        and meta['missing_positions'] == 1
        and meta['used_count'] == 8
    )
    assert meta['observed_optimum'] == [1.0, 5.0, 11.0]
    assert table[-1] == [4.0, 5.0, None]
    assert meta['interpolation'] == (
        'none'
        if style == 'heatmap'
        else 'visual interpolation within complete evaluated cells only'
    )
    assert meta['layout']['potentially_clipped_axes'] == []


def test_profile_gaps_delta_and_actual_raster_sampling(raster_fixture):
    body = StudioInput(
        recipe='multi_line',
        csv='distance,base,scenario\n0,1,3\n10,,4\n20,2,\n30,3,5',
        x='distance',
        columns=['base', 'scenario'],
        profile_style='delta',
    )
    _, meta, table = render(body)
    assert table[1:] == [[0.0, 2.0], [10.0, None], [20.0, None], [30.0, 2.0]]
    assert meta['series_valid_counts'] == [2]
    rasters, _ = raster_fixture
    body = StudioInput(
        recipe='raster_profile',
        rasters=rasters[:2],
        csv='e,n\n500005,4499995\n500015,4499995\n500155,4499995',
        x='e',
        y='n',
        profile_style='delta',
    )
    _, meta, table = render(body)
    assert table[1][1] == pytest.approx(2)
    assert table[2] == pytest.approx([10, 2])
    assert table[3] == [150.0, None]
    assert meta['used_count'] == 2


def test_profile_multiple_uncertainty_bands_preserve_missing_bounds():
    csv = 'distance,a,al,ah,b,bl,bh\n0,10,9,11,12,11,13\n5,11,,12,13,12,14\n10,12,11,13,14,13,15'
    _, meta, table = render(
        StudioInput(
            recipe='multi_line',
            csv=csv,
            x='distance',
            columns=['a', 'al', 'ah', 'b', 'bl', 'bh'],
            profile_style='bands',
        )
    )
    assert table[2] == [5.0, 11.0, None, 12.0, 13.0, 12.0, 14.0]
    assert meta['series_valid_counts'] == [3, 2, 3, 3, 3, 3]
    assert 'Supplied pointwise' in meta['interval_note']


def test_matrix_shared_classes_and_range(raster_fixture):
    rasters, classes = raster_fixture
    _, meta, _ = render(
        StudioInput(
            recipe='raster_matrix',
            rasters=rasters[:2],
            map_style='diverging',
            map_columns=2,
            map_min=-150,
            map_max=150,
            map_common_mask=True,
            width_mm=230,
            height_mm=140,
        )
    )
    assert meta['display_min'] == -150 and meta['display_max'] == 150
    assert meta['common_cells'] == 168 and meta['map_columns'] == 2
    assert meta['layout']['potentially_clipped_axes'] == []
    _, meta, _ = render(
        StudioInput(
            recipe='raster_matrix',
            rasters=[classes, classes],
            map_style='categorical',
            width_mm=230,
            height_mm=140,
        )
    )
    assert meta['class_codes'] == [0.0, 1.0, 2.0, 3.0]
    _, meta, _ = render(
        StudioInput(
            recipe='raster_matrix',
            rasters=rasters[:2],
            class_breaks=[90, 110, 130, 150],
            width_mm=230,
            height_mm=140,
        )
    )
    assert meta['display_min'] == 90 and meta['display_max'] == 150


def test_publication_composer_vector_export_and_reproducible_raster(
    raster_fixture,
):
    from terrain.studio_routes import CompositionInput, render_composition
    from PIL import Image
    from pypdf import PdfReader

    rasters, _ = raster_fixture
    panels = [
        StudioInput(
            recipe='raster_continuous', rasters=rasters[:1], title='Terrain map'
        ),
        table_input('response_surface').model_copy(
            update={'response_style': 'heatmap', 'title': 'Response grid'}
        ),
        table_input('multi_line').model_copy(
            update={'title': 'Profile curves', 'profile_style': 'overlay'}
        ),
        table_input('pareto').model_copy(update={'title': 'Tradeoffs'}),
    ]
    body = CompositionInput(
        panels=panels,
        title='Combined scientific figure',
        caption='Observed and computed quantities.',
        columns=2,
        width_mm=240,
        height_mm=200,
    )
    png, meta = render_composition(body)
    assert meta['panel_count'] == 4 and [
        p['label'] for p in meta['panels']
    ] == list('abcd')
    assert meta['layout']['potentially_clipped_axes'] == []
    image = Image.open(io.BytesIO(png))
    assert image.width == pytest.approx(240 / 25.4 * 120, abs=1)
    assert image.height == pytest.approx(200 / 25.4 * 120, abs=1)
    second, _ = render_composition(body)
    assert np.array_equal(
        np.asarray(image), np.asarray(Image.open(io.BytesIO(second)))
    )
    pdf, _ = render_composition(body.model_copy(update={'format': 'pdf'}))
    page = PdfReader(io.BytesIO(pdf)).pages[0]
    text = page.extract_text()
    assert all(
        title in text
        for title in [
            'Terrain map',
            'Response grid',
            'Profile curves',
            'Tradeoffs',
            'Combined scientific figure',
        ]
    )
    assert float(page.mediabox.width) == pytest.approx(
        240 / 25.4 * 72, abs=0.01
    )
    svg, _ = render_composition(body.model_copy(update={'format': 'svg'}))
    assert b'Combined scientific figure' in svg and b'Response grid' in svg


def test_native_vector_panel_composes_with_extended_recipes():
    from terrain.studio_routes import CompositionInput, LegacyPanel, render_composition
    from terrain.figure_routes import FigurePDFInput
    from pypdf import PdfReader

    scene = FigurePDFInput(
        title='Native exact histogram',
        primitives=[
            {
                'kind': 'rect',
                'x': 100,
                'y': 150,
                'width': 50,
                'height': 200,
                'fill': '#24639b',
            },
            {
                'kind': 'text',
                'x': 100,
                'y': 100,
                'text': 'Native histogram',
                'font_size': 22,
                'fill': '#222222',
            },
        ],
    )
    legacy = LegacyPanel(
        scene=scene,
        table=[['bin', 'count'], [1, 3]],
        provenance={'source': 'recorded'},
    )
    body = CompositionInput(
        panels=[legacy, table_input('pareto')], format='pdf'
    )
    pdf, meta = render_composition(body)
    assert meta['panels'][0]['table'] == [['bin', 'count'], [1, 3]]
    assert (
        'Native histogram' in PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
    )


def test_missing_global_design_and_regular_series_rejected():
    with pytest.raises(FigureInputError, match='complete aligned design'):
        render(
            StudioInput(
                recipe='sobol',
                csv='A,B,H\n1,2,3\n2,,4\n3,4,5',
                x='A',
                y='B',
                columns=['H'],
            )
        )
    with pytest.raises(FigureInputError, match='every observation'):
        render(
            StudioInput(
                recipe='rolling_mean',
                csv='x,y\n0,1\n1,\n2,3\n3,4',
                x='x',
                y='y',
                parameter=2,
            )
        )


def domain_input(recipe, raster_fixture):
    """Numerical inputs cover every new domain recipe without fabricated runtime data."""
    from terrain.studio_domain_catalog import MIN_RASTERS

    if BY_ID[recipe][3] == 'raster':
        rasters, classes = raster_fixture
        yy, xx = np.indices((12, 14))
        if recipe.startswith('spectral_'):
            bands = [
                grid('NIR', 0.42 + 0.008 * xx + 0.004 * yy, unit='reflectance'),
                grid('Red', 0.16 + 0.004 * xx + 0.001 * yy, unit='reflectance'),
                grid(
                    'Blue', 0.08 + 0.001 * xx + 0.003 * yy, unit='reflectance'
                ),
            ]
            selected = bands[: MIN_RASTERS.get(recipe, 2)]
        elif recipe.startswith('land_'):
            selected = [
                classes,
                grid('Later classes', (xx + yy + (xx > 6)) % 4, unit='class'),
            ][: MIN_RASTERS.get(recipe, 1)]
        else:
            selected = rasters[: MIN_RASTERS.get(recipe, 1)]
        return StudioInput(
            recipe=recipe, rasters=selected, width_mm=115, height_mm=90
        )
    values = []
    for i in range(24):
        v = 5 + i * 0.2 + math.sin(i * 0.8)
        values.append(
            [
                i + 1,
                'Scenario ' + str(i),
                ['North', 'South'][i % 2],
                v,
                2 + i * 0.3 + math.cos(i * 0.47),
                1 + i % 5,
                i % 2,
                int(i % 3 == 0),
                0.15 + 0.7 * (i % 2) + 0.03 * math.sin(i),
                0.2 + 0.008 * i,
                0.3 + 0.005 * i + 0.015 * math.sin(i),
            ]
        )
    headers = [
        'time',
        'name',
        'group',
        'value',
        'other',
        'size',
        'truth',
        'predicted',
        'probability',
        'reflectance_a',
        'reflectance_b',
    ]
    args = dict(
        recipe=recipe,
        csv=csv_text(headers, values),
        x='time',
        y='value',
        z='other',
        group='group',
        columns=['value', 'other'],
        width_mm=115,
        height_mm=90,
    )
    if recipe in {
        'basic_column',
        'basic_waterfall',
        'basic_paired_change',
        'basic_pareto_frequency',
        'basic_table_heatmap',
        'opt_regret',
    }:
        args['x'] = 'name'
    if recipe.startswith('spectral_'):
        args.update(
            y='reflectance_a', columns=['reflectance_a', 'reflectance_b']
        )
    if recipe == 'remote_selective_accuracy':
        args.update(
            csv='coverage,accuracy,accepted\n1,0.8,100\n0.5,0.9,50',
            x='coverage',
            y='accuracy',
            z='accepted',
        )
    if recipe == 'remote_reliability':
        args.update(csv='x,y,z\n0.1,0.2,10\n0.7,0.8,20', x='x', y='y', z='z')
    if recipe == 'remote_roc':
        args.update(csv='x,y\n0,0\n0.2,0.8\n1,1', x='x', y='y')
    if recipe == 'remote_joint_posterior':
        args.update(
            csv='x,y,z\n1,20,0.2\n1,50,0.3\n3,20,0.1\n3,50,0.4',
            x='x',
            y='y',
            z='z',
        )
    if recipe == 'remote_posterior_marginal':
        args.update(csv='x,y\n1,0.2\n2,0.5\n4,0.3', x='x', y='y')
    if recipe == 'remote_anchor_quantiles':
        args.update(csv='x,y\n0,-0.1\n0.5,0\n1,0.2', x='x', y='y')
    if recipe in {
        'model_roc',
        'model_pr',
        'model_threshold',
        'model_gain',
        'model_lift',
        'model_calibration',
    }:
        args.update(x='truth', y='probability')
    if recipe in {'model_confusion', 'model_class_metrics'}:
        args.update(x='truth', y='predicted')
    if recipe == 'opt_interaction':
        args.update(
            csv=csv_text(
                ['a', 'b', 'response'],
                [(i, j, i * i + j * i) for i in range(4) for j in range(3)],
            ),
            x='a',
            y='b',
            z='response',
        )
    if recipe == 'hydro_flashiness':
        args.update(
            csv=csv_text(
                ['time', 'discharge', 'period'],
                [(i, 2 + math.sin(i), j) for j in ['A', 'B'] for i in range(8)],
            ),
            x='time',
            y='discharge',
            group='period',
        )
    if recipe == 'spatial_null_distribution':
        args.update(
            csv=csv_text(
                ['null', 'observed'], [(i / 10, 1.5) for i in range(20)]
            ),
            x='null',
            y='observed',
        )
    if recipe == 'spatial_zonal_coverage':
        args.update(
            csv=csv_text(
                ['zone', 'valid', 'total'], [['A', 4, 5], ['B', 7, 10]]
            ),
            x='zone',
            y='valid',
            z='total',
        )
    return StudioInput(**args)


def test_domain_numeric_oracles():
    from terrain.studio_domain_model import binary_curve, pca, domination_counts
    from terrain.studio_domain_raster import local_moments, patch_labels, safe_ratio
    from terrain.studio_domain_table import ranks

    y = np.array([0.0, 1.0, 0.0, 1.0])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    _, tp, fp, p, n = binary_curve(y, s)
    assert (
        p == n == 2
        and tp.tolist() == [0, 1, 2, 2, 2]
        and fp.tolist() == [0, 0, 0, 1, 2]
    )
    assert ranks(np.array([2.0, 1.0, 2.0])).tolist() == [2.5, 1.0, 2.5]
    m = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    score, eig, load = pca(m)
    assert eig[0] == pytest.approx(2.0) and eig[1] == pytest.approx(
        0.0, abs=1e-12
    )
    assert domination_counts(
        np.array(
            [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [0.0, 4.0, 2.0], [1.0, 2.0, 3.0]]
        )
    ).tolist() == [0, 2, 0, 0]
    z = np.arange(9, dtype=float).reshape(3, 3)
    mean, sd, span, rms, count = local_moments(z)
    assert mean[1, 1] == 4 and sd[1, 1] == pytest.approx(np.sqrt(5))
    assert (
        span[1, 1] == 6
        and count[1, 1] == 4
        and rms[1, 1] == pytest.approx(np.sqrt(5))
    )
    labels, sizes, codes = patch_labels(
        np.array([[1.0, 1.0, 2.0], [2.0, 1.0, 2.0], [2.0, 2.0, np.nan]])
    )
    assert sorted(sizes.tolist()) == [2, 3, 3]
    assert np.isnan(safe_ratio(np.array([1.0]), np.array([0.0]))[0])


def test_domain_actual_values(raster_fixture):
    ndvi = domain_input('spectral_ndvi', raster_fixture)
    _, meta, _ = render(ndvi)
    yy, xx = np.indices((12, 14))
    nir = (0.42 + 0.008 * xx + 0.004 * yy).astype(np.float32).astype(float)
    red = (0.16 + 0.004 * xx + 0.001 * yy).astype(np.float32).astype(float)
    assert meta['mean'] == pytest.approx(
        float(np.mean((nir - red) / (nir + red)))
    )
    _, meta, table = render(
        StudioInput(
            recipe='model_roc',
            csv='truth,score\n0,.1\n1,.8\n0,.2\n1,.9',
            x='truth',
            y='score',
        )
    )
    assert meta['auc'] == pytest.approx(1)
    _, _, table = render(
        StudioInput(
            recipe='hydro_mass',
            csv='seconds,flow\n0,2\n10,4\n20,4',
            x='seconds',
            y='flow',
        )
    )
    assert table[-1] == [20.0, 70.0]
    _, _, table = render(
        StudioInput(
            recipe='basic_waterfall',
            csv='step,value\nA,10\nB,-3\nC,1',
            x='step',
            y='value',
        )
    )
    assert [r[-1] for r in table[1:]] == [10.0, 7.0, 8.0]


def test_domain_recipe_counts_and_tiers():
    from terrain.studio_domain_catalog import BASIC, PROFESSIONAL

    assert len(BASIC) == 16 and len(PROFESSIONAL) == 127
    entries = catalog()
    assert sum(r['tier'] == 'professional' for r in entries) == 192
    assert sum(r['tier'] == 'basic' for r in entries) == 16


def test_conditional_local_inference_is_reproducible_and_adjusted():
    from terrain.studio_inference import conditional_moran, adjust_by
    from terrain.studio_domain_raster import local_moments

    z = np.arange(25, dtype=float).reshape(5, 5)
    z[0, 0] = np.nan
    u = (z - np.nanmean(z)) / np.nanstd(z)
    lag, _, _, _, count = local_moments(u)
    p, q = conditional_moran(u, lag, count, 99, 3)
    p2, q2 = conditional_moran(u, lag, count, 99, 3)
    assert np.allclose(p, p2, equal_nan=True) and np.allclose(
        q, q2, equal_nan=True
    )
    assert np.isnan(p[0, 0]) and np.nanmin(p) >= 0.01
    assert np.all(q[np.isfinite(q)] >= p[np.isfinite(p)])
    assert adjust_by([0.01, 0.04, 0.03]).tolist() == pytest.approx(
        [0.055, 0.07333333333333333, 0.07333333333333333]
    )


def test_computed_raster_roundtrip(raster_fixture):
    from terrain.studio_data import read_grids

    body = domain_input('spectral_ndvi', raster_fixture)
    products = []
    _, meta, _ = render(body, grid_sink=products)
    assert len(products) == 1 and products[0]['unit'] == 'unitless'
    from terrain.studio_routes import RasterInput

    product = products[0]
    grid_out = read_grids(
        [
            RasterInput(
                name=product['name'], data=product['data'], unit=product['unit']
            )
        ]
    )[0]
    grids = read_grids(body.rasters)
    expected = (grids[0].values - grids[1].values) / (
        grids[0].values + grids[1].values
    )
    assert np.allclose(grid_out.values, expected, equal_nan=True)
    assert (
        grid_out.transform == grids[0].transform
        and grid_out.crs == grids[0].crs
    )
    assert grid_out.sha256 == product['sha256']


def test_multiband_physical_values_and_mixed_units_table():
    from terrain.studio_routes import RasterInput
    from terrain.studio_data import read_grids, raster_table, inspect_sources, aligned_grids

    with MemoryFile() as mem:
        with mem.open(
            driver='GTiff',
            height=3,
            width=3,
            count=2,
            dtype='uint16',
            transform=from_origin(500000, 4500000, 10, 10),
            crs='EPSG:32617',
            nodata=65535,
        ) as ds:
            ds.write(np.arange(9, dtype=np.uint16).reshape(3, 3) + 10, 1)
            ds.write(np.arange(9, dtype=np.uint16).reshape(3, 3) + 100, 2)
            ds.scales = (0.01, 0.1)
            ds.offsets = (0.0, 1.0)
            ds.update_tags(1, TERRAIN_UNIT='reflectance')
            ds.update_tags(2, TERRAIN_UNIT='m')
        raw = base64.b64encode(mem.read()).decode()
    inputs = [
        RasterInput(name='Band A', data=raw, band=1),
        RasterInput(name='Band B', data=raw, band=2),
    ]
    grids = read_grids(inputs)
    assert grids[0].values[0, 0] == pytest.approx(0.1) and grids[1].values[
        0, 0
    ] == pytest.approx(11)
    with pytest.raises(FigureInputError, match='units'):
        aligned_grids(grids)
    out = raster_table(inputs)
    assert (
        out['metadata']['sample_cells'] == 9
        and out['metadata']['columns'][1]['band'] == 2
    )
    report = inspect_sources('a,b\n1,X\n,2', inputs)
    assert (
        report['aligned']
        and not report['same_unit']
        and report['common_valid_cells'] == 9
    )
    assert report['table']['columns'][0]['missing'] == 1
    assert report['rasters'][1]['band_count'] == 2
    with pytest.raises(FigureInputError, match='band'):
        read_grids([RasterInput(name='Bad', data=raw, band=3)])


def test_geostatistics_covariance_and_kriging_oracles():
    from terrain.studio_geostatistics import semivariance, fit_variogram, ordinary_kriging

    h = np.linspace(5, 100, 20)
    v = semivariance(h, 'exponential', 0.2, 3.0, 30.0)
    fit = fit_variogram(h, v, np.ones_like(h), 'exponential')
    assert fit['scale_m'] == pytest.approx(30, rel=0.07)
    assert fit['weighted_rmse'] < 0.02
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    spec = {
        'model': 'exponential',
        'nugget': 0.0,
        'partial_sill': 2.0,
        'scale_m': 1.0,
    }
    estimate, var = ordinary_kriging(
        points, np.array([1.0, 2.0, 3.0, 4.0]), [0.5, 0.5], spec
    )
    assert estimate == pytest.approx(2.5) and var > 0
    estimate, var = ordinary_kriging(
        points, np.array([1.0, 2.0, 3.0, 4.0]), [0.0, 0.0], spec
    )
    assert estimate == 1 and var == 0


def test_variogram_fit_and_conditional_kriging_views(raster_fixture):
    body = domain_input('spatial_variogram', raster_fixture)
    _, meta, table = render(
        body.model_copy(update={'variogram_model': 'exponential'})
    )
    assert (
        meta['variogram_fit']['partial_sill'] >= 0
        and table[0][-1] == 'fitted_semivariance'
    )
    _, meta, table = render(
        body.model_copy(
            update={
                'variogram_model': 'exponential',
                'variogram_view': 'kriging_validation',
                'kriging_neighbors': 8,
            }
        )
    )
    assert (
        meta['validation_count'] == 168
        and meta['rmse'] >= 0
        and len(table) == 169
    )


def test_calibrated_domain_models_independent_oracles():
    from terrain.studio_calibrated_models import spectral_unmix, linear_reservoir, calibrate_reservoir, block_regression, voxel_counts

    signatures = np.array([[0.1, 0.7, 0.3], [0.6, 0.2, 0.4], [0.2, 0.3, 0.8]])
    truth = np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.0, 0.5, 0.5]])
    fractions, error, receipt = spectral_unmix(truth @ signatures, signatures)
    assert np.allclose(fractions, truth, atol=2e-5)
    assert np.allclose(fractions.sum(axis=1), 1) and np.max(error) < 1e-5
    rain = np.random.default_rng(8).uniform(0, 20, 100)
    flow, storage = linear_reservoir(rain, 0.72, 0.65)
    assert np.sum(flow) + storage[-1] == pytest.approx(0.65 * np.sum(rain))
    fit, s, diagnostics = calibrate_reservoir(rain, flow, 0.7)
    assert diagnostics['validation']['rmse'] < 0.01
    assert diagnostics['recession'] == pytest.approx(0.72, abs=0.001)
    changed = flow.copy()
    changed[70:] += 50
    fit2, _, receipt2 = calibrate_reservoir(rain, changed, 0.7)
    assert np.array_equal(fit, fit2) and receipt2['validation']['rmse'] > 40
    coords = np.array(
        [(i * 100, j * 100) for i in range(6) for j in range(6)], float
    )
    features = np.column_stack((coords[:, 0] / 100, coords[:, 1] / 100))
    y = 3 + features[:, 0] * 2 - features[:, 1]
    pred, fold, receipt = block_regression(coords, features, y, 150, 4, 0)
    assert np.allclose(pred, y) and len(np.unique(fold)) == 4
    for cell in np.unique(np.floor(coords / 150), axis=0):
        assert (
            len(np.unique(fold[np.all(np.floor(coords / 150) == cell, axis=1)]))
            == 1
        )
    centers, counts, origin = voxel_counts(
        [0, 0.2, 1.1], [0, 0.2, 0], [0, 0.2, 0], 1
    )
    assert counts.tolist() == [2, 1] and np.allclose(
        centers, [[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]
    )


def test_domain_advanced_figures_actual_rendering():
    from terrain.studio_routes import StudioInput
    from terrain.studio_render import render
    from terrain.studio_calibrated_models import linear_reservoir

    rain = np.random.default_rng(8).uniform(0, 20, 40)
    q, _ = linear_reservoir(rain, 0.7, 0.6)
    csv = 'time,flow,rain\n' + '\n'.join(
        f'{i},{a},{b}' for i, (a, b) in enumerate(zip(q, rain))
    )
    _, meta, table = render(
        StudioInput(
            recipe='hydro_runoff',
            csv=csv,
            x='time',
            y='flow',
            z='rain',
            hydrology_mode='calibrated_reservoir',
        )
    )
    assert meta['calibration']['validation']['rmse'] < 0.02 and len(table) == 41
    csv = 'east,north,target,a,b\n' + '\n'.join(
        f'{i*100},{j*100},{3+2*i-j},{i},{j}' for i in range(6) for j in range(6)
    )
    _, meta, table = render(
        StudioInput(
            recipe='model_learning',
            csv=csv,
            x='east',
            y='north',
            z='target',
            columns=['a', 'b'],
            model_validation='spatial_blocks',
            block_size_m=150,
            validation_folds=4,
            ridge_penalty=0,
        )
    )
    assert (
        meta['spatial_validation']['overall']['rmse'] < 1e-10
        and len(table) == 37
    )
    _, meta, table = render(
        StudioInput(
            recipe='point_density',
            csv='x,y,z\n0,0,0\n.2,.2,.2\n1.1,0,0',
            x='x',
            y='y',
            z='z',
            point_mode='voxel',
            voxel_size=1,
        )
    )
    assert (
        meta['occupied_voxels'] == 2 and sum(row[3] for row in table[1:]) == 3
    )


def test_publication_preflight_measures_actual_tick_overlaps():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from terrain.studio_publication import layout_receipt, fit_publication_text, publication_title

    fig = Figure(figsize=(4, 3), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.bar(range(5), [1, 2, 3, 4, 5])
    ax.set_xticks(range(5), ['Long category ' + str(i) for i in range(5)])
    before = layout_receipt(fig)
    fit_publication_text(fig)
    after = layout_receipt(fig)
    assert len(after['tick_overlaps']) <= len(before['tick_overlaps'])
    assert '\n' in publication_title(
        'A long scientific title that cannot fit onto a narrow journal column',
        65,
        12,
    )


def test_basic_new_numeric_outputs():
    _, meta, table = render(
        StudioInput(recipe='basic_lorenz', csv='v\n1\n1\n1', y='v')
    )
    assert meta['gini'] == pytest.approx(0) and table[-1] == [1.0, 1.0]
    _, _, table = render(
        StudioInput(recipe='basic_index', csv='t,v\n2,6\n1,3', x='t', y='v')
    )
    assert table[-1] == [2.0, 200.0]
    _, _, table = render(
        StudioInput(recipe='basic_rank', csv='v\n2\n1\n5', y='v')
    )
    assert table[1:] == [[1, 5.0], [2, 2.0], [3, 1.0]]
    _, _, table = render(
        StudioInput(
            recipe='basic_group_summary',
            csv='g,v\na,1\na,3\nb,5',
            group='g',
            y='v',
        )
    )
    assert (
        table[1][2] == 2
        and table[1][3] == pytest.approx(np.sqrt(2))
        and table[2][3] is None
    )


def test_kriging_predictions_preserve_observations_and_distance_limit():
    from terrain.studio_geostatistics import predict_missing_grid

    z = np.array(
        [
            [1.0, 2.0, 3.0, np.nan],
            [1.0, np.nan, 3.0, np.nan],
            [1.0, 2.0, 3.0, np.nan],
        ]
    )
    fit = {
        'model': 'exponential',
        'nugget': 0.0,
        'partial_sill': 2.0,
        'scale_m': 2.0,
    }
    out, sd, mask = predict_missing_grid(
        z, np.array([0.0, 1.0, 2.0, 10.0]), np.arange(3.0), fit, 8, 2
    )
    assert mask.sum() == 1 and np.isfinite(sd[1, 1]) and np.isfinite(out[1, 1])
    assert (
        np.array_equal(out[np.isfinite(z)], z[np.isfinite(z)])
        and np.isnan(out[:, 3]).all()
    )


def test_spatial_buffer_excludes_nearby_training_observations():
    from terrain.studio_calibrated_models import block_regression

    coords = np.array(
        [(i * 100, j * 100) for i in range(8) for j in range(8)], float
    )
    x = coords / 100
    y = 3 + x[:, 0] * 2 - x[:, 1]
    pred, fold, report = block_regression(coords, x, y, 200, 3, 0, 101)
    assert (
        np.allclose(pred, y)
        and sum(f['buffer_excluded'] for f in report['folds']) > 0
    )
    assert report['buffer_m'] == 101


def test_publication_layout_finalization_keeps_physical_size_and_data():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from terrain.studio_publication import prepare_publication

    fig = Figure(figsize=(4, 3), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    (line,) = ax.plot([0, 1, 2], [3, 5, 4])
    ax.set_xticks(
        [0, 1, 2], ['Long category A', 'Long category B', 'Long category C']
    )
    receipt = prepare_publication(fig)
    assert receipt['layout_frozen'] and receipt['layout_attempts']
    assert np.array_equal(fig.get_size_inches(), [4, 3])
    assert np.array_equal(line.get_ydata(), [3, 5, 4])
    assert isinstance(receipt['preflight_passed'], bool)
