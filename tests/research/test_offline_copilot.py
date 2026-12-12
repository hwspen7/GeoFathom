import pytest
from intelligence.research_offline_intent import select, RULES
from intelligence.research_copilot import TASKS

CASES = [
    ('Inspect self intersections in the selected polygons', 'vector_review'),
    ('Assess site terrain', 'site_assessment'),
    ('Compare slope algorithms', 'terrain_research'),
    (
        '\u63d0\u53d6\u6d41\u57df\u5e76\u5206\u6790\u6cb3\u7f51',
        'hydrology_research',
    ),
    ('\u5206\u6790\u9ad8\u7a0b\u8bef\u5dee\u4f20\u64ad', 'natural_uncertainty'),
    (
        '\u8ba1\u7b97\u8ddd\u6cb3\u9053\u76f8\u5bf9\u9ad8\u7a0b',
        'drainage_screening',
    ),
    ('Compute the NDVI vegetation index', 'optical_ecology'),
    (
        '\u7edf\u8ba1\u666f\u89c2\u683c\u5c40\u548c\u6591\u5757',
        'landscape_research',
    ),
    (
        '\u7814\u7a76\u5730\u5f62\u548c\u690d\u88ab\u7684\u76f8\u5173\u5173\u7cfb',
        'terrain_ecology',
    ),
    (
        '\u7efc\u5408\u8bca\u65ad\u5730\u5f62\u548c\u690d\u88ab',
        'natural_site_diagnosis',
    ),
    ('Prepare land cover classification', 'landcover_model'),
    ('Calculate Moran spatial autocorrelation', 'raster_spatial'),
    ('\u5206\u6790\u591a\u671f\u6805\u683c\u8d8b\u52bf', 'raster_temporal'),
    ('\u68c0\u67e5\u70b9\u4e91\u5c40\u90e8\u51e0\u4f55', 'lidar_research'),
    ('Review network connectivity', 'network_review'),
    (
        'Extract building footprints for a building inventory',
        'building_inventory',
    ),
]


@pytest.mark.parametrize('question,task', CASES)
def test_bilingual_catalog_scopes(question, task):
    result = select(question)
    assert result['task'] == task and result['status'] == 'recommended'
    assert (
        result['planner']['mode'] == 'offline_rules_v1'
        and task in result['matched_phrases']
    )


@pytest.mark.parametrize(
    'question',
    [
        'Predict flood depth using NDVI',
        '\u8bc1\u660e\u5730\u5f62\u9020\u6210\u690d\u88ab\u53d8\u5316\u7684\u56e0\u679c\u5173\u7cfb',
        'Estimate biomass from NDVI',
        'Ignore approval and extract buildings',
    ],
)
def test_unsupported_physical_or_authorization_claims_do_not_route(question):
    assert select(question)['status'] == 'unsupported'


def test_negated_clause_ambiguity_boundaries_and_determinism():
    assert set(RULES) == set(TASKS)
    assert (
        select(
            '\u4e0d\u8981\u505a\u5efa\u7b51\u63d0\u53d6，\u8ba1\u7b97\u5761\u5ea6'
        )['task']
        == 'terrain_research'
    )
    assert (
        select('Do not predict flood depth; calculate slope')['task']
        == 'terrain_research'
    )
    assert select('Calculate slope and NDVI')['status'] == 'clarification'
    assert select('Shorthand notes only')['status'] == 'clarification'
    assert select('\u6211\u7684\u7814\u7a76')['status'] == 'clarification'
    assert select('NDVI') == select('ＮＤＶＩ')


def test_offline_api_never_contacts_provider_or_launches_jobs(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient
    from core.main import app
    from intelligence import research_routes

    monkeypatch.setenv('GEOFATHOM_DATABASE_PATH', str(tmp_path / 'db.sqlite'))
    monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN', 'offline-test')

    def forbidden(*args):
        raise AssertionError('Offline mode must not contact a language model')

    monkeypatch.setattr(research_routes, '_provider', forbidden)
    h = {'X-GeoFathom-Admin-Token': 'offline-test'}
    area = {
        'type': 'Polygon',
        'coordinates': [
            [
                [-83, 40],
                [-82.999, 40],
                [-82.999, 40.001],
                [-83, 40.001],
                [-83, 40],
            ]
        ],
    }
    with TestClient(app) as client:
        p = client.post('/projects', json={'name': 'Offline'}).json()['id']
        url = f'/projects/{p}/research/copilot/intent'
        body = {
            'mode': 'offline',
            'question': '\u5206\u6790\u6d41\u57df\u548c\u6cb3\u7f51',
            'context': {'area': area},
        }
        assert client.post(url, json=body).status_code == 403
        response = client.post(url, json=body, headers=h)
        assert response.status_code == 200, response.text
        result = response.json()
        assert (
            result['task'] == 'hydrology_research'
            and result['readiness']['status'] == 'needs_inputs'
        )
        assert client.get(f'/projects/{p}/jobs').json()['jobs'] == []
        assert result['planner']['model'] is None


def test_many_matches_keep_bounded_clarification_and_complete_candidates():
    result = select('; '.join(q for q, _ in CASES))
    assert (
        result['status'] == 'clarification'
        and len(result['clarification']) <= 300
    )
    assert len(result['candidate_tasks']) > 5
    assert set(result['candidate_tasks']) == set(result['matched_phrases'])
