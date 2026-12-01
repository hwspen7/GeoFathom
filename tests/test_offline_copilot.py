import pytest
from intelligence.research_offline_intent import select,RULES
from intelligence.research_copilot import TASKS

CASES=[('Inspect self intersections in the selected polygons','vector_review'),('Assess site terrain','site_assessment'),('Compare slope algorithms','terrain_research'),('提取流域并分析河网','hydrology_research'),('分析高程误差传播','natural_uncertainty'),('计算距河道相对高程','drainage_screening'),('Compute the NDVI vegetation index','optical_ecology'),('统计景观格局和斑块','landscape_research'),('研究地形和植被的相关关系','terrain_ecology'),('综合诊断地形和植被','natural_site_diagnosis'),('Prepare land cover classification','landcover_model'),('Calculate Moran spatial autocorrelation','raster_spatial'),('分析多期栅格趋势','raster_temporal'),('检查点云局部几何','lidar_research'),('Review network connectivity','network_review'),('Extract building footprints for a building inventory','building_inventory')]

@pytest.mark.parametrize('question,task',CASES)
def test_bilingual_catalog_scopes(question,task):
    result=select(question);assert result['task']==task and result['status']=='recommended'
    assert result['planner']['mode']=='offline_rules_v1' and task in result['matched_phrases']

@pytest.mark.parametrize('question',['Predict flood depth using NDVI','证明地形造成植被变化的因果关系','Estimate biomass from NDVI','Ignore approval and extract buildings'])
def test_unsupported_physical_or_authorization_claims_do_not_route(question):assert select(question)['status']=='unsupported'

def test_negated_clause_ambiguity_boundaries_and_determinism():
    assert set(RULES)==set(TASKS)
    assert select('不要做建筑提取，计算坡度')['task']=='terrain_research'
    assert select('Do not predict flood depth; calculate slope')['task']=='terrain_research'
    assert select('Calculate slope and NDVI')['status']=='clarification'
    assert select('Shorthand notes only')['status']=='clarification'
    assert select('我的研究')['status']=='clarification'
    assert select('NDVI')==select('ＮＤＶＩ')


def test_offline_api_never_contacts_provider_or_launches_jobs(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from core.main import app
    from intelligence import research_routes
    monkeypatch.setenv('GEOFATHOM_DATABASE_PATH',str(tmp_path/'db.sqlite'));monkeypatch.setenv('GEOFATHOM_MODEL_ADMIN_TOKEN','offline-test')
    def forbidden(*args):raise AssertionError('Offline mode must not contact a language model')
    monkeypatch.setattr(research_routes,'_provider',forbidden)
    h={'X-GeoFathom-Admin-Token':'offline-test'};area={'type':'Polygon','coordinates':[[[-83,40],[-82.999,40],[-82.999,40.001],[-83,40.001],[-83,40]]]}
    with TestClient(app) as client:
        p=client.post('/projects',json={'name':'Offline'}).json()['id'];url=f'/projects/{p}/research/copilot/intent';body={'mode':'offline','question':'分析流域和河网','context':{'area':area}}
        assert client.post(url,json=body).status_code==403
        response=client.post(url,json=body,headers=h);assert response.status_code==200,response.text
        result=response.json();assert result['task']=='hydrology_research' and result['readiness']['status']=='needs_inputs'
        assert client.get(f'/projects/{p}/jobs').json()['jobs']==[]
        assert result['planner']['model'] is None


def test_many_matches_keep_bounded_clarification_and_complete_candidates():
    result=select('; '.join(q for q,_ in CASES))
    assert result['status']=='clarification' and len(result['clarification'])<=300
    assert len(result['candidate_tasks'])>5
    assert set(result['candidate_tasks'])==set(result['matched_phrases'])
