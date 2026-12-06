"""Source preparation and geographic case admission regressions."""
import json
import pytest
from shapely.geometry import shape
from scripts import research_public_sources as p
from scripts.research_real_campaign import validate_source


def test_fixed_metric_study_area():
    area=p.metric_area(p.OHIO,350)
    assert shape(area).is_valid and shape(area).geom_type=="Polygon"
    assert shape(area).bounds[0]<p.OHIO[0]<shape(area).bounds[2]


def test_source_spec_pins_actual_file(tmp_path):
    path=tmp_path/"data.tif";path.write_bytes(b"test bytes")
    source=p.spec(path,"raster","Verified fixture file")
    validate_source("image",source)
    assert len(source["sha256"])==64 and source["path"]==str(path.resolve())


def test_public_provider_failure_isolated_and_prepared_cases_retained(monkeypatch,tmp_path):
    def partial(client,folder,identity):
        yield p.case("road-case","area",p.metric_area(p.OHIO,20),{})
        raise ValueError("source unavailable")
    def second(client,folder,identity):
        yield p.case("second-case","area",p.metric_area(p.LAND,20),{})
    monkeypatch.setattr(p,"PROVIDERS",{"first":partial,"second":second})
    cases,events=p.prepare(None,tmp_path,{})
    assert [c["name"] for c in cases]==["road-case","second-case"]
    assert [r["status"] for r in events]==["PREPARED","ACQUISITION_BLOCKED","PREPARED"]
    assert len(json.loads((tmp_path/"prepared-manifest.json").read_text())["cases"])==2


def test_missing_vertical_datum_not_assumed():
    from pyproj import CRS
    class Header:
        def parse_crs(self):return CRS.from_epsg(26917)
    with pytest.raises(ValueError,match="vertical datum"):p.cloud_crs(Header())


def test_shared_landcover_legend_does_not_promote_unknown_classes(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    src=tmp_path/"source.tif";out=tmp_path/"mapped.tif"
    with rasterio.open(src,"w",driver="GTiff",height=1,width=4,count=1,dtype="uint8",
                       crs="EPSG:26917",transform=from_origin(500000,4400000,10,10)) as ds:
        ds.write(np.array([[1,2,10,11]],dtype=np.uint8),1)
    p.recode(src,out,{1:1,2:2})
    with rasterio.open(out) as ds:
        values=ds.read(1)
    np.testing.assert_array_equal(values[:,:2],[[1.,2.]])
    assert np.isnan(values[:,2:]).all()


def test_opera_pair_requires_same_burst_and_distinct_dates():
    from scripts.research_public_specialty import choose_opera_pair
    def item(burst,day):
        name=f"OPERA_L2_CSLC-S1_{burst}_{day}T123456Z_20250101T000000Z_S1A_VV_v1.1"
        return {"producer_granule_id":name,"id":name,
                "links":[{"href":"https://cumulus.asf.earthdatacloud.nasa.gov/data/"+name+".h5"}]}
    a=item("T034-071121-IW2","20240711");b=item("T034-071121-IW2","20240723")
    other=item("T035-071121-IW2","20240723")
    with pytest.raises(ValueError,match="No same-burst"):choose_opera_pair([a,other])
    key,pair=choose_opera_pair([a,a,other,b])
    assert key==("T034-071121-IW2","v1.1") and len({r["date"] for r in pair})==2


def test_erddap_grid_validates_date_and_uncertainty_units():
    from scripts.research_public_specialty import csv_grid
    from datetime import date
    raw="time,latitude,longitude,sst,err\nUTC,degrees_north,degrees_east,degree_C,degree_C\n"
    raw+="".join(f"2024-07-15T12:00:00Z,{y},{x},25,0.3\n" for y in (1.125,1.375,1.625) for x in (2.125,2.375,2.625))
    xs,ys,a,when=csv_grid(raw.encode(),("sst","err"),date(2024,7,15))
    assert a.shape==(2,3,3) and a[1,0,0]==.3
    with pytest.raises(ValueError,match="observation day"):csv_grid(raw.encode(),("sst","err"),date(2024,7,16))


def test_public_registry_exact_remaining_targets():
    expected=set("""building_extraction building_reference_validation building_sensitivity
    building_statistics building_terrain distributed_runoff hyperspectral_absorption
    landcover_agreement landcover_classification landcover_transition landscape_metrics
    lidar_canopy lidar_covariance_change lidar_geometry lidar_quality lidar_registration
    lidar_stream_radius lidar_surface_change network_topology raster_forecast raster_kriging
    raster_seasonal_break raster_temporal_inference raster_temporal_persistence raster_trend
    sar_coherence sensor_fusion spatial_select spatial_statistics topology_qa""".split())
    rows=p.public_catalog()
    assert set(rows)==set(p.PROVIDERS)
    assert {tool for tools in rows.values() for tool in tools}==expected
    assert sum(map(len,rows.values()))==30


def test_blocked_source_is_visible_in_coverage():
    from scripts.research_real_campaign import aggregate
    event={"group":"sar","status":"ACQUISITION_BLOCKED","tools":["sar_coherence"],"detail":"Authorization required"}
    report=aggregate([], [event])
    row=next(r for r in report["coverage"] if r["tool"]=="sar_coherence")
    assert row["status"]=="NOT_EXECUTED" and row["source_events"]==[event]
    assert report["verified_tools"]==0 and not report["complete"]


def test_modis_already_scaled_float_not_scaled_twice():
    import numpy as np
    assert p.modis_scale(np.array([.2,.5]),"float32",1.,0.,.0001,.0001)==1.
    assert p.modis_scale(np.array([.2,.5]),"float32",1.,0.,.0001,1.)==1.
    assert p.modis_scale(np.array([2000,5000]),"int16",1.,0.,.0001,.0001)==.0001
    assert p.modis_scale(np.array([2000,5000]),"float32",.0001,0.,.0001,.0001)==.0001
    with pytest.raises(ValueError,match="Unexpected MODIS"):p.modis_scale(np.array([2.5,3.5]),"float32",1.,0.,.0001,.0001)


def test_modis_reciprocal_encoding_and_annual_identity():
    import numpy as np
    assert p.modis_scale(np.array([-3000,2000,5000]),"int16",10000.,0.,.0001,.0001)==.0001
    assert p.modis_scale(np.array([2000,5000]),"int16",10000.,0.,.0001,10000.)==.0001
    with pytest.raises(ValueError,match="reciprocal"):p.modis_scale(np.array([.2,.5]),"float32",10000.,0.,.0001,.0001)
    assert p.annual_product_year({"collection":"io-lulc-annual-v02","id":"17T-2020","properties":{"datetime":"2021-01-01T00:00:00Z"}})==2020
    with pytest.raises(ValueError):p.annual_product_year({"collection":"io-lulc-annual-v02","id":"unknown"})


def test_neon_rgb_weather_mask():
    import numpy as np
    from scripts.research_public_specialty import neon_clear_weather
    rgb=np.array([[[0,255,0],[255,255,0]],[[255,0,0],[0,0,0]]])
    np.testing.assert_array_equal(neon_clear_weather(rgb,(2,2)),[[True,False],[False,False]])
    np.testing.assert_array_equal(neon_clear_weather(np.array([[1,2],[3,0]]),(2,2)),[[True,False],[False,False]])
    with pytest.raises(ValueError,match="shape"):neon_clear_weather(np.zeros((2,2,4)),(2,2))


def test_nasa_redirect_only_explicit_auth_origins_and_no_token_on_cdn():
    import httpx
    from scripts.research_public_specialty import resolve_range
    calls=[]
    urls=["https://datapool.asf.alaska.edu/file.h5","https://cumulus.asf.alaska.edu/file.h5",
          "https://urs.earthdata.nasa.gov/oauth/authorize","https://example.cloudfront.net/file.h5?signature=example"]
    def handler(req):
        calls.append((req.url.host,req.headers.get("authorization")))
        i=urls.index(str(req.url))
        if i<3:return httpx.Response(302,headers={"Location":urls[i+1]})
        return httpx.Response(206,headers={"Content-Range":"bytes 0-0/10"},content=b"x")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        url,headers=resolve_range(client,urls[0],"test-token")
    assert url==urls[-1] and headers=={}
    assert all(v=="Bearer test-token" for _,v in calls[:3]) and calls[-1][1] is None
    from scripts.research_public_specialty import nasa_redirect
    with pytest.raises(ValueError,match="Unapproved"):nasa_redirect("https://urs.earthdata.nasa.gov.example.org/path")


def test_annual_catalog_search_does_not_prefilter_by_representative_time():
    interval="2020-01-01T00:00:00Z/2020-12-31T23:59:59Z"
    bounds=[-83.09,40.10,-83.08,40.11]
    annual=p.catalog_search_parameters("io-lulc-annual-v02",bounds,interval)
    assert annual["collections"]=="io-lulc-annual-v02"
    assert "datetime" not in annual and annual["limit"]==100
    modis=p.catalog_search_parameters("modis-13Q1-061",bounds,interval,"h12v04-2020001")
    assert modis["datetime"]==interval and modis["ids"]=="h12v04-2020001"
    assert modis["limit"]==12
