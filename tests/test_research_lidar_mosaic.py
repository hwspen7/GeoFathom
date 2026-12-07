"""Independent native point-cloud union and survey-identity oracles."""
import pytest
from imagery.research_lidar_mosaic import candidates,manifest,crop_tiles

def tile(uid,bounds,*,year=2020,project="survey"):
    return {"bbox":bounds,"manifest":{"id":uid,"item":uid,"collection":"3dep-lidar-copc",
      "href":f"https://usgslidareuwest.blob.core.windows.net/usgs-3dep-copc/{project}/copc/{uid}.copc.laz",
      "start_datetime":f"{year}-01-01T00:00:00Z","end_datetime":f"{year}-12-31T23:59:59Z"}}

def test_same_survey_partial_union_and_incompatible_date():
    bbox=[-84,39,-83,40]
    a=tile("a",[-84,39,-83.5,40]);b=tile("b",[-83.5,39,-83,40])
    rows,coverage=candidates(bbox,[a,b])
    assert len(rows)==1 and rows[0]==manifest(bbox,[b,a])
    assert coverage[0]["catalog_covers_aoi"]
    assert not candidates(bbox,[a,tile("b",b["bbox"],year=2021)])[0]
    assert not candidates(bbox,[a,tile("b",b["bbox"],project="other")])[0]
    with pytest.raises(ValueError,match="same verified survey"):
        manifest(bbox,[a,tile("b",b["bbox"],project="other")])
    assert not candidates(bbox,[a,tile("gap",[-83.4,39,-83,40])])[0]

def write_tile(path,left,*,shift=0,vertical=5703):
    import laspy
    import numpy as np
    from pyproj import CRS
    h=laspy.LasHeader(point_format=6,version="1.4")
    h.scales=[.01,.01,.01];h.offsets=[left+shift,4400000,0]
    h.add_crs(CRS.from_user_input(f"EPSG:26917+{vertical}"))
    cloud=laspy.LasData(h)
    x,y=np.meshgrid(np.arange(left,left+11),np.arange(4400000,4400011))
    x=x.ravel();y=y.ravel();z=100+(x-500000)*.1
    cloud.x=x;cloud.y=y;cloud.z=z
    cloud.gps_time=1000000+(x-500000)*100+(y-4400000)
    cloud.classification=np.where((y-4400000)%2==0,2,1)
    cloud.return_number=np.ones(len(x),np.uint8)
    cloud.number_of_returns=np.ones(len(x),np.uint8)
    cloud.write(path);return path

def area():
    from rasterio.warp import transform_geom
    from shapely.geometry import box,mapping
    return transform_geom("EPSG:26917","EPSG:4326",mapping(box(500000.1,4400000.1,500019.9,4400009.9)))

def test_exact_native_multi_tile_crop_deduplicates_cross_tile_returns(tmp_path):
    import laspy
    import numpy as np
    a=write_tile(tmp_path/"a.las",500000);b=write_tile(tmp_path/"b.las",500010)
    main,ground,epsg,datum,count,g,receipt=crop_tiles([a,b],area(),tmp_path,True)
    assert epsg==26917 and "NAVD88" in datum
    assert count==19*9 and g==19*4
    assert receipt["cross_tile_exact_duplicates"]==9
    result=laspy.read(main)
    assert len(result.points)==count and len(laspy.read(ground).points)==g
    assert np.unique(np.asarray(result.gps_time)).size==count
    assert receipt["input_aoi_returns"]==count+9

def test_multi_tile_crop_rejects_fractional_coordinate_lattice(tmp_path):
    a=write_tile(tmp_path/"a.las",500000);b=write_tile(tmp_path/"b.las",500010,shift=.005)
    with pytest.raises(ValueError,match="exact coordinate lattice"):
        crop_tiles([a,b],area(),tmp_path,True)
    assert not (tmp_path/"returns.las").exists()
