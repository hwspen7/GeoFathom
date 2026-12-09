from datetime import date
import pytest
from imagery import regional_lidar_sources as r

START=date(2013,1,1);END=date(2013,12,31)
URL="https://lidarportal.dnr.wa.gov/"
META=b"<metadata><idinfo><timeperd><timeinfo><rngdates><begdate>20130326</begdate><enddate>20130416</enddate></rngdates></timeinfo><current>ground condition</current></timeperd></idinfo></metadata>"

def test_registry_admits_only_attested_hashed_vendor_files(tmp_path,monkeypatch):
    metadata=tmp_path/"meta.xml";metadata.write_bytes(META)
    tile=tmp_path/"original.laz";tile.write_bytes(b"original native bytes")
    header={"points":100,"bbox":[-85.,38.,-83.,40.],"crs_wkt":"verified-wkt",
            "horizontal_epsg":26917,"vertical_crs":"NAVD88"}
    monkeypatch.setattr(r,"native_header",lambda *args,**kwargs:header)
    archive=tmp_path/"registry"
    with pytest.raises(ValueError,match="confirmation"):
        r.register(metadata,[tile],URL,archive=archive)
    doc=r.register(metadata,[tile],URL,confirm=True,archive=archive)
    bbox=[-84.,39.,-83.9,39.1]
    assert r.discover(bbox,START,END,archive=archive)==[doc]
    assert not r.discover(bbox,date(2020,1,1),date(2020,12,31),archive=archive)
    assert not r.discover([-90.,39.,-89.,40.],START,END,archive=archive)
    folder=tmp_path/"work";folder.mkdir()
    paths,receipt=r.acquire(doc,bbox,START,END,folder,archive=archive)
    assert paths[0].read_bytes()==tile.read_bytes()
    assert receipt["source_association"]=="explicit_operator_attestation" and not receipt["research_approval"]
    (archive/doc["id"]/"tile-0.laz").write_bytes(b"tampered")
    other=tmp_path/"other";other.mkdir()
    with pytest.raises(ValueError):r.acquire(doc,bbox,START,END,other,archive=archive)

def test_regional_registry_rejects_unregistered_origin_and_publication_time(tmp_path):
    metadata=tmp_path/"meta.xml";metadata.write_bytes(META.replace(b"ground condition",b"publication date"))
    tile=tmp_path/"source.laz";tile.write_bytes(b"data")
    with pytest.raises(ValueError,match="official portal"):
        r.register(metadata,[tile],"https://example.invalid",confirm=True,archive=tmp_path/"archive")
    with pytest.raises(ValueError,match="ground observation"):
        r.register(metadata,[tile],URL,confirm=True,archive=tmp_path/"archive")


def test_pslc_probe_resolves_actual_links_and_never_guesses_tile_urls(monkeypatch):
    from scripts import probe_regional_lidar_catalog as p
    base="https://"+p.HOST+"/lidardata/restricted/nonpslc/example/"
    project=base+"project.html";directory=base+"las/";index=base+"LAS_index.zip"
    data={project:b'<a href="las/">LAS files</a><a href="LAS_index.zip">Index</a><a href="https://evil.invalid/tiles.zip">Other</a>',
          directory:b'<a href="q123.laz">tile</a>',index:b"index"}
    def get(session,url,limit):return data[url]
    def rows(raw,folder,bbox,available):
        assert available=={"q123":directory+"q123.laz"}
        assert raw==b"index"
        return [{"url":available["q123"],"bbox":bbox,"covers_aoi_bbox":True}],True
    monkeypatch.setattr(p,"get",get);monkeypatch.setattr(p,"index_rows",rows)
    result=p.probe(None,project,[-84.,39.,-83.9,39.1])
    assert result["covers_aoi_bbox"] and result["native_tile_count"]==1
    assert result["selected_tiles"][0]["url"]==directory+"q123.laz"
    assert not result["execution_authorized"]
    assert all("evil" not in row["url"] for row in result["published_links"])
