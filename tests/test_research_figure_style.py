"""Publication style regressions; numeric fixtures are not geographic accuracy."""
import io

import numpy as np
import pytest

from intelligence import research_figure_style as style


def test_slope_classes_partition_native_population():
    values=np.array([0.,1.9,2.,4.9,5.,10.,15.,25.,45.,90.])
    result=style.slope_classes(values)
    assert result["counts"]==[2,2,1,1,1,1,2]
    assert sum(result["percent"])==pytest.approx(100.)
    with pytest.raises(ValueError):style.slope_classes([-1,2])


def test_distribution_preserves_counts_and_moments():
    from matplotlib.figure import Figure
    from intelligence.research_figure_renderers import stable_histogram
    data=np.array([0.,1.,2.,3.,5.,8.])
    n,e=stable_histogram(data,5)
    fig=Figure();ax=fig.add_subplot()
    receipt=style.distribution(ax,data,n,e,"degrees",label="Slope",slope=True)
    assert receipt["summary"]["count"]==6
    assert receipt["summary"]["mean"]==pytest.approx(data.mean())
    assert receipt["summary"]["population_sd"]==pytest.approx(data.std())
    assert receipt["summary"]["quantiles"]["median"]==pytest.approx(np.median(data))
    assert receipt["cumulative_percent"][-1]==100
    assert np.all(np.diff(receipt["cumulative_percent"])>=0)


def test_map_decorations_preserve_extent_and_units():
    from matplotlib.figure import Figure
    fig=Figure();ax=fig.add_subplot()
    ax.set(xlim=(320000,322000),ylim=(4432000,4434000))
    original=(ax.get_xlim(),ax.get_ylim())
    data=style.map_context(ax,"EPSG:32617",grid={"affine":[30,0,320000,0,-30,4434000]})
    assert data["native_cell_size"]==[30,30]
    assert data["north"]=="grid_north"
    assert 0<data["scale_bar_m"]<=460
    assert (ax.get_xlim(),ax.get_ylim())==original
    geo=Figure().add_subplot();geo.set(xlim=(-83.2,-83),ylim=(40,40.2))
    assert style.map_context(geo,"EPSG:4326")["scale_bar_m"] is None


def test_artifact_gate_rejects_blank_and_corrupt_files():
    from PIL import Image
    from matplotlib.figure import Figure
    from intelligence.research_figures import _save
    png=io.BytesIO();Image.new("RGB",(1800,1000),"white").save(png,format="PNG")
    with pytest.raises(ValueError):style.validate_artifacts(png.getvalue(),b"<svg/>")
    fig=Figure(figsize=(8,5));ax=fig.add_subplot();ax.plot([1,2,3],[3,1,4]);ax.set_title("Verified fixture")
    png_bytes,svg_bytes=_save(fig,240)
    quality=style.validate_artifacts(png_bytes,svg_bytes)
    assert quality["profile"]==style.PROFILE and quality["png_pixels"]==[1920,1200]
    with pytest.raises(Exception):style.validate_artifacts(png_bytes,b"not svg")
