"""Analytic precision references for stored relief and dated physical fusion."""
from fractions import Fraction
import numpy as np
import pytest


def test_float32_terrain_stencil_preserves_stored_relief():
    from terrain.professional import derivatives
    r,c=np.indices((9,9));z=(8000+.013*c+.007*r).astype(np.float32)
    got=derivatives(z,np.ones(z.shape,bool),.5,2.)
    expected=[];actual=[]
    for row in range(1,8):
        for col in range(1,8):
            p=[[Fraction(float(v)) for v in line] for line in z[row-1:row+2,col-1:col+2]]
            east=sum((p[k][2]-p[k][0])*w for k,w in enumerate((1,2,1)))/4
            tpi=-sum(p[i][j]-p[1][1] for i in range(3) for j in range(3))/8
            expected.extend([float(east),float(tpi)])
            actual.extend([got['east'][row,col],got['tpi'][row,col]])
    np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)


@pytest.mark.parametrize('shared',[False,True])
def test_observed_dates_control_short_valid_trend(shared):
    from imagery.fusion_errors import trend
    t=np.array([0.,10000.,10000.00001,10000.00002])
    y=(5+.2*(t-t[1])).reshape(4,1,1);y[0]=np.nan;sd=np.full_like(y,.001)
    factors={'offset':np.full_like(y,.1)} if shared else {}
    got=trend(y,sd,t,np.eye(4),3,factors)
    x=t[1:]-t[1:].mean();expected_sd=.001/np.sqrt(x@x)
    assert got[0,0,0]==pytest.approx(.2,abs=1e-9)
    assert got[1,0,0]==pytest.approx(expected_sd,rel=1e-9)


def test_large_common_datum_keeps_gls_value_and_uncertainty():
    from imagery.fusion_errors import physical_product
    a=np.array([[10.]]);b=np.array([[12.]]);sa=np.array([[.01]]);sb=np.array([[.02]])
    common=np.array([[1e8]])
    value,noise,factors,total=physical_product(a,b,sa,sb,'gls',0.,{'datum':common},{'datum':common})
    assert value.item()==pytest.approx(10.4,abs=1e-12)
    assert noise.item()==pytest.approx(np.sqrt(.00008),rel=1e-12)
    assert factors['datum'].item()==1e8
    assert total.item()==pytest.approx(1e8)


def test_terrain_summary_fallback_matches_stored_stencil(monkeypatch):
    from terrain import engine
    from terrain.professional import derivatives
    monkeypatch.setattr(engine,'_native',lambda:None)
    r,c=np.indices((9,9));z=(8000+.013*c+.007*r).astype(np.float32);valid=np.ones(z.shape,bool)
    result=engine._native_slope(z,valid,.5,2.)
    expected=derivatives(z.astype(float),valid,.5,2.)['slope_map'][1:-1,1:-1]
    assert result['mean_slope_deg']==pytest.approx(expected.mean(),abs=1e-12)
    assert result['maximum_slope_deg']==pytest.approx(expected.max(),abs=1e-12)
