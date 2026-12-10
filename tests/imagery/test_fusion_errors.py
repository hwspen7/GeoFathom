import numpy as np
import pytest
from imagery.fusion_errors import physical_product,trend
from test_fusion_cube import fixture
from imagery.fusion_cube import build


def test_shared_trend_matches_dense_covariance_with_missing_observations():
    t=np.array([0.,1.,4.,9.,15.]);rng=np.random.default_rng(15)
    y=rng.normal(10,1,(5,1,3));sd=rng.uniform(.1,.4,y.shape)
    f={'offset':np.full(y.shape,.7),'gain':np.broadcast_to(t[:,None,None]*.03,y.shape).copy()}
    y[2,0,1]=np.nan
    r=.3**np.abs(np.subtract.outer(np.arange(5),np.arange(5)))
    result=trend(y,sd,t,r,3,f)
    for c in range(3):
        ok=np.isfinite(y[:,0,c]);s=sd[ok,0,c];u=np.column_stack([v[ok,0,c] for v in f.values()])
        cov=np.diag(s)@r[np.ix_(ok,ok)]@np.diag(s)+u@u.T
        x=np.column_stack((np.ones(ok.sum()),t[ok]));ci=np.linalg.inv(cov)
        uncertainty=np.linalg.inv(x.T@ci@x);beta=uncertainty@x.T@ci@y[ok,0,c]
        assert result[0,0,c]==pytest.approx(beta[1],abs=1e-11)
        assert result[1,0,c]==pytest.approx(np.sqrt(uncertainty[1,1]),rel=1e-11)


def test_common_bias_does_not_fake_independent_gain_in_temporal_precision():
    t=np.arange(6,dtype=float);y=np.broadcast_to((3+.2*t)[:,None,None],(6,1,1));sd=np.full(y.shape,.01)
    base=trend(y,sd,t,np.eye(6),3,{})
    common=trend(y,sd,t,np.eye(6),3,{'common_offset':np.full(y.shape,10.)})
    gain=trend(y,sd,t,np.eye(6),3,{'common_drift':np.broadcast_to((.1*t)[:,None,None],y.shape)})
    assert common[1,0,0]==pytest.approx(base[1,0,0],rel=1e-6)
    assert gain[1,0,0]**2==pytest.approx(base[1,0,0]**2+.1**2,rel=1e-9)


@pytest.mark.parametrize('kind',['ndvi','radar_db_ratio','canopy_height','gls'])
def test_shared_jacobians_match_correlated_monte_carlo(kind):
    rng=np.random.default_rng(9);n=100000;a,b=(.2,.4) if kind in ['ndvi','radar_db_ratio'] else (10.,12.)
    sa,sb,fa,fb=.0001,.0002,.0003,-.0001
    shape=(1,1);constant=lambda x:np.full(shape,x)
    value,noise,factors,total=physical_product(constant(a),constant(b),constant(sa),constant(sb),kind,.2,{'group':constant(fa)},{'group':constant(fb)})
    random=rng.multivariate_normal([0.,0.],[[sa*sa,.2*sa*sb],[.2*sa*sb,sb*sb]],n);shared=rng.normal(size=n)
    aa=a+random[:,0]+fa*shared;bb=b+random[:,1]+fb*shared
    if kind=='ndvi':z=(bb-aa)/(bb+aa)
    elif kind=='radar_db_ratio':z=10*np.log10(bb/aa)
    elif kind=='canopy_height':z=bb-aa
    else:
        va=sa*sa+fa*fa;vb=sb*sb+fb*fb;cov=.2*sa*sb+fa*fb
        wa=(vb-cov)/(va+vb-2*cov);z=wa*aa+(1-wa)*bb
    assert np.std(z)==pytest.approx(total.item(),rel=.015)
    assert total.item()**2==pytest.approx(noise.item()**2+factors['group'].item()**2)


def test_shared_error_cube_preserves_instrument_noise_and_serial_parallel_parity(tmp_path):
    import rasterio
    c=fixture(tmp_path,True)
    c['products']=['canopy_height'];c['pair_correlation']={'canopy_height':0.}
    for i,e in enumerate(c['epochs']):
        e['channels']['dtm']['shared_errors']={'ground_survey':.5}
        e['channels']['dsm']['shared_errors']={'sensor_drift':i*.1}
    a=tmp_path/'a.tif';receipt=build(c,a);c['workers']=2;b=tmp_path/'b.tif';build(c,b)
    assert receipt['shared_error_groups']==['ground_survey','sensor_drift']
    with rasterio.open(a) as x,rasterio.open(b) as y:np.testing.assert_allclose(x.read(),y.read(),equal_nan=True)


def test_huge_common_datum_bias_cannot_destroy_small_trend_precision():
    t=np.array([0.,1.,3.,7.]);values=(4+.02*t).reshape(4,1,1);sd=np.full_like(values,.001)
    from imagery.fusion_cube import temporal_gls
    from imagery.fusion_errors import trend
    expected=temporal_gls(values,sd,t,np.eye(4),3)
    actual=trend(values,sd,t,np.eye(4),3,{'datum':np.full_like(values,1e8)})
    np.testing.assert_allclose(actual,expected,atol=1e-13,rtol=1e-10)
