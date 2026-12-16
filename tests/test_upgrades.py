"""Regression cases for the December data and model changes."""
import json
import numpy as np
import pandas as pd
import pytest
from pravah.data.rail_history import parse, load, YEARS
from pravah.data.road_network import adjacency
from pravah.data.siding_review import enrich
from pravah.experiments import preregistered as issued
from pravah.experiments.rail_district_test import training_flows
from pravah.experiments.rail_history import reconstruct
from pravah.experiments.scenario_wdfc import diverted, sample, base
from pravah.models.seasonal import predict
from pravah.planner import coefficients
from pravah import refresh
from pravah.paths import RAW

# Tests that read the public raw snapshot (not in the repository; see data/MANIFEST.csv)
needs_raw = pytest.mark.skipif(not (RAW / "dgcis_rail_river_air").exists(),
                               reason="needs ../data/raw (run scripts/fetch_data.py)")


@pytest.mark.parametrize('den', [0.,1e-10])
def test_sparse_previous_year(den):
    x = np.ones((15,2))
    x[:3,0] = den
    x[-3:,1] = 2
    x[3:6,0] = [.0638,.7,.9]
    for h in (1,2,3):
        y, flags = predict(x,h)
        np.testing.assert_allclose(y,[x[2+h,0],2])
        assert flags.tolist()==[True,False]
        assert predict(x,h,pooled_weight=.25)[0][0] == y[0]


def test_missing_values_are_not_zeros():
    x = np.ones((15,3))
    x[-1,0] = np.nan
    with pytest.raises(ValueError,match='Incomplete'):
        predict(x)


def test_forecast_is_create_only_and_tamper_evident(tmp_path,monkeypatch):
    monkeypatch.setattr(issued,'DIR',tmp_path)
    months = pd.period_range("2024-01",periods=15,freq="M")
    idx = pd.MultiIndex.from_product([months,["A","B"]])
    panel = pd.DataFrame(1.,index=idx,columns=list(issued.COLS))
    monkeypatch.setattr(issued,'panel',lambda: panel)
    issued.issue()
    with pytest.raises(FileExistsError):
        issued.issue()
    f, = tmp_path.glob('ewb*.json')
    record=json.loads(f.read_text())
    record['body']['unit']='wrong'
    f.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='edited'):
        issued.score()


def test_two_endpoints_excluded():
    tr = np.array([True,False,True])
    x = np.ones((2,3,3))
    before = training_flows(x,tr)
    x[:,1,:] *= 1e7
    x[:,:,1] *= 1e5
    np.testing.assert_array_equal(before, training_flows(x,tr))
    assert before.sum()==8


def test_parallel_routes_are_alternatives():
    edges = pd.DataFrame(dict(u=[0,1,0],v=[1,0,1],km=[5,3,7]))
    graph = adjacency([0,1],edges,'km')
    assert graph[0,1]==graph[1,0]==3


def test_column_numbers_are_not_cargo():
    sheet = pd.DataFrame([['From State','Chapter','Desc','GOA'],['To State',None,None,None],
                          [None,1,2,3],['ASSAM',27,'Coal',17],['Grand Total',None,None,17]])
    assert parse(sheet,'V').tonnes.tolist()==[17.]


@needs_raw
@pytest.mark.parametrize("fy", YEARS)
def test_independent_pair_totals(fy):
    table, meta = load(fy)
    assert meta['max_pair_gap_t'] < .01
    assert meta['pairs']>500 and table.tonnes.sum()>1e9


def test_reconstruction_conserves_all_margins():
    x=np.zeros((3,3,2))
    x[0,1,:]=[1,3]
    x[1,2,:]=[5,1]
    x[2,0,:]=[3,2]
    old=x.copy()
    old[1,2]=0
    _,result,_=reconstruct(old,x.sum(2),x.sum(1),x.sum(0))
    for axis in range(3):
        np.testing.assert_allclose(result.sum(axis),x.sum(axis),atol=1e-6)
    assert result[1,2].sum()>0


def test_do_not_override_known_siding():
    raw = pd.DataFrame([dict(code="AB",name="Steel",state="GOA",district="North Goa|Goa",state_conflict=False)])
    entries = pd.DataFrame([dict(code="AB",check="Steel",state="GOA",district="South Goa|Goa",evidence="plant",source="https://example.com")])
    with pytest.raises(ValueError,match="Conflicting district"):
        enrich(raw,entries,{"South Goa|Goa"})


@needs_raw
def test_scenario_and_planner_are_consistent():
    pairs=base()
    road,rail,_,eta,*_=sample(pairs)
    assert len(pairs)==20 and pairs.rail_t.sum()==pytest.approx(69665648.6)
    assert not diverted(road,rail,0,eta).any()
    assert not diverted(road,rail,.15,eta,eligible=0).any()
    shift=diverted(road,rail,.15,eta,eligible=.5,capacity_mt=2.)
    assert np.all(shift>=0) and np.all(shift<=road*.5)
    assert shift.sum(1).max()<=2e6+1e-6
    np.testing.assert_allclose(road-shift+rail+shift,road+rail)
    series = coefficients(pairs)
    assert len(series)==21
    curve = np.array(series[0]['curve'])
    assert np.all(np.diff(curve,axis=0)>=0)
    np.testing.assert_allclose(np.minimum(curve[15]*.5,2),
                               np.percentile(shift.sum(1)/1e6,[5,50,95],method='nearest'))
    with pytest.raises(ValueError):
        diverted(road,rail,1.,eta)


def test_month_end_cutoff_and_gap_status(tmp_path,monkeypatch):
    import datetime as dt
    monkeypatch.setattr(refresh,'TODAY',dt.date(2026,11,30))
    src = refresh.Source('test','monthly',0,lambda:None,'')
    assert refresh.expected_latest(src)==dt.date(2026,11,30)
    monkeypatch.setattr(refresh,'RAW',tmp_path)
    monkeypatch.setattr(refresh,'OUTPUTS',tmp_path)
    monkeypatch.setattr(refresh,'SOURCES',[refresh.SOURCES[0]])
    d=tmp_path/'cea_coal_daily'
    d.mkdir()
    for day in ('26','28'):
        (d/f'dailyCoal1-2026-11-{day}.pdf').touch()
    refresh.status()
    assert json.loads((tmp_path/'freshness.json').read_text())['sources'][0]['missing_dates']==['2026-11-27']
