from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from decision_lab.data import load_weekly
from decision_lab.forecast import features,training_rows,predict_all,rolling_forecasts
from decision_lab.experiment import make_problem
import json

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def data(): return load_weekly(ROOT/'data/bike_daily.csv')


def test_data_contract(data):
    assert data.counts.shape==(104,7,2)
    assert str(data.dates[0].date())=='2011-01-03'
    assert str(data.dates[-1].date())=='2012-12-24'
    assert data.demand.shape==(104,14)
    df=pd.read_csv(ROOT/'data/bike_daily.csv')
    assert len(df)==731 and df.casual.sum()==620017 and df.registered.sum()==2672662


@pytest.mark.parametrize('mutate',['gap','duplicate','negative','fraction','holiday','empty'])
def test_data_rejects_invalid(tmp_path,mutate):
    df=pd.read_csv(ROOT/'data/bike_daily.csv').iloc[:21].copy()
    if mutate=='gap':df=df.drop(4)
    elif mutate=='duplicate':df.loc[4,'date']=df.loc[3,'date']
    elif mutate=='negative':df.loc[4,'casual']=-1
    elif mutate=='fraction':df['casual']=df.casual.astype(float);df.loc[4,'casual']=.5
    elif mutate=='holiday':df.loc[4,'holiday']=3
    else:df=df.iloc[:0]
    p=tmp_path/'bad.csv';df.to_csv(p,index=False)
    with pytest.raises(ValueError): load_weekly(p)


def test_mutating_current_and_future_demand_cannot_change_forecast(data):
    t=78; counts=data.counts.copy();counts[t:]=999999
    mutated=replace(data,counts=counts)
    np.testing.assert_array_equal(features(data,t),features(mutated,t))
    for a,b in zip(training_rows(data,t),training_rows(mutated,t)):
        np.testing.assert_array_equal(a,b)
    for k,v in predict_all(data,t).items():
        np.testing.assert_allclose(v,predict_all(mutated,t)[k],rtol=0,atol=0)
    cfg=json.loads((ROOT/'configs/reference.json').read_text())
    p,q=make_problem(data,t,1.,cfg),make_problem(mutated,t,1.,cfg)
    assert p.budget==q.budget
    np.testing.assert_array_equal(p.upper,q.upper)
    np.testing.assert_array_equal(p.daily_caps,q.daily_caps)


def test_residual_provenance_and_no_same_week_leak(data):
    t=25; counts=data.counts.copy();counts[t:]+=10000
    mutated=replace(data,counts=counts)
    r=list(rolling_forecasts(data,20,26,4))[-1]
    q=list(rolling_forecasts(mutated,20,26,4))[-1]
    assert r.origin==t and r.scenario_origins==(21,22,23,24)
    np.testing.assert_array_equal(r.scenarios,q.scenarios)
    assert r.scenarios.shape==(4,14) and np.all(r.scenarios>=0)


def test_rolling_rows_are_aligned(data):
    X,y=training_rows(data,20)
    assert X.shape==(12*14,26)
    np.testing.assert_array_equal(y[:14],data.demand[8])
    np.testing.assert_array_equal(y[-14:],data.demand[19])
    with pytest.raises(ValueError):features(data,7)
    with pytest.raises(ValueError):training_rows(data,8)
    with pytest.raises(ValueError):list(rolling_forecasts(data,1,20))
