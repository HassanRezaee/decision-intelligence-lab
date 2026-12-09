#!/usr/bin/env python3
"""Independently recompute costs, constraints, metrics and scenario chronology from CSVs."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def verify(out: Path,root: Path):
    meta=json.loads((out/'metadata.json').read_text());cfg=meta['config']
    assert hashlib.sha256((root/cfg['data']).read_bytes()).hexdigest()==meta['dataset_sha256']
    a=pd.read_csv(out/'allocations.csv'); w=pd.read_csv(out/'weekly.csv'); f=pd.read_csv(out/'forecasts.csv');s=pd.read_csv(out/'scenarios.csv');summary=pd.read_csv(out/'summary.csv');fm=pd.read_csv(out/'forecast_metrics.csv')
    keys=['week','origin','capacity_factor','policy']
    assert len(a)==meta['allocation_rows'] and len(w)==meta['policy_evaluations'] and len(f)==meta['forecast_rows'] and len(s)==meta['scenario_rows']
    assert not a.duplicated(keys+['slot']).any() and not w.duplicated(keys).any()
    assert (s.residual_origin<s.origin).all() and (s.demand>=0).all()
    assert (s.groupby(['origin','scenario']).size()==14).all()
    assert (s.groupby('origin').residual_origin.nunique()==cfg['residual_window']).all()
    assert (a.allocated.between(a.lower,a.upper)).all() and (a.allocated==np.floor(a.allocated)).all()
    a['day']=a.slot.str.split('-').str[0]
    assert (a.groupby(keys+['day']).allocated.sum()<=a.groupby(keys+['day']).day_cap.first()).all()
    g=a.groupby(keys)
    assert (g.allocated.sum()<=g.budget.first()).all() and (g.size()==14).all()
    a['calc_booking']=a.allocated*a.booking_cost
    a['calc_short']=np.maximum(a.actual-a.allocated,0)*a.shortage_cost
    a['calc_excess']=np.maximum(a.allocated-a.actual,0)*a.excess_cost
    a['calc_served']=np.minimum(a.actual,a.allocated)
    a['calc_cost']=a.calc_booking+a.calc_short+a.calc_excess
    check=a.groupby(keys)[['calc_cost','calc_served','calc_booking','calc_short','calc_excess']].sum().reset_index().merge(w,on=keys,validate='one_to_one')
    for col,original in [('calc_cost','cost'),('calc_served','served'),('calc_booking','booking_cost'),('calc_short','shortage_cost'),('calc_excess','excess_cost')]:np.testing.assert_allclose(check[col],check[original],atol=1e-7,rtol=0)
    oracle=w[w.policy=='oracle'][keys[:-1]+['cost']].rename(columns={'cost':'oracle_check'})
    j=w.merge(oracle,on=keys[:-1],validate='many_to_one')
    np.testing.assert_allclose(j.regret,j.cost-j.oracle_check,atol=1e-7,rtol=0)
    assert (j.regret>=0).all()
    # Verify actual observations against raw daily counts, not just against other report files.
    raw=pd.read_csv(root/cfg['data'],parse_dates=['date']).set_index('date')
    day_ix={k:i for i,k in enumerate(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])}
    for r in f.itertuples(index=False):
        day,segment=r.slot.split('-');v=raw.loc[pd.Timestamp(r.week)+pd.Timedelta(days=day_ix[day]),segment]/cfg['unit_rentals']
        assert abs(v-r.actual)<1e-10
    refs=f.groupby(['week','origin','slot']).actual.first().reset_index()
    check_actual=a.merge(refs,on=['week','origin','slot'],suffixes=('','_source'),validate='many_to_one')
    np.testing.assert_allclose(check_actual.actual,check_actual.actual_source,atol=1e-10,rtol=0)
    for r in fm.itertuples(index=False):
        g=f[f.model==r.model];err=g.prediction-g.actual
        np.testing.assert_allclose([r.mae,r.rmse,r.bias],[err.abs().mean(),np.sqrt((err**2).mean()),err.mean()],atol=1e-9,rtol=0)
    for r in summary.itertuples(index=False):
        q=w[(w.capacity_factor==r.capacity_factor)&(w.policy==r.policy)]
        np.testing.assert_allclose([r.mean_cost,r.mean_regret,r.service],[q.cost.mean(),q.regret.mean(),q.served.sum()/q.demand.sum()],atol=1e-9,rtol=0)
    print(f'PASS: {len(w)} decisions, {len(a)} allocation cells, {len(f)} forecasts and {len(s)} scenario rows validated.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('reports/reference'));p.add_argument('--root',type=Path,default=Path('.'));a=p.parse_args();verify(a.out,a.root)
