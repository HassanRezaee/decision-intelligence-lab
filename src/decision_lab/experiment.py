"""Rolling-origin backtest; all policies share the same feasible set per week."""
from pathlib import Path
import json, hashlib, platform, sys
import numpy as np
import pandas as pd
import scipy, sklearn
from .data import load_weekly, SLOTS
from .forecast import rolling_forecasts
from .optimization import Problem, solve_expected, solve_risk, losses, cvar
from .metrics import realized, block_bootstrap

POLICIES = ("historical", "last_week", "ridge_point", "boosting_point", "ridge_quantile", "ridge_stochastic", "ridge_cvar", "oracle")


def make_problem(data, t, factor, cfg):
    # Planning resources are synthetic and determined solely from past weeks.
    profile=data.demand[t-8:t].mean(0)
    return Problem(int(np.floor(profile.sum()*factor)),
                   np.ceil(profile.reshape(7,2).sum(1)*cfg["daily_capacity_factor"]),
                   np.zeros(14),np.ceil(profile*cfg["cell_capacity_factor"]),
                   np.tile(cfg["shortage_cost"],7),np.tile(cfg["excess_cost"],7),np.tile(cfg["booking_cost"],7))


def summarize(weekly, forecast):
    rows=[]
    for (factor,policy),g in weekly.groupby(["capacity_factor","policy"],sort=False):
        rows.append(dict(capacity_factor=float(factor),policy=policy,n_weeks=len(g),
            mean_cost=g.cost.mean(),mean_regret=g.regret.mean(),tail_cost=cvar(g.cost.to_numpy(),0.9),
            service=g.served.sum()/g.demand.sum(),casual_service=g.casual_served.sum()/g.casual_demand.sum(),
            registered_service=g.registered_served.sum()/g.registered_demand.sum(),
            mean_booking_cost=g.booking_cost.mean(),mean_shortage_cost=g.shortage_cost.mean(),
            mean_excess_cost=g.excess_cost.mean(),mean_allocated=g.allocated.mean(),
            mean_unused_budget=(g.budget-g.allocated).mean(),median_solver_ms=g.solver_ms.median(),
            max_solver_gap=g.solver_gap.max(),time_limit_count=int((g.solver_status=="time_limit_feasible").sum())))
    fs=[]
    for model,g in forecast.groupby("model",sort=False):
        err=g.prediction-g.actual
        fs.append(dict(model=model,mae=float(err.abs().mean()),rmse=float(np.sqrt((err**2).mean())),bias=float(err.mean())))
    return pd.DataFrame(rows),pd.DataFrame(fs)


def run(cfg, out: Path, root: Path=Path('.')):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    data_path=root/cfg["data"]; data=load_weekly(data_path,cfg["unit_rentals"])
    stop=cfg["test_stop"]
    if not cfg["forecast_start"]+cfg["residual_window"]<=cfg["test_start"]<stop<=len(data.dates):
        raise ValueError("test must have a full calibration history")
    wrows=[]; arows=[]; frows=[]; srows=[]
    for rec in rolling_forecasts(data,cfg["forecast_start"],stop,cfg["residual_window"]):
        t=rec.origin
        if t<cfg["test_start"]: continue
        actual=data.demand[t]; date=data.dates[t].date().isoformat()
        for model,point in rec.points.items():
            for i in range(14):
                frows.append(dict(week=date,origin=t,slot=SLOTS[i],model=model,prediction=point[i],actual=actual[i]))
        for j,(s,origin) in enumerate(zip(rec.scenarios,rec.scenario_origins)):
            for i in range(14):
                srows.append(dict(week=date,origin=t,residual_origin=origin,scenario=j,slot=SLOTS[i],demand=s[i]))
        for factor in cfg["capacity_factors"]:
            problem=make_problem(data,t,factor,cfg)
            oracle=solve_expected(problem,actual)
            # Independent marginal quantiles; joint scenarios retained for stochastic/CVaR.
            tau=np.clip((problem.shortage-problem.booking)/(problem.shortage+problem.excess),0.,1.)
            quantile=np.array([np.quantile(rec.scenarios[:,i],tau[i]) for i in range(14)])
            plans={"historical":solve_expected(problem,rec.points["trailing_mean"]),
                   "last_week":solve_expected(problem,rec.points["last_week"]),
                   "ridge_point":solve_expected(problem,rec.points["ridge"]),
                   "boosting_point":solve_expected(problem,rec.points["boosting"]),
                   "ridge_quantile":solve_expected(problem,quantile),
                   "ridge_stochastic":solve_expected(problem,rec.scenarios),
                   "ridge_cvar":solve_risk(problem,rec.scenarios,cfg["risk_alpha"],cfg["risk_weight"],cfg["risk_time_limit"]),
                   "oracle":oracle}
            oc=float(losses(problem,oracle.allocation,actual)[0])
            for policy,sol in plans.items():
                x=sol.allocation
                row=dict(week=date,origin=t,capacity_factor=factor,policy=policy,budget=problem.budget,
                         solver_status=sol.status,solver_gap=sol.gap,solver_ms=sol.elapsed_ms,planning_objective=sol.objective,
                         oracle_cost=oc,**realized(problem,x,actual,oc))
                wrows.append(row)
                for i in range(14):
                    arows.append(dict(week=date,origin=t,capacity_factor=factor,policy=policy,slot=SLOTS[i],
                                      allocated=int(x[i]),actual=actual[i],lower=int(problem.lower[i]),upper=int(problem.upper[i]),
                                      day_cap=int(problem.daily_caps[i//2]),budget=problem.budget,shortage_cost=problem.shortage[i],
                                      excess_cost=problem.excess[i],booking_cost=problem.booking[i]))
        print(f"week {t:03d} {date}: {len(rec.scenarios)} scenarios, {len(cfg['capacity_factors'])} capacities",flush=True)
    w=pd.DataFrame(wrows); f=pd.DataFrame(frows); a=pd.DataFrame(arows); s=pd.DataFrame(srows)
    for name,frame in [("weekly",w),("forecasts",f),("allocations",a),("scenarios",s)]: frame.to_csv(out/f"{name}.csv",index=False)
    summary,fs=summarize(w,f)
    summary.to_csv(out/"summary.csv",index=False); fs.to_csv(out/"forecast_metrics.csv",index=False)
    base=w[np.isclose(w.capacity_factor,1.)].pivot(index="week",columns="policy",values="cost")
    boot={p:block_bootstrap((base[p]-base["ridge_point"]).to_numpy(),block=min(4,len(base))) for p in base if p not in ("ridge_point","oracle")} if len(base) else {}
    meta={"config":cfg,"dataset_sha256":hashlib.sha256(data_path.read_bytes()).hexdigest(),"complete_weeks":len(data.dates),
          "test_weeks":int(w.week.nunique()),"first_test_week":str(w.week.min()),"last_test_week":str(w.week.max()),
          "policy_evaluations":len(w),"allocation_rows":len(a),"forecast_rows":len(f),"scenario_rows":len(s),
          "environment":{"python":sys.version.split()[0],"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"pandas":pd.__version__},
          "paired_cost_delta_vs_ridge_point":boot}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    return meta
