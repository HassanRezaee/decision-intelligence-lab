"""Operational metrics and paired uncertainty estimates."""
import numpy as np
from .optimization import Problem, losses, cvar


def realized(problem: Problem, x, demand, oracle_cost):
    if not problem.feasible(x):
        raise ValueError("infeasible allocation")
    d=np.asarray(demand,float)
    if d.shape != (problem.n,) or not np.isfinite(d).all() or (d<0).any():
        raise ValueError("invalid realized demand")
    x=np.asarray(x)
    short=np.maximum(d-x,0); excess=np.maximum(x-d,0)
    cost=float(losses(problem,x,d)[0]); regret=cost-oracle_cost
    if regret < -1e-7:
        raise ValueError("decision beats exact oracle")
    return {"cost":cost,"regret":max(0.,regret),"demand":float(d.sum()),
            "served":float(np.minimum(d,x).sum()),"shortage":float(short.sum()),
            "excess":float(excess.sum()),"allocated":int(x.sum()),
            "booking_cost":float(problem.booking@x),"shortage_cost":float(problem.shortage@short),
            "excess_cost":float(problem.excess@excess),
            "casual_served":float(np.minimum(d[::2],x[::2]).sum()),
            "casual_demand":float(d[::2].sum()),
            "registered_served":float(np.minimum(d[1::2],x[1::2]).sum()),
            "registered_demand":float(d[1::2].sum())}


def block_bootstrap(diff, block=4, replicates=3000, seed=2026):
    """Circular moving-block bootstrap of paired week-level differences."""
    d=np.asarray(diff,float)
    if d.ndim!=1 or not np.isfinite(d).all() or not 1<=block<=len(d) or replicates<1:
        raise ValueError("invalid bootstrap settings")
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,len(d),(replicates,int(np.ceil(len(d)/block))))
    ix=((starts[:,:,None]+np.arange(block))%len(d)).reshape(replicates,-1)[:,:len(d)]
    q=np.quantile(d[ix].mean(1),[.025,.975])
    return {"difference":float(d.mean()),"ci_low":float(q[0]),"ci_high":float(q[1]),
            "block_weeks":block,"n_weeks":len(d),"replicates":replicates}
