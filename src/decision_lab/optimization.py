"""Exact separable allocation and a risk-aware mixed-integer program."""
from dataclasses import dataclass
import heapq
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

@dataclass(frozen=True)
class Problem:
    budget: int
    daily_caps: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    shortage: np.ndarray
    excess: np.ndarray
    booking: np.ndarray

    def __post_init__(self):
        # Defensive copies also prevent mutation of a validated feasible set.
        for key in ("daily_caps", "lower", "upper", "shortage", "excess", "booking"):
            a = np.asarray(getattr(self, key), dtype=float).copy()
            if not np.isfinite(a).all() or (a < 0).any():
                raise ValueError(f"invalid {key}")
            a.setflags(write=False)
            object.__setattr__(self, key, a)
        n = self.lower.size
        if self.lower.shape != (n,) or n == 0 or n % 2 or any(getattr(self, k).shape != (n,) for k in ("upper", "shortage", "excess", "booking")):
            raise ValueError("expected two segments per day")
        if self.daily_caps.shape != (n // 2,):
            raise ValueError("invalid daily caps")
        if not np.isfinite(self.budget) or self.budget < 0 or self.budget != int(self.budget):
            raise ValueError("invalid budget")
        if any(not np.equal(a, np.floor(a)).all() for a in (self.lower, self.upper, self.daily_caps)):
            raise ValueError("bounds and capacities must be integral")
        if (self.lower > self.upper).any() or self.lower.sum() > self.budget or (self.lower.reshape(-1, 2).sum(1) > self.daily_caps).any():
            raise ValueError("infeasible lower bounds")
        if (self.shortage + self.excess <= 0).any():
            raise ValueError("require positive shortage + excess penalty")

    @property
    def n(self):
        return len(self.lower)

    def feasible(self, x):
        x = np.asarray(x)
        return (x.shape == (self.n,) and np.isfinite(x).all()
                and np.equal(x, np.round(x)).all() and (x >= self.lower).all()
                and (x <= self.upper).all() and x.sum() <= self.budget
                and (x.reshape(-1, 2).sum(1) <= self.daily_caps).all())


@dataclass(frozen=True)
class Solution:
    allocation: np.ndarray
    objective: float
    status: str
    gap: float
    elapsed_ms: float


def demand_matrix(demand, n):
    d = np.atleast_2d(np.asarray(demand, dtype=float))
    if d.ndim != 2 or d.shape[1] != n or d.shape[0] == 0 or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("invalid demand scenarios")
    return d


def losses(problem: Problem, x, demand):
    d = demand_matrix(demand, problem.n)
    x = np.asarray(x, dtype=float)
    if x.shape != (problem.n,) or not np.isfinite(x).all():
        raise ValueError("invalid allocation")
    return (problem.booking @ x + np.maximum(d-x, 0) @ problem.shortage
            + np.maximum(x-d, 0) @ problem.excess)


def cvar(values, alpha=0.9):
    v = np.sort(np.asarray(values, dtype=float))
    if v.ndim != 1 or len(v) == 0 or not np.isfinite(v).all() or not 0 < alpha < 1:
        raise ValueError("invalid CVaR inputs")
    # Exact empirical upper-tail mean, including fractional mass at the boundary.
    mass = len(v) * (1-alpha)
    k = int(np.floor(mass))
    top = v[-k:].sum() if k else 0.
    remainder = mass - k
    if remainder > 1e-12:
        top += remainder * v[-k-1]
    return float(top / mass)


def solve_expected(problem: Problem, demand) -> Solution:
    """Optimal integral solution via diminishing marginal gains.

    Each separable convex cell generates a nonincreasing sequence of gains.
    The only coupling constraints are disjoint daily caps and one weekly cap.
    Greedy selection from the available largest gains is exact for this
    laminar capacity structure; arbitrary coupling constraints require MILP.
    """
    tic = time.perf_counter()
    d = demand_matrix(demand, problem.n)
    x = problem.lower.astype(int).copy()
    remaining = int(problem.budget - x.sum())
    day_left = problem.daily_caps.astype(int) - x.reshape(-1, 2).sum(1)
    # Precompute all discrete gains in vectorized form; heap merges sequences.
    gains = []
    for i in range(problem.n):
        levels = np.arange(x[i], int(problem.upper[i])+1)
        v = levels[None, :]
        cost_grid = (problem.booking[i]*levels + (problem.shortage[i]*np.maximum(d[:, i,None]-v,0)
                   + problem.excess[i]*np.maximum(v-d[:, i,None],0)).mean(0))
        gains.append(-np.diff(cost_grid))
    heap = []
    for i, g in enumerate(gains):
        if len(g) and day_left[i//2] > 0:
            heapq.heappush(heap, (-g[0], i, 0))
    while remaining > 0 and heap:
        neg, i, k = heapq.heappop(heap)
        if neg >= -1e-10:
            break
        if day_left[i//2] <= 0:
            continue
        x[i] += 1
        remaining -= 1
        day_left[i//2] -= 1
        if k+1 < len(gains[i]) and day_left[i//2] > 0:
            heapq.heappush(heap, (-gains[i][k+1], i, k+1))
    assert problem.feasible(x)
    return Solution(x, float(losses(problem,x,d).mean()), "optimal", 0., (time.perf_counter()-tic)*1000)


def solve_risk(problem: Problem, demand, alpha=0.9, weight=0.35, time_limit=3.0) -> Solution:
    """Minimize mean scenario loss + weight * empirical CVaR with HiGHS MILP."""
    tic = time.perf_counter()
    d = demand_matrix(demand, problem.n)
    if not 0 < alpha < 1 or not np.isfinite(weight) or weight < 0 or not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("invalid risk settings")
    if weight == 0:
        return solve_expected(problem, d)
    s,n = d.shape
    u0, o0, eta = n, n+s*n, n+2*s*n
    z0, nv = eta+1, eta+1+s
    c = np.zeros(nv)
    c[:n] = problem.booking
    c[u0:o0] = np.tile(problem.shortage,s)/s
    c[o0:eta] = np.tile(problem.excess,s)/s
    c[eta] = weight
    c[z0:] = weight/((1-alpha)*s)
    integrality = np.zeros(nv,int); integrality[:n] = 1
    lb = np.zeros(nv); ub = np.full(nv,np.inf)
    lb[:n] = problem.lower; ub[:n] = problem.upper
    nr = 1+n//2+2*s*n+s
    A = lil_matrix((nr,nv)); lo = np.full(nr,-np.inf); hi = np.full(nr,np.inf)
    A[0,:n]=1; hi[0]=problem.budget
    for day in range(n//2):
        A[1+day,2*day:2*day+2]=1; hi[1+day]=problem.daily_caps[day]
    row=1+n//2
    for j in range(s):
        for i in range(n):
            A[row,i]=1; A[row,u0+j*n+i]=1; lo[row]=d[j,i]; row+=1
            A[row,i]=-1; A[row,o0+j*n+i]=1; lo[row]=-d[j,i]; row+=1
        A[row,:n]=problem.booking
        A[row,u0+j*n:u0+(j+1)*n]=problem.shortage
        A[row,o0+j*n:o0+(j+1)*n]=problem.excess
        A[row,eta]=-1; A[row,z0+j]=-1; hi[row]=0; row+=1
    result = milp(c,integrality=integrality,bounds=Bounds(lb,ub),
                  constraints=LinearConstraint(A.tocsc(),lo,hi),
                  options={"time_limit":time_limit,"mip_rel_gap":1e-5})
    if result.x is None or result.status not in (0,1):
        raise RuntimeError(f"risk solver did not produce feasible incumbent: {result.message}")
    x = np.rint(result.x[:n]).astype(int)
    if not problem.feasible(x) or np.max(np.abs(result.x[:n]-x))>1e-5:
        raise RuntimeError("invalid solver incumbent")
    v=losses(problem,x,d)
    gap=getattr(result,"mip_gap",None)
    return Solution(x,float(v.mean()+weight*cvar(v,alpha)),
                    "optimal_within_tolerance" if result.status==0 else "time_limit_feasible",
                    float(gap) if gap is not None else float('nan'),(time.perf_counter()-tic)*1000)
