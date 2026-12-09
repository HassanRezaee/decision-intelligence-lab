import itertools
import numpy as np
import pytest
from decision_lab.optimization import Problem, solve_expected, solve_risk, losses, cvar
from decision_lab.metrics import realized, block_bootstrap


def sample_problem(budget=5):
    return Problem(budget,[3,4],[0,1,0,0],[3,3,2,3],[2,5,2,5],[.7]*4,[.25]*4)


def exhaustive(p,d,weight=0.,alpha=.75):
    candidates=(np.array(x) for x in itertools.product(*(range(int(l),int(u)+1) for l,u in zip(p.lower,p.upper))))
    return min(float(losses(p,x,d).mean()+weight*cvar(losses(p,x,d),alpha)) for x in candidates if p.feasible(x))


@pytest.mark.parametrize("seed",range(20))
def test_exact_greedy_matches_enumeration(seed):
    rng=np.random.default_rng(seed)
    p=sample_problem(int(rng.integers(1,8)))
    d=rng.uniform(0,5,(4,4))
    s=solve_expected(p,d)
    assert p.feasible(s.allocation)
    assert s.objective==pytest.approx(exhaustive(p,d),abs=1e-8)


@pytest.mark.parametrize("seed",range(5))
def test_milp_matches_enumeration(seed):
    p=sample_problem();d=np.random.default_rng(seed).uniform(0,5,(4,4))
    sol=solve_risk(p,d,.75,.4,10.)
    assert p.feasible(sol.allocation)
    assert sol.status=="optimal_within_tolerance"
    assert sol.objective==pytest.approx(exhaustive(p,d,.4,.75),abs=1e-7)


def test_cvar_fractional_mass():
    assert cvar([1,2,3,8],.5)==pytest.approx(5.5)
    assert cvar([1,2,3,8],.625)==pytest.approx((8+.5*3)/1.5)
    assert cvar([1,2,3,8],.99)==pytest.approx(8.)


def test_zero_risk_agrees_with_expected():
    p=sample_problem();d=[[1,2,3,4],[0,5,2,1]]
    assert np.array_equal(solve_risk(p,d,weight=0.).allocation,solve_expected(p,d).allocation)


def test_no_need_to_spend_entire_budget():
    p=sample_problem();x=solve_expected(p,np.zeros(4)).allocation
    assert np.array_equal(x,p.lower)


@pytest.mark.parametrize('budget,lower,upper,caps',[(0,[0,1],[2,3],[4]),(5,[0,2],[2,1],[4]),(5,[0,2],[2,3],[1]),(4,[0.1,0],[2,3],[4]),(4,[0,0],[2,3],[float('nan')])])
def test_reject_infeasible_or_invalid(budget,lower,upper,caps):
    with pytest.raises(ValueError): Problem(budget,caps,lower,upper,[2,2],[1,1],[.2,.2])


@pytest.mark.parametrize('d',[[1,2,3],[-1,1,2,3],[float('nan'),1,2,3]])
def test_invalid_demand(d):
    with pytest.raises(ValueError): solve_expected(sample_problem(),d)


def test_daily_and_weekly_capacity_and_integrality():
    p=sample_problem()
    assert not p.feasible([2,2,0,0])
    assert not p.feasible([0,1,2,3])
    assert not p.feasible([1.5,1,0,0])
    assert p.feasible([2,1,1,1])


def test_oracle_regret_and_conservation():
    p=sample_problem();d=np.array([1.2,3.,2.,4.]);oracle=solve_expected(p,d)
    m=realized(p,oracle.allocation,d,oracle.objective)
    assert m['regret']==pytest.approx(0)
    assert m['served']+m['shortage']==pytest.approx(m['demand'])
    assert m['served']+m['excess']==pytest.approx(m['allocated'])
    assert m['booking_cost']+m['shortage_cost']+m['excess_cost']==pytest.approx(m['cost'])
    with pytest.raises(ValueError): realized(p,[100]*4,d,oracle.objective)
    with pytest.raises(ValueError): realized(p,oracle.allocation,d,oracle.objective+1)


def test_paired_bootstrap():
    r=block_bootstrap(np.full(26,-5.),4,100,1)
    assert r['difference']==r['ci_low']==r['ci_high']==-5.
    assert r==block_bootstrap(np.full(26,-5.),4,100,1)
    with pytest.raises(ValueError): block_bootstrap([1,2],3)
