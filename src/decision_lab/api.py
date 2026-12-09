"""Optional local planning API. Stateless, no live operational integrations."""
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .optimization import Problem, solve_expected, solve_risk

app=FastAPI(title="Decision Lab",version="0.1.0")

class PlanRequest(BaseModel):
    budget: int=Field(ge=0,le=10000,strict=True)
    daily_caps: list[int]=Field(min_length=1,max_length=7)
    lower: list[int]=Field(min_length=2,max_length=14)
    upper: list[int]=Field(min_length=2,max_length=14)
    shortage: list[float]=Field(min_length=2,max_length=14)
    excess: list[float]=Field(min_length=2,max_length=14)
    booking: list[float]=Field(min_length=2,max_length=14)
    scenarios: list[list[float]]=Field(min_length=1,max_length=32)
    risk_weight: float=Field(default=0.,ge=0,le=10)
    risk_alpha: float=Field(default=.9,gt=0,lt=1)

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/plan")
def plan(req: PlanRequest):
    try:
        if any(x>10000 for x in req.upper) or any(len(s)>14 for s in req.scenarios):
            raise ValueError("problem exceeds local demo limits")
        p=Problem(req.budget,np.array(req.daily_caps),np.array(req.lower),np.array(req.upper),np.array(req.shortage),np.array(req.excess),np.array(req.booking))
        s=solve_risk(p,req.scenarios,req.risk_alpha,req.risk_weight,2.) if req.risk_weight else solve_expected(p,req.scenarios)
        return {"allocation":s.allocation.tolist(),"planning_objective":s.objective,"status":s.status,"mip_gap":s.gap if np.isfinite(s.gap) else None,"solver_ms":s.elapsed_ms}
    except ValueError as e:
        raise HTTPException(status_code=422,detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503,detail="solver unavailable or no feasible incumbent") from e
