# Decision Intelligence Lab

**When does a better forecast produce a better operational decision?**

A reproducible predict-then-optimize experiment for weekly resource allocation. Four forecasting methods feed seven deployable allocation policies and a retrospective perfect-information oracle. The study uses real Capital Bikeshare rental counts and explicitly simulated capacity, booking costs and shortage penalties. It does not model Capital Bikeshare's actual fleet, geography, operating costs, or unmet demand.

## Reference findings

![Measured mean decision regret on 26 test weeks](reports/reference/decision_regret.png)

At the nominal capacity level, the ridge forecast with empirical residual scenarios reduces realized cost by **15.6%** and decision regret by **29.7%** versus allocating against the same ridge point forecast. Mean absolute error is lowest for gradient boosting, but the trailing historical mean leads to lower deterministic decision regret. Prediction quality and decision quality are not interchangeable.

| Allocation policy | Mean cost | Mean regret | Upper-tail cost (CVaR 90%) | Demand coverage |
|---|---:|---:|---:|---:|
| Last week | 322.19 | 186.10 | 632.07 | 89.43% |
| Historical mean | 270.61 | 134.51 | 397.59 | 92.85% |
| Ridge / point | 287.48 | 151.38 | 480.14 | 92.28% |
| Gradient boosting / point | 286.43 | 150.34 | 426.36 | 91.35% |
| Ridge / quantile | 269.94 | 133.85 | 351.57 | 90.87% |
| Ridge / stochastic | 242.53 | 106.44 | 356.19 | 93.54% |
| Ridge / CVaR | 246.30 | 110.20 | 346.49 | 93.07% |
| Oracle (hindsight only) | 136.09 | 0.00 | 253.06 | 97.28% |

Costs are synthetic cost units per week; coverage is the volume-weighted proportion of observed rental counts covered by allocation. CVaR denotes conditional value at risk (empirical upper-tail average cost). The oracle minimizes **cost**, not necessarily maximum coverage. All numbers come from the recorded reference run, not placeholders. See [the report](reports/reference/report.html) (download and open locally), [raw weekly outcomes](reports/reference/weekly.csv) and [summary](reports/reference/summary.csv).

![Forecast error versus operational decision regret](reports/reference/forecast_vs_decision.png)

| Forecast | MAE (rental blocks/cell) | RMSE | Bias |
|---|---:|---:|---:|
| Last week | 6.521 | 10.777 | 0.945 |
| Historical mean | 5.574 | 9.218 | 1.568 |
| Ridge | 5.748 | 9.014 | 0.858 |
| Gradient boosting | 5.468 | 8.752 | 0.738 |

One block represents 100 rental-equivalent units. The paired weekly cost difference (stochastic minus ridge point) is −44.94, with a descriptive 95% circular moving-block bootstrap interval of [−73.67, −15.39] (4-week blocks, 3,000 replicates, 26 scored weeks). These are single-dataset, exploratory results under one predeclared configuration, not claims of general superiority.

## Data and experiment

- Source: Fanaee-T (2013), [UCI Bike Sharing](https://doi.org/10.24432/C5W894), CC BY 4.0. The 731 daily observations from 2011–2012 retain the recorded casual and registered rental counts and holiday flag. The source and transformation are documented in [data/README.md](data/README.md).
- The study groups complete Monday–Sunday weeks into 14 allocation cells (7 days × 2 segments), yielding 104 weeks. Incomplete boundary weeks are excluded. The last 26 complete weeks, beginning July 2 through December 24, 2012, are the rolling test period.
- At each Monday origin, demand observations and calibration residuals end strictly before that week. Only calendar features are known for the upcoming week; no realized weather is used. Ridge and histogram gradient boosting are refitted on the expanding past. The residual scenario bank uses the 20 most recent completed weekly ridge forecast errors, retaining cross-cell dependence. It is an empirical scenario model, not a calibrated distribution guarantee.
- Three weekly capacity levels (80%, 100%, 120% of the trailing eight-week mean) share the same daily and per-cell caps within each origin and level. Capacity and costs are scenario assumptions. No actual fleet or staff allocation is inferred.
- 26 weeks × 3 capacity levels × 8 policies = 624 evaluations. The oracle is never used to fit, select, or calibrate a deployable policy. Every forecast, scenario and allocation is saved.

![Allocated capacity and real counts for the first scored week](reports/reference/weekly_allocation.png)

## Optimization

For allocation vector $x$ (integer blocks) and demand vector $d$, the realized loss is

$$L(x,d)=\sum_i \left[b_i x_i+c_i^u(d_i-x_i)_++c_i^o(x_i-d_i)_+\right].$$

We impose $\sum_i x_i\leq C$, daily caps $\sum_{i\in G_j}x_i\leq C_j$, and integer per-cell bounds $l_i\leq x_i\leq u_i$. Booking, excess and shortage costs are nonnegative. The model uses higher shortage penalties for registered users (5 versus 2.5), excess penalty 0.7 and booking cost 0.25. These are illustrative choices, not statements about customer value.

Deterministic and expected-scenario objectives are separable convex functions on integer allocations. An exact heap-based marginal-gain algorithm exploits the nested daily and weekly capacity constraints; it does not claim exactness for arbitrary mixed-integer programs. The risk-aware policy solves

$$\min_{x\in\mathcal X}\;\frac1S\sum_{s=1}^{S}L(x,d_s)+\lambda\left[\eta+\frac{1}{S(1-\alpha)}\sum_{s=1}^{S}(L(x,d_s)-\eta)_+\right],$$

with $\eta$ optimized jointly, $\lambda=0.35$ and $\alpha=0.9$. Auxiliary linear variables and SciPy/HiGHS provide the mixed-integer formulation. All 78 reference risk-aware solves finished within the requested relative gap of $10^{-5}$; a time-limited incumbent is accepted only if it passes feasibility checks and is explicitly labelled. The independent quantile policy is a heuristic under shared caps, not an exact joint stochastic optimizer.

Decision regret is $L(x,d)-\min_{z\in\mathcal X}L(z,d)$. The exact hindsight oracle uses the same constraints and cost coefficients. For a detailed derivation, see [methodology](docs/methodology.md).

![Booking cost and coverage across capacity levels](reports/reference/cost_service.png)

![Cumulative regret over the test period](reports/reference/cumulative_regret.png)

### Segment trade-off

![Casual and registered demand coverage](reports/reference/segment_service.png)

Aggregate cost improvement can conceal unequal service. At nominal capacity, the stochastic policy covers 74.02% of casual demand and 97.75% of registered demand, versus 89.98% and 92.78% for ridge point. At 80% capacity, some policies nearly starve the lower-penalty segment. This is an important consequence of the chosen shortage costs, not an endorsed operational policy. A real deployment would require stakeholder-approved costs, minimum service constraints, and sensitivity analysis.

## Run locally

Python 3.10 or newer. CPU only; no API keys or paid solver. The reference run used Python 3.13.5 on Linux. The version ranges support older Python versions; use `requirements-reference.txt` on Python 3.13 to reproduce the tested dependency versions.

```bash
cd "$HOME/Downloads/decision-intelligence-lab"  # or your extracted project directory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,api]'

# Unit, exhaustive optimality, leakage, API and integration tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q

# Two scored weeks, one capacity level
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 decision-lab run --smoke --out reports/smoke

# Full rolling reference experiment (writes separately from the shipped results)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 decision-lab run --out reports/local
python scripts/verify_results.py --out reports/local

# Regenerate figures/HTML from saved outputs without fitting models
decision-lab report --out reports/local
```

On macOS: `open reports/local/report.html`. On Windows activate the environment using `.venv\Scripts\Activate.ps1` and set thread-limit variables via PowerShell if necessary.

### Optional local planning endpoint

```bash
uvicorn decision_lab.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`. `POST /plan` accepts explicit scenario arrays, budget, day caps, bounds and cost vectors. It returns an allocation and solver status. The API is a bounded local demo, not an authenticated production service. Never expose it directly to the internet. Example:

```bash
curl -s -X POST http://127.0.0.1:8000/plan \
  -H 'Content-Type: application/json' \
  -d '{"budget":5,"daily_caps":[4,3],"lower":[0,0,0,0],"upper":[4,4,4,4],"shortage":[2,5,2,5],"excess":[0.7,0.7,0.7,0.7],"booking":[0.25,0.25,0.25,0.25],"scenarios":[[1,3,2,4],[2,2,1,3]],"risk_weight":0.35}'
```

## Layout and reproducibility

```
configs/reference.json           Fixed experiment and operational assumptions
data/bike_daily.csv              Attributed observed demand data
src/decision_lab/
  data.py                       Daily data contract and weekly grouping
  forecast.py                   Expanding-window features and residual scenarios
  optimization.py               Exact discrete allocator and CVaR MILP
  metrics.py                    Realized outcomes and paired block bootstrap
  experiment.py                 Rolling backtest and trace capture
  report.py                     Figures and self-contained HTML report
  api.py                        Optional local planning API
  cli.py                        Command-line entry point
reports/reference/              Raw reference outputs, plots, environment metadata
tests/                          Automated regression and integration tests
scripts/verify_results.py       Independent reconstruction of result metrics
scripts/publish_private.py      Guarded first private GitHub publication
```

The reference result verification checks data hash and recorded actuals, chronology, allocation feasibility, objective components, oracle regret and aggregate metrics. Tests compare the greedy and risk-aware optimizers with exhaustive enumeration and verify that altering future demand cannot change earlier forecasts, scenarios or budgets. Full CPU reference results, 59 passing tests, and an independent result check are documented in [validation](docs/validation.md). Floating-point differences and alternate optimal allocations are possible across platforms or library versions.

## Limitations

- Observed rentals are fulfilled demand, not latent demand. The planning study is a retrospective simulation, not a causal assessment of a real allocation intervention.
- Capacity blocks are an abstraction; no spatial rebalancing, trip duration, dynamic inventory, queueing, or staffing roster is modeled.
- Residual scenarios assume sufficiently stable recent errors; 20 residual weeks and 26 evaluation weeks provide limited tail evidence. No formal probabilistic calibration claim is made.
- Cost coefficients and service trade-offs are illustrative. No monetary savings or actual company outcomes are claimed.
- This is predict-then-optimize, not end-to-end decision-focused training (SPO+ is a possible extension). The local CPU run does not establish distributed solver performance. Docker and hosted CI are configured, not run here.

## References

- Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5W894).
- Fanaee-T, H. & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*. [DOI](https://doi.org/10.1007/s13748-013-0040-3).
- Elmachtoub, A. N. & Grigas, P. (2022). Smart “Predict, then Optimize.” *Management Science*, 68(1), 9–26. [DOI](https://doi.org/10.1287/mnsc.2020.3922).
- Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.
- [SciPy mixed-integer linear programming](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html); [HiGHS](https://highs.dev/).

Code: MIT. Dataset and derived data attribution: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [data/README.md](data/README.md). Independent portfolio study; no proprietary code or data.
