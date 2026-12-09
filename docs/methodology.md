# Experimental methodology

## Problem and information set

The decision is a vector of 14 integer capacity blocks, one for each day and recorded segment. Let $D_t$ denote the vector of observed rental counts divided by 100 in week $t$. A policy at origin $t$ may use only $D_j$ for $j<t$ and known calendar features of $t$. All policies except the hindsight oracle use that information set. The target is the same for every arm. At the start of a later test week, earlier scored outcomes are allowed in the expanding training set and the residual bank. This is prequential evaluation, not a frozen-model test.

Week indices 0–103 correspond to complete Monday–Sunday periods from January 3, 2011. Prediction features begin at index 8; first out-of-sample residual forecast at 20; test origins 78–103. Ridge and histogram gradient boosting use fixed hyperparameters, calendar features, slot indicators, lagged demands, trailing means and standard deviations. The last-week and trailing-four-week mean baselines use the same chronology. A scenario for origin t adds an entire previously observed weekly ridge residual vector to the point forecast, then clips negatives to zero. Use the most recent 20 residuals, each with probability 1/20. The empirical scenario distribution is conditional on a simple point forecast, not a fitted multivariate parametric density.

## Feasible set and objective

One capacity block is a booking equivalent to 100 rentals. The weekly budget is floor(k × trailing eight-week mean total block demand), with k in {0.8, 1.0, 1.2}. Daily caps equal ceil(1.4 × trailing mean daily blocks), and each cell upper bound is ceil(1.8 × trailing mean cell blocks). Lower bounds are zero in the reference run, but supported by the solver. Shared daily and weekly capacity limits are imposed even on the oracle. No scenario changes the feasible set after demand is observed.

For each scenario, the loss sums booking cost b_i x_i, shortage penalty u_i max(d_i−x_i,0) and excess penalty o_i max(x_i−d_i,0). Costs are synthetic. Each policy chooses capacity before knowing actual demand. Hindsight evaluates the optimal allocation for realized demand over precisely the same feasible set.

## Exact expected-cost allocator

For each cell, start from its integer lower bound. The discrete cost difference f_i(k)−f_i(k+1) is a nonincreasing sequence because expected positive-part losses are convex. The next feasible largest positive improvement is selected, with stable tie-breaking by cell index, until no improvement or budget remains. After subtracting lower bounds, capacity constraints on marginal increments form a laminar matroid (daily disjoint groups nested in the weekly budget), with per-cell upper bounds implemented through finite increment sequences. The largest-gain selection is therefore optimal over this structure. Selecting earlier increments first preserves the necessary prefixes. This is not a general-purpose heuristic for arbitrary coupling constraints. Tests verify objective equality against exhaustive search on 20 random small instances, including nonzero lower bounds and varying capacity. Zero-cost improvements need not be selected.

The same algorithm handles a point scenario, an empirical distribution, and the perfect-information oracle. A quantile plug-in policy computes tau_i = clip((u_i−b_i)/(u_i+o_i),0,1), then optimizes against that quantile vector. The quantile is the unconstrained continuous single-cell target, not the exact constrained solution under a joint distribution.

## Risk-aware optimization

Introduce continuous nonnegative slack variables a_si >= d_si−x_i and e_si >= x_i−d_si. Scenario cost is C_s=b'x+u'a_s+o'e_s. Minimize the sample mean cost plus lambda times the CVaR epigraph, eta + sum_s z_s/[S(1−alpha)], subject to z_s >= C_s−eta, z_s>=0 and the same allocation constraints. The risk threshold eta is nonnegative because all losses are nonnegative. Only allocation variables are integer. SciPy's HiGHS interface solves the resulting sparse mixed-integer program. The result is rounded only after checking integrality tolerance and all constraints. Solver status, gap and wall time are retained; time-limit feasible incumbents are not relabelled optimal. Exhaustive enumeration verifies the objective for five small random instances.

## Scoring

- Forecast: cell-weighted MAE, root mean squared error and mean signed error, in 100-rental units per cell.
- Operational: realized total cost; paired regret vs hindsight; upper 10% mean weekly cost using fractional empirical mass; coverage = total min(x,d)/total d; booking/shortage/excess costs; coverage by segment. Report mean weekly costs, not dollar savings.
- Uncertainty: circular moving-block bootstrap on paired weekly cost differences versus ridge point at nominal capacity. Four-week blocks, 3,000 deterministic replicates, seed 2026. Retains some serial structure, but a single short test period and fixed block size limit inference. No multiple-comparison correction or claims of significance are made.
- Stress: vary capacity factor, holding cost and other model settings constant. The plotted booking-cost versus service curves are trade-offs across tested settings, not a proof of a Pareto frontier.

The design studies predict-then-optimize policies, not decision-focused model training. Any extension involving SPO+, revised costs, service floors, richer scenarios, or model selection should use a new evaluation protocol and disclose reuse of this test period.
