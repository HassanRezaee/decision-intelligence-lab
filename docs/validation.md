# Validation of the reference release

Executed on CPU, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3, Matplotlib 3.10.8.

- Full reference experiment: 104 complete weeks; 26 scored weeks, 3 capacity factors, 8 policies = 624 evaluations.
- 78 risk-aware mixed-integer solves returned optimal within relative gap tolerance (1e-5). No time-limit incumbents in the recorded reference run.
- 8,736 individual allocation records; 1,456 forecast records; 7,280 scenario records. `scripts/verify_results.py` recomputed feasibility, actual demand from source, operational costs and regret, forecast errors and aggregate results.
- 59 tests passed; 96% statement coverage in the tested package, including 100% for the experiment and reporting modules. These are execution coverage figures, not a claim of proof of correctness. Exhaustive small-instance optimizer comparisons, chronology mutation tests, API validation, and two-week integration report generation are included.
- Six recorded-data figures were visually inspected; report is self-contained HTML.
- GPU/distributed optimization, Docker builds, hosted continuous integration and an authenticated GitHub push were not executed. Forecast/scenario uncertainty is not calibrated on independent external datasets.
