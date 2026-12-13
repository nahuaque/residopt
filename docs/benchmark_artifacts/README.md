# Frozen Benchmark Artifacts

This directory contains the CSV snapshot used for the benchmark claims in
`docs/ResidualCompilation.tex` and `docs/BenchmarkAnalysis.md`.

Generated: July 4, 2026

Environment:

- Python 3.13.1
- CVXPY 1.9.2
- CLARABEL 0.11.1
- NumPy 2.5.0
- scikit-learn 1.9.0

The benchmark scripts choose CLARABEL when it is installed. The timing numbers
are local wall-clock and CVXPY solver-stat timings, not controlled hardware
benchmarks.

## CSV Files

- `ellipsoid_smoke.csv`
- `ellipsoid_scale_m200.csv`
- `ellipsoid_activity.csv`
- `ellipsoid_tolerance_refined.csv`
- `ellipsoid_tolerance_refined_raw.csv`
- `ellipsoid_amortization.csv`
- `quadratic_smoke.csv`
- `quadratic_scale.csv`
- `quadratic_activity_controlled.csv`
- `quadratic_activity_controlled_raw.csv`
- `quadratic_grid.csv`
- `quadratic_grid_raw.csv`
- `quadratic_amortization.csv`
- `decision_rule_core_apriori_loso.csv`
- `decision_rule_wall_features_loso.csv`

## Seeds

Ellipsoid support benchmark seeds:

- `small`: 11
- `medium`: 17
- `large` / `m48_d8`: 23
- `m200_d50`: 31
- `active_005`, `active_010`, `active_025`, `active_050`, `active_075`, `active_090`: 41
- `amort_active_050`: 41
- `amort_m200_d50`: 31

Quadratic ellipsoid benchmark seeds:

- `q_small`: 101
- `q_medium`: 103
- `q_active_025`, `q_active_050`, `q_active_075`, `q_active_100`: 107
- `q_m12_d8`: 109
- `q_m20_d12`: 113
- `q_grid_m{m}_d{d}`: `1300 + 10*m + d`
- `q_amort_m12_d8`: 1388

Amortization workloads use deterministic perturbation RNGs derived from the
case seed inside the benchmark scripts.

## Historical commands

These commands record the July protocol. The scripts at that time omitted
some cut construction from wall timing and reused the screened atoms.
Validation held out files, some of which shared base problems. Keep this
snapshot frozen. For the revised protocol and rerun commands, see the
[December validation study](../benchmark_validation/README.md).

```bash
uv run python benchmarks/ellipsoid_support.py --repeat 5 --csv tmp/benchmarks/ellipsoid_smoke.csv
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3 --csv tmp/benchmarks/ellipsoid_scale_m200.csv
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 3 --csv tmp/benchmarks/ellipsoid_activity.csv
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --refined-tolerance-sweep --repeat 2 --csv tmp/benchmarks/ellipsoid_tolerance_refined.csv --raw-csv tmp/benchmarks/ellipsoid_tolerance_refined_raw.csv
uv run python benchmarks/ellipsoid_support.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/ellipsoid_amortization.csv
uv run python benchmarks/quadratic_ellipsoid.py --repeat 5 --csv tmp/benchmarks/quadratic_smoke.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite scale --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_scale.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite activity --repeat 3 --baseline eager --csv tmp/benchmarks/quadratic_activity_controlled.csv --raw-csv tmp/benchmarks/quadratic_activity_controlled_raw.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite grid --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_grid.csv --raw-csv tmp/benchmarks/quadratic_grid_raw.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/quadratic_amortization.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target core --out tmp/benchmarks/decision_rule_core_apriori_loso.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target wall --feature-set wall --out tmp/benchmarks/decision_rule_wall_features_loso.csv
```
