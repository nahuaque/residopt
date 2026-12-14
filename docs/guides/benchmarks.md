# Running benchmarks

See the [benchmark results](../benchmark_validation/README.md) for
measurements and validation. This guide covers [solver diagnostics](#timing-the-public-solver),
[hybrid solves](#hybrid-solves), [ellipsoid support](#ellipsoid-support),
[quadratic ellipsoids](#quadratic-ellipsoids) and [strategy prediction](#validating-the-decision-rule).
For production LPs, use the [budget benchmark protocols](../benchmark_validation/budget/README.md).

The `uv run` commands below assume a source checkout. The wheel contains the
library. The source distribution also includes examples and benchmark scripts.
Install `residopt[benchmarks]` for the extra benchmark dependencies when using
pip. The default `uv` development environment already includes them.

## Timing the public solver

Use the `model` from the [first solve](../../README.md#installation-and-first-solve).

Compilation and each verified solve expose immutable timing snapshots.

```python
from dataclasses import asdict

value = model.solve(solver="CLARABEL")
print(asdict(model.compilation_timing))
print(asdict(model.solve_report.timing))
print(model.solve_report.oracle_stats)  # calls, iterations, seconds per atom
```

`master_solve_seconds`, `oracle_seconds`, `cut_build_seconds`, `promotion_seconds`,
`recovery_seconds` and `constraint_check_seconds` are disjoint wall-clock
phases. The remaining time is available as `timing.overhead_seconds`.
`solver_core_seconds` is a subset
of master time, or `None` when any solver call omits it.
`cut_build_seconds` includes pool selection, duplicate checks and CVXPY
master rebuilds for cuts. `promotion_seconds` covers cost comparisons,
installing exact LPs, retiring their cuts and installing other pending
cuts in the same round.
Native LP updates, rebuilds and cut synchronization are part of
`master_solve_seconds`.
`final_verification_seconds` is the terminal oracle pass plus the master
constraint check. It overlaps oracle/check time and must not be added again.
Compilation's nominal solve and screening oracle times are subsets of its total.
Counters reset on each solve and include attempted oracle calls on failure.
`RobustSolveError.report` carries the diagnostics recorded before failure.
Screening calls are timed separately in `compilation_timing`.

## Hybrid solves

Run a reproducible comparison of full compilation, oracle cuts, and the default
screened hybrid using the public verified API.

```bash
uv run python benchmarks/hybrid_solver.py --suite all --repeat 3 --workload-size 3 --output tmp/benchmarks/hybrid.json
```

The benchmark includes cold preparation, screening, repeated parameter updates,
recovery, and final verification. It retains failed trials in JSON, records
source/package provenance, and reports objective and solution gaps against full
compilation. See [the public solver benchmark notes](https://github.com/nahuaque/residopt/blob/main/docs/HybridBenchmark.md)
for methodology and the measured cache comparison. Use
[`--compare-cut-pools`](https://github.com/nahuaque/residopt/blob/main/docs/HybridBenchmark.md#comparing-cut-retention)
to measure the cost of retaining all, one per atom, or zero cuts between solves.

## Ellipsoid support

Run the default ellipsoid support benchmark.

```bash
uv run python benchmarks/ellipsoid_support.py
```

The ellipsoid support and quadratic scripts start each strategy with fresh atoms, separate from
the nominal screen. Wall time includes model construction, cut installation,
solver calls and final verification. `comp_solve` and `cut_solve` time CVXPY
solve calls. `comp_core` and `cut_core` are solver-reported times. `core_up`
compares solver time plus oracle time on each side. The amortization CSVs
separate the first cold solve from later warm solves. See the
[timing protocol and validation results](../benchmark_validation/README.md).

Measure how the fraction of active constraints affects elapsed time.

```bash
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 5
```

The activity suite uses curved disk constraints in a shared subspace so the
target active fraction is reflected in the final robust solution. The default
cut policy adds all violated cuts per round, which is the stronger cutting-plane
baseline. Use this diagnostic to add only one cut per round.

```bash
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --cut-policy most_violated --repeat 5
```

Run a larger random case with 200 rows.

```bash
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3
```

Test how the inner oracle tolerance affects final feasibility.

```bash
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --tolerance-sweep
```

The `req_inner` column reports the largest swept inner tolerance that passed the
final robust feasibility check for that case and baseline. Rows with status
`inner_verified_final_infeasible` show cases where the oracle loop
reported convergence at its inner tolerance but failed the final
pessimization pass at the requested robust tolerance.

Use a finer grid to check the empirical relationship `inner = O(outer)`.

```bash
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --refined-tolerance-sweep --repeat 2 --csv tmp/benchmarks/ellipsoid_tolerance_refined.csv
```

Measure how setup costs spread over 50 solves with exact SOCP atoms.

```bash
uv run python benchmarks/ellipsoid_support.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/ellipsoid_amortization.csv
```

## Quadratic ellipsoids

Run the quadratic S-lemma SDP benchmark.

```bash
uv run python benchmarks/quadratic_ellipsoid.py
```

This compares exact SDP compilation for quadratic ellipsoidal payloads against a
cutting-plane baseline with a numerical trust-region pessimizer. The `oracle_it`
column reports trust-region secular iterations, so this suite is the first place
where inner-oracle work is not just a closed-form norm evaluation.

Generate the quadratic `m x d` crossover grid at fixed activity.

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite grid --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_grid.csv
```

Measure setup and repeated solves with quadratic S-lemma SDP atoms.

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/quadratic_amortization.csv
```

## Validating the decision rule

If you generated all nine summary files below, compare predictions for
solver time and elapsed time. For a test with existing data, use the
saved summaries in the next example.

```bash
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target core --out tmp/benchmarks/decision_rule_core_apriori_loso.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target wall --feature-set wall --out tmp/benchmarks/decision_rule_wall_features_loso.csv
```

The default `leave-one-suite-out` split measures transfer across files.
To test unseen numerical problems, use `leave-one-problem-out`. It keeps
all workload, policy and tolerance variants of a base problem in one fold.
The validator reports winner accuracy and excess time over the fastest
verified arm in each comparison. Run it on the saved December summaries.

```bash
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv --protocol leave-one-problem-out --target wall --feature-set wall
```

For repeated solves, `--feature-set workload` estimates cold and warm costs
separately. It ranks cached compilation against the available cut policies.
Test it on ten separate workloads and save one choice per workload.

```bash
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv docs/benchmark_validation/workloads/calibration.csv --feature-set workload --holdout docs/benchmark_validation/workloads/holdout.csv --workload-out tmp/benchmarks/workload_choices.csv
```

The [wall-time predictor study](../benchmark_validation/workloads/README.md)
compares excess time and accuracy with the original model and shows how to
choose a strategy using only pre-solve inputs. This experimental predictor
leaves the production compiler policy unchanged.

The default features are available before running a baseline. Use
`--feature-set wall` for modeling-overhead and cut-policy features.
Reserve `--feature-set leaky` for post-solve diagnostics.

Validation requires explicit final-feasibility rates for both strategies and
a measured nominal screening fraction. Legacy summaries without those fields
are excluded with a warning. Generate fresh summaries with the current scripts.
The frozen paper artifacts retain their original schema and results.

See [the December validation study](../benchmark_validation/README.md)
for current results and [the historical analysis](https://github.com/nahuaque/residopt/blob/main/docs/BenchmarkAnalysis.md)
for the July measurements. The frozen CSV snapshot behind the paper's benchmark
table is in [the benchmark archive](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_artifacts/README.md).
