# Benchmark Analysis

Generated: July 4, 2026

This document summarizes the current benchmark evidence for the residual
compiler prototype. The central thesis is now sharper than a raw speedup claim:
the compile-vs-oracle decision is instance-dependent along measurable axes:
block size, active fraction, oracle type, amortization, and tolerance. Existing
modeling tools do not make that decision automatically. A screened hybrid can
make it while preserving soundness through the certificate calculus.

The raw CSV outputs are under `tmp/benchmarks/`. That directory is ignored by
git; rerun the commands at the end of this document to regenerate the tables.

## Executive Summary

- The quadratic S-lemma suite now has a fixed-activity `m x d` grid. At 50%
  active atoms, the solver-core crossover is driven primarily by SDP block size
  `d`: core uplift is above `1.0x` for `d = 4, 8`, near parity around `d = 12`,
  and below `1.0x` at `d = 20`.
- The old quadratic activity table was confounded by a saturating generator. It
  has been replaced by a controlled generator where observed activity matches
  the target activity exactly.
- The SOCP activity sweep says something precise: core timings are roughly at
  parity across the sweep. For analytic ellipsoid support oracles, wall-time
  loss is mostly the modeling layer and amortization is decisive.
- The requested-tolerance sweep turns the tolerance observation into a law:
  across requested robust tolerances from `1e-3` to `1e-7`, the largest verified
  inner oracle tolerance tracks the requested tolerance one-for-one.
- The 50-solve amortization run is mixed in the right way. Cached compilation
  wins decisively for the 50% active SOCP workload, but still loses to scratch
  lazy cutting planes on low-activity `m200_d50`.
- A first empirical decision-rule validator now exists. On verified benchmark
  rows, it predicts held-out winners at 18/20 for core-time uplift and 18/20 for
  wall-time uplift.

## Metrics

- `comp`: compiled model total wall time, including model construction and solve.
- `comp_core`: solver-reported core solve time for the compiled model.
- `comp_model`: `comp_solve - comp_core`, mostly CVXPY canonicalization/setup.
- `cut`: cutting-plane total wall time, including repeated master solves and
  pessimizing oracle calls.
- `cut_core`: accumulated solver-reported core solve time for cutting-plane
  masters.
- `cut_oracle`: accumulated pessimizing-oracle wall time.
- `cut_core+orc`: `cut_core + cut_oracle`.
- `uplift`: `cut / comp`. Values above `1.0x` mean compilation is faster on wall
  time.
- `core_up`: `(cut_core + cut_oracle) / comp_core`. Values above `1.0x` mean
  compilation is faster after excluding CVXPY modeling overhead.
- `act_c%` and `act_b%`: active robust constraint fraction at the compiled and
  cutting-plane solutions.
- `req_inner`: largest swept inner oracle tolerance that passed the final robust
  feasibility check.

Summary CSVs now also include min/max columns for the main timing fields:
`compiled_total_seconds_min/max`, `baseline_total_seconds_min/max`,
`compiled_solver_seconds_min/max`, `baseline_core_oracle_seconds_min/max`,
`uplift_min/max`, and `core_uplift_min/max`.

Rows marked `inner_verified_final_infeasible` are deliberately retained. They
are cases where the oracle loop stopped according to its own inner tolerance but
failed a final pessimization pass at the requested robust feasibility tolerance.

## Environment

All runs used the project `uv` environment and CLARABEL through CVXPY. Timings
are local wall-clock timings, not controlled hardware benchmarks. Solver-core
timings come from CVXPY solver statistics and are useful mainly for separating
conic solve cost from Python/CVXPY canonicalization overhead.

## Quadratic Crossover Surface

Command:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite grid --repeat 2 --baseline eager --csv tmp/benchmarks/quadratic_grid.csv --raw-csv tmp/benchmarks/quadratic_grid_raw.csv
```

The grid holds observed activity at 50% while varying `m` and `d`. This removes
the confounding in the earlier `q_m12_d8` versus `q_m20_d12` comparison, where
`m`, `d`, and active fraction changed simultaneously.

Solver-core uplift:

| m \ d | 4 | 8 | 12 | 20 |
|---:|---:|---:|---:|---:|
| 6 | 2.44x | 1.45x | 1.09x | 0.69x |
| 12 | 2.52x | 1.47x | 0.86x | 0.61x |
| 20 | 2.71x | 1.08x | 0.97x | 0.52x |
| 40 | 2.37x | 1.08x | 0.77x | 0.48x |

Wall-time uplift:

| m \ d | 4 | 8 | 12 | 20 |
|---:|---:|---:|---:|---:|
| 6 | 0.84x | 0.83x | 0.83x | 0.78x |
| 12 | 0.67x | 0.64x | 0.51x | 0.57x |
| 20 | 0.53x | 0.44x | 0.51x | 0.45x |
| 40 | 0.44x | 0.42x | 0.39x | 0.33x |

Interpretation:

- The solver-core crossover is mostly a `d` effect. For all `m`, `d = 4` wins,
  `d = 8` is still favorable or near favorable, and `d = 20` loses.
- Wall time is below `1.0x` in this controlled grid because CVXPY modeling
  overhead dominates at these problem sizes and the controlled oracle is still
  relatively cheap.
- This supports the SDP-block story: emitted S-lemma blocks have a cubic block
  cost that becomes dominant as `d` grows, even inside one certificate class.

The older scale rows are still useful as a natural random instance check:

| case | m | d | comp | comp_core | cut | cut_core+orc | uplift | core_up | active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q_m12_d8 | 12 | 8 | 0.0316 | 0.0097 | 0.0662 | 0.0123 | 2.07x | 1.30x | 58% |
| q_m20_d12 | 20 | 12 | 0.1039 | 0.0656 | 0.0719 | 0.0169 | 0.72x | 0.26x | 40% |

The grid explains why that old pair should not be read as a clean surface:
changing `d` is enough to move the core comparison, but active fraction and
modeling overhead also moved.

## Repaired Quadratic Activity Sweep

Command:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite activity --repeat 3 --baseline eager --csv tmp/benchmarks/quadratic_activity_controlled.csv --raw-csv tmp/benchmarks/quadratic_activity_controlled_raw.csv
```

The controlled generator uses S-lemma SDP atoms whose feasible sets are
disk-like in a shared two-dimensional subspace. The SDP block size remains `d`,
but the active set is controlled directly.

| target active | observed active | uplift | core_up | iters | oracle_it |
|---:|---:|---:|---:|---:|---:|
| 25% | 25% | 1.05x | 1.81x | 6 | 428 |
| 50% | 50% | 1.06x | 2.30x | 5 | 738 |
| 75% | 75% | 0.96x | 2.86x | 4 | 931 |
| 100% | 100% | 1.40x | 4.31x | 5 | 1493 |

Interpretation:

- The saturation bug is fixed. Targets 75% and 100% no longer collapse to 50%.
- Core uplift increases with active fraction because the oracle baseline does
  more trust-region work as more atoms matter.
- Wall uplift is close to parity and non-monotone at this small size, so this
  table should support the activity-axis diagnosis, not a wall-clock speedup
  claim.

The previous `tmp/benchmarks/quadratic_activity.csv` table is superseded by
`tmp/benchmarks/quadratic_activity_controlled.csv`.

## SOCP Tolerance Coupling Law

Command:

```bash
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --robust-tolerance-sweep --repeat 2 --csv tmp/benchmarks/ellipsoid_tolerance_law.csv --raw-csv tmp/benchmarks/ellipsoid_tolerance_law_raw.csv
```

For each requested robust feasibility tolerance `epsilon`, the harness sweeps
inner oracle tolerances and records the largest inner tolerance that passes a
final full pessimization check.

| requested epsilon | largest verified inner delta | first loose failing delta |
|---:|---:|---:|
| 1e-3 | 1e-3 | 1e-2 |
| 1e-4 | 1e-4 | 1e-3 |
| 1e-5 | 1e-5 | 1e-4 |
| 1e-6 | 1e-6 | 1e-5 |
| 1e-7 | 1e-7 | 1e-6 |

This is the quantitative form of the tolerance-coupling claim:

```text
delta(epsilon) <= epsilon
```

The cost model must therefore price oracle work at the inner tolerance required
by the requested robust feasibility tolerance. In code, this is exposed as
`residopt.required_inner_tolerance(epsilon)`, and the `OracleCostEstimate`
already prices oracle cost as a function of tolerance through `log(1 / delta)`.

## SOCP Activity And Scale

Commands:

```bash
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 3 --csv tmp/benchmarks/ellipsoid_activity.csv
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3 --csv tmp/benchmarks/ellipsoid_scale_m200.csv
```

The controlled SOCP activity sweep remains the cleanest activity-axis diagnostic
for analytic ellipsoid support atoms.

| target active | observed active | comp | cut | uplift | core_up | iters | cuts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 5% | 0.0698 | 0.0196 | 0.28x | 0.86x | 5 | 12 |
| 10% | 10% | 0.0652 | 0.0181 | 0.28x | 1.17x | 4 | 19 |
| 25% | 25% | 0.0831 | 0.0260 | 0.33x | 1.03x | 4 | 48 |
| 50% | 50% | 0.0681 | 0.0403 | 0.59x | 1.04x | 4 | 95 |
| 75% | 75% | 0.0689 | 0.0524 | 0.76x | 1.20x | 4 | 122 |
| 90% | 90% | 0.0712 | 0.0360 | 0.51x | 0.96x | 3 | 109 |

The key point is not a monotone wall-time curve. The key point is that
`core_up` sits in a narrow `0.86x` to `1.20x` band. Once CVXPY overhead is
excluded, compiled and cutting-plane methods are roughly the same speed for
exact SOCP atoms with analytic pessimizers at this scale. The compile decision
is therefore dominated by active fraction and amortization, not by conic
geometry alone.

The `m200_d50` row is the important one-shot counterexample:

| case | baseline | m | d | comp | cut | uplift | core_up | active | oracles | cuts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| m200_d50 | eager | 200 | 50 | 0.8129 | 0.2978 | 0.37x | 0.18x | 10% | 1200 | 319 |
| m200_d50 | lazy | 200 | 50 | 0.7801 | 0.2849 | 0.36x | 0.14x | 10% | 700 | 318 |

The lazy baseline reduces oracle calls from 1200 to 700 without changing the
final active set or feasibility. That is empirical license for using a single
lazy pessimization pass as an activity screen in a hybrid algorithm: the screen
is accurate here and cheap relative to compiling every cone block.

## SOCP Amortization

Command:

```bash
uv run python benchmarks/ellipsoid_support.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/ellipsoid_amortization.csv
```

This suite perturbs the data vector over 50 solves while keeping the robust
structure fixed. It compares a cached parameterized compiled model, scratch lazy
cutting planes, and lazy cutting planes with carried warm cuts.

| case | strategy | total | median marginal | mean oracles | mean cuts | final cut pool |
|---|---|---:|---:|---:|---:|---:|
| amort_active_050 | compiled_cached | 0.39 | 0.0061 | 0.0 | 0.0 | 0 |
| amort_active_050 | cut_scratch_lazy | 2.70 | 0.0532 | 299.0 | 93.5 | 0 |
| amort_active_050 | cut_warm_lazy | 0.93 | 0.0174 | 84.4 | 95.0 | 95 |
| amort_m200_d50 | compiled_cached | 21.34 | 0.3921 | 0.0 | 0.0 | 0 |
| amort_m200_d50 | cut_scratch_lazy | 15.83 | 0.3235 | 818.6 | 317.6 | 0 |
| amort_m200_d50 | cut_warm_lazy | 34.62 | 0.7108 | 517.7 | 1092.9 | 1767 |

Interpretation:

- Repeated solves make compilation clearly worthwhile when the SOCP active
  fraction is substantial: cached compilation is about 6.9x faster than scratch
  lazy cutting and about 2.4x faster than warm lazy cutting on
  `amort_active_050`.
- Repeated solves do not rescue all low-activity cases. On `amort_m200_d50`,
  scratch lazy cutting remains faster than cached compilation because the
  compiled model carries all 200 large cone blocks each solve.
- Warm cuts are not automatically better. On `amort_m200_d50`, carrying every
  cut creates a pool of 1767 cuts and is slower than both scratch cutting and
  compilation. A production hybrid needs aggregation or dropping.

The practical SOCP rule is therefore:

```text
one-shot + low activity + analytic oracle -> leave as oracle
repeated solves + moderate/high activity -> compile or partially compile
repeated solves + low activity + large blocks -> screen before compiling
```

## Decision-Rule Validation

Command:

```bash
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv --target core --out tmp/benchmarks/decision_rule_core.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv --target wall --out tmp/benchmarks/decision_rule_wall.csv
```

The validator fits a small ridge model on half the verified summary rows and
predicts compile-or-oracle winners on the other half. Features are structural:
family, `m`, `d`, active fraction, cone/block score proxies, oracle calls,
oracle iterations, and inner tolerance. Rows that fail final robust feasibility
are excluded by default.

| target | train accuracy | held-out accuracy | held-out misses |
|---|---:|---:|---|
| core uplift | 19/20 | 18/20 | `active_010`, `active_090` |
| wall uplift | 20/20 | 18/20 | `large`, `q_m20_d12` |

This is not yet a publication-grade predictor, but it changes the cost model
from prose into an executable artifact. The misses are also informative: they
fall in noisy small SOCP rows or in the old confounded quadratic scale row.

## Cost-Model Implications

The decision rule should compare an amortized compiled cost against a screened
oracle cost:

```text
compiled_cost =
    compiled_build_cost / expected_resolves
  + compiled_solver_cost(m, d, certificate_family)
  + compiled_modeling_cost / expected_resolves

oracle_cost =
    screening_cost
  + expected_rounds(active_fraction, cut_policy)
    * (master_solve_cost(active_atoms) + oracle_cost(d, delta(epsilon)))
```

The feasibility side condition is:

```text
delta(epsilon) <= epsilon
```

That condition is not cosmetic. Loose inner tolerances produce rows that are
fast and invalid. They must not be counted as oracle wins.

The strongest current predictors are:

1. `d` for S-lemma SDP blocks.
2. Active fraction for both SOCP and SDP classes.
3. Oracle type: analytic support functions versus numerical trust-region
   pessimizers.
4. Expected repeated solves and whether a cached parameterized compiled model
   is available.
5. Cut-pool policy for warm cutting planes.

## Hybrid Algorithm Consequence

The benchmark evidence points to activity-screened partial compilation:

1. Solve the nominal problem.
2. Pessimize once over all atoms.
3. Estimate near-active atoms, active fraction, and oracle cost at
   `delta(epsilon)`.
4. Compile atoms whose exact certificate is cheap under the cost model.
5. Leave the rest behind lazy oracle cuts.
6. Drop or aggregate stale cuts if warm cutting is used across repeated solves.
7. Re-screen if the active set changes materially.

This is where the theory and benchmarks connect. The paper's certificate
composition theorem is what makes the hybrid sound: mixing compiled exact atoms
with oracle-managed atoms preserves conservativeness or exactness per atom,
rather than relying on a global heuristic reformulation.

## Threats To Validity

- Solver choice matters. CLARABEL, SCS, and commercial conic solvers will change
  SDP block costs, warm-start behavior, and the modeling-vs-core split.
- CVXPY canonicalization is a large part of wall time in many rows. Direct cone
  emission or deeper CVXPY `Parameter` reuse could change practical wall-time
  conclusions.
- Several timings are still small. Median plus min/max are now written to CSV,
  but proper confidence intervals require more repetitions on controlled
  hardware.
- The SOCP cutting-plane baseline already uses the analytic support function.
  It is a strong, partially compiled baseline.
- The quadratic trust-region oracle is custom Python. A production low-level
  oracle could shift the crossover.
- Controlled generators are diagnostic. They establish axes in the cost model,
  not where real portfolio, regression, or DRO workloads sit on those axes.
- Warm-cut behavior is policy-dependent. The current warm baseline accumulates
  cuts and can become slower; aggregation and dropping need separate study.

## Suggested Paper Section Order

1. Quadratic fixed-activity crossover surface.
2. Activity dependence, using repaired quadratic activity and SOCP activity.
3. Tolerance coupling law.
4. Repeated-solve amortization.
5. Decision-rule validation.
6. Screened hybrid strategy and certificate soundness.

## Reproduction Commands

```bash
uv run python benchmarks/ellipsoid_support.py --repeat 5 --csv tmp/benchmarks/ellipsoid_smoke.csv
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3 --csv tmp/benchmarks/ellipsoid_scale_m200.csv
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 3 --csv tmp/benchmarks/ellipsoid_activity.csv
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --robust-tolerance-sweep --repeat 2 --csv tmp/benchmarks/ellipsoid_tolerance_law.csv --raw-csv tmp/benchmarks/ellipsoid_tolerance_law_raw.csv
uv run python benchmarks/ellipsoid_support.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/ellipsoid_amortization.csv
uv run python benchmarks/quadratic_ellipsoid.py --repeat 5 --csv tmp/benchmarks/quadratic_smoke.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite scale --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_scale.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite activity --repeat 3 --baseline eager --csv tmp/benchmarks/quadratic_activity_controlled.csv --raw-csv tmp/benchmarks/quadratic_activity_controlled_raw.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite grid --repeat 2 --baseline eager --csv tmp/benchmarks/quadratic_grid.csv --raw-csv tmp/benchmarks/quadratic_grid_raw.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv --target core --out tmp/benchmarks/decision_rule_core.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv --target wall --out tmp/benchmarks/decision_rule_wall.csv
```
