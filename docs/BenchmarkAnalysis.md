# Historical benchmark analysis

Generated: July 4, 2026

The [December validation study](benchmark_validation/README.md) supersedes
the timing methodology and decision-rule evaluation below for new runs.
The July scripts summed selected phases, omitted some cutting-plane setup,
and shared atoms with the nominal screen. Their suite split allowed the same
base data in training and testing under different names. The following tables
preserve the original paper measurements.

This document summarizes the July benchmark evidence for the residual
compiler prototype. The central thesis is now sharper than a raw speedup claim:
the compile-vs-oracle decision is instance-dependent along measurable axes:
block size, active fraction, oracle type, amortization, and tolerance.
These comparisons concern whole strategies. See the [mixed-workload
study](benchmark_validation/mixed/README.md) for per-atom choices in one
model and the [prior-art review](PriorArtSweep.md) for related systems.

The frozen CSV snapshot used by the paper is under
`docs/benchmark_artifacts/`, with run metadata and seeds in
`docs/benchmark_artifacts/README.md`. Fresh local reruns should write to
`tmp/benchmarks/`; that directory is ignored by git.

For the current public `CompiledModel.solve()` pipeline, including final
verification and unbounded-master recovery, see [HybridBenchmark.md](HybridBenchmark.md).
That separate benchmark records compilation/solve phases and compares cold
and reused oracle preparation; it does not replace the frozen paper evidence.

## Executive Summary

- The old quadratic activity table was confounded by a saturating generator. It
  has been replaced by a controlled generator where observed activity matches
  the target activity exactly. In that repaired suite, quadratic core uplift
  rises from `1.93x` at 25% active atoms to `4.47x` at 100% active atoms.
- The quadratic S-lemma suite now has a fixed-activity `m x d` grid. At 50%
  active atoms, the solver-core crossover is driven primarily by SDP block size
  `d`: core uplift is above `1.0x` for `d = 4, 8`, near parity around `d = 12`,
  and below `1.0x` at `d = 20`. Wall time remains below `1.0x` throughout this
  grid because CVXPY modeling overhead dominates these small SDP instances.
- The SOCP activity sweep says something precise: core timings are roughly at
  parity across the sweep. For analytic ellipsoid support oracles, wall-time
  loss is mostly the modeling layer and amortization is decisive.
- The requested-tolerance sweep turns the tolerance observation into a law:
  across requested robust tolerances from `1e-3` to `1e-7`, the largest verified
  inner oracle tolerance tracks the requested tolerance within a measured
  constant `c in [1, 2]`.
- The repeated-solve amortization runs are mixed in the right way. Cached
  compilation wins the 50% active SOCP workload and the quadratic `d = 8`
  workload. On low-activity `m200_d50`, carrying all warm cuts explodes, while
  dropping inactive cuts beats both full compilation and scratch cutting.
- The original leave-one-suite-out evaluation used pre-solve features and
  predicted 43/49 core-time winners and 40/49 wall-time winners. These figures
  measure transfer across suites that share some numerical problems.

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

All frozen runs used the project `uv` environment with Python 3.13.1, CVXPY
1.9.2, CLARABEL 0.11.1, NumPy 2.5.0, and scikit-learn 1.9.0. Timings are local
wall-clock timings, not controlled hardware benchmarks. Solver-core timings
come from CVXPY solver statistics and are useful mainly for separating conic
solve cost from Python/CVXPY canonicalization overhead.

## Quadratic Crossover Surface

Command:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite grid --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_grid.csv --raw-csv tmp/benchmarks/quadratic_grid_raw.csv
```

The grid holds observed activity at 50% while varying `m` and `d`. This removes
the confounding in the earlier `q_m12_d8` versus `q_m20_d12` comparison, where
`m`, `d`, and active fraction changed simultaneously.

Solver-core uplift:

| m \ d | 4 | 8 | 12 | 20 |
|---:|---:|---:|---:|---:|
| 6 | 2.37x | 1.49x | 1.11x | 0.66x |
| 12 | 2.40x | 1.44x | 0.87x | 0.61x |
| 20 | 2.64x | 1.12x | 0.99x | 0.52x |
| 40 | 2.38x | 1.06x | 0.79x | 0.49x |

Wall-time uplift:

| m \ d | 4 | 8 | 12 | 20 |
|---:|---:|---:|---:|---:|
| 6 | 0.89x | 0.84x | 0.85x | 0.77x |
| 12 | 0.68x | 0.65x | 0.61x | 0.58x |
| 20 | 0.54x | 0.51x | 0.50x | 0.46x |
| 40 | 0.44x | 0.42x | 0.39x | 0.36x |

Interpretation:

- The solver-core crossover is mostly a `d` effect. For all `m`, `d = 4` wins,
  `d = 8` is still favorable or near favorable, and `d = 20` loses.
- At fixed `d`, increasing `m` weakly hurts the comparison once `d >= 8`; the
  block-size story is dominant, but the number of emitted SDP blocks is not
  free.
- Wall time is below `1.0x` in this controlled grid because CVXPY modeling
  overhead dominates at these problem sizes and the controlled oracle is still
  relatively cheap.
- This supports the SDP-block story: emitted S-lemma blocks have a cubic block
  cost that becomes dominant as `d` grows, even inside one certificate class.

The older scale rows are still useful as a natural random instance check:

| case | m | d | comp | comp_core | cut | cut_core+orc | uplift | core_up | active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q_m12_d8 | 12 | 8 | 0.0307 | 0.0093 | 0.0620 | 0.0117 | 2.02x | 1.25x | 58% |
| q_m20_d12 | 20 | 12 | 0.0987 | 0.0636 | 0.0703 | 0.0164 | 0.71x | 0.26x | 40% |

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
| 25% | 25% | 1.11x | 1.93x | 6 | 428 |
| 50% | 50% | 1.03x | 2.26x | 5 | 738 |
| 75% | 75% | 0.91x | 2.81x | 4 | 931 |
| 100% | 100% | 1.38x | 4.47x | 5 | 1493 |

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
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --refined-tolerance-sweep --repeat 2 --csv tmp/benchmarks/ellipsoid_tolerance_refined.csv --raw-csv tmp/benchmarks/ellipsoid_tolerance_refined_raw.csv
```

For each requested robust feasibility tolerance `epsilon`, the harness sweeps
inner oracle tolerances and records the largest inner tolerance that passes a
final full pessimization check.

| requested epsilon | largest verified inner delta | delta / epsilon | first loose failing delta |
|---:|---:|---:|---:|
| 1e-3 | 1e-3 | 1.0 | 2e-3 |
| 1e-4 | 1e-4 | 1.0 | 2e-4 |
| 1e-5 | 2e-5 | 2.0 | 5e-5 |
| 1e-6 | 1e-6 | 1.0 | 2e-6 |
| 1e-7 | 1e-7 | 1.0 | 2e-7 |

This is the quantitative form of the tolerance-coupling claim:

```text
delta(epsilon) <= c * epsilon, with measured c in [1, 2]
```

The cost model must therefore price oracle work at the inner tolerance required
by the requested robust feasibility tolerance. In code, this is exposed as
`residopt.required_inner_tolerance(epsilon)`, and the `OracleCostEstimate`
already prices oracle cost as a function of tolerance through `log(1 / delta)`.
The conservative implementation rule remains `delta <= epsilon`; the refined
sweep shows that the empirical constant is close to one rather than a decade
artifact.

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
| 5% | 5% | 0.0676 | 0.0198 | 0.29x | 0.90x | 5 | 12 |
| 10% | 10% | 0.0758 | 0.0189 | 0.25x | 1.23x | 4 | 19 |
| 25% | 25% | 0.0851 | 0.0275 | 0.32x | 1.12x | 4 | 48 |
| 50% | 50% | 0.0682 | 0.0412 | 0.59x | 1.05x | 4 | 95 |
| 75% | 75% | 0.0706 | 0.0537 | 0.76x | 1.20x | 4 | 122 |
| 90% | 90% | 0.0716 | 0.0369 | 0.51x | 1.00x | 3 | 109 |

The key point is not a monotone wall-time curve. The key point is that
`core_up` sits in a narrow `0.90x` to `1.23x` band. Once CVXPY overhead is
excluded, compiled and cutting-plane methods are roughly the same speed for
exact SOCP atoms with analytic pessimizers at this scale. The compile decision
is therefore dominated by active fraction and amortization, not by conic
geometry alone.

The `m200_d50` row is the important one-shot counterexample:

| case | baseline | m | d | comp | cut | uplift | core_up | active | oracles | cuts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| m200_d50 | eager | 200 | 50 | 0.7869 | 0.3024 | 0.38x | 0.19x | 10% | 1200 | 319 |
| m200_d50 | lazy | 200 | 50 | 0.7724 | 0.2661 | 0.34x | 0.14x | 10% | 700 | 318 |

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
cutting planes, lazy cutting planes with carried warm cuts, and a drop-inactive
warm-cut policy.

| case | strategy | screen | total | median marginal | mean oracles | mean cuts | final cut pool |
|---|---|---:|---:|---:|---:|---:|---:|
| amort_active_050 | compiled_cached | 50% | 0.382 | 0.0060 | 0.0 | 0.0 | 0 |
| amort_active_050 | cut_scratch_lazy | 50% | 2.673 | 0.0526 | 299.0 | 93.5 | 0 |
| amort_active_050 | cut_warm_lazy | 50% | 0.932 | 0.0174 | 84.4 | 95.0 | 95 |
| amort_active_050 | cut_warm_drop_lazy | 50% | 0.521 | 0.0092 | 84.4 | 41.1 | 40 |
| amort_m200_d50 | compiled_cached | 100% | 22.400 | 0.4176 | 0.0 | 0.0 | 0 |
| amort_m200_d50 | cut_scratch_lazy | 100% | 16.019 | 0.3251 | 818.6 | 317.6 | 0 |
| amort_m200_d50 | cut_warm_lazy | 100% | 35.262 | 0.7317 | 517.7 | 1092.9 | 1767 |
| amort_m200_d50 | cut_warm_drop_lazy | 100% | 6.008 | 0.1065 | 617.0 | 111.6 | 18 |

Interpretation:

- Repeated solves make compilation clearly worthwhile when the SOCP active
  fraction is substantial: cached compilation is about 7.0x faster than scratch
  lazy cutting and about 2.4x faster than warm lazy cutting on
  `amort_active_050`.
- Repeated solves do not rescue full compilation on all low-activity cases. On
  `amort_m200_d50`, the cached compiled marginal solve is about the same scale
  as the one-shot solve, and full compilation still pays for all 200 large cone
  blocks each time.
- The nominal screen is conservative on the random `m200_d50` workload: it marks
  all atoms active, while the final robust solution has a much smaller active
  set. That is useful but also explains why the current decision rule overcalls
  compilation on some SOCP wall-time rows.
- Warm cuts are not automatically better. On `amort_m200_d50`, carrying every
  cut creates a pool of 1767 cuts and is slower than both scratch cutting and
  compilation.
- The drop-inactive policy is the important new row. It reduces the `m200_d50`
  final cut pool from 1767 to 18 and total time from 35.3s to 6.01s. This is
  the empirical basis for making the hybrid screen lazy and cheap.

The practical SOCP rule is therefore:

```text
one-shot + low activity + analytic oracle -> leave as oracle
repeated solves + moderate/high activity -> compile or partially compile
repeated solves + low activity + large blocks -> screen and drop stale cuts
```

## Quadratic Amortization

Command:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/quadratic_amortization.csv
```

This is the SDP analogue of the SOCP amortization run, using the fixed-activity
`q_amort_m12_d8` workload where compilation is favorable on solver-core time.

| case | strategy | screen | total | median marginal | mean oracles | mean oracle iterations | mean cuts | final cut pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q_amort_m12_d8 | compiled_cached | 50% | 0.150 | 0.0026 | 0.0 | 0.0 | 0.0 | 0 |
| q_amort_m12_d8 | cut_scratch_lazy | 50% | 0.699 | 0.0138 | 34.0 | 682.4 | 13.0 | 0 |
| q_amort_m12_d8 | cut_warm_lazy | 50% | 0.230 | 0.0045 | 12.4 | 191.4 | 13.0 | 13 |
| q_amort_m12_d8 | cut_warm_drop_lazy | 50% | 0.179 | 0.0034 | 12.4 | 195.2 | 6.1 | 6 |

Cached compilation wins the repeated quadratic workload by `4.67x` over
scratch lazy cutting and `1.20x` over the drop-inactive warm-cut policy. This
matters because the one-shot wall-time grid is below parity: amortization turns
the core crossover into a practical wall-clock win when the SDP block size is
still on the favorable side of the surface.

## Decision-Rule Validation

Command:

```bash
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target core --out tmp/benchmarks/decision_rule_core_apriori_loso.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target wall --feature-set wall --out tmp/benchmarks/decision_rule_wall_features_loso.csv
```

The validator now fits a scikit-learn `StandardScaler + Ridge` model under
leave-one-suite-out validation. The default feature set is deployable before
running a full cutting-plane baseline: certificate family, `m`, `d`, screened
active fraction, cone/block score proxies, and expected resolves. It does not
use oracle calls, oracle iterations, inner tolerance, or any other post-hoc
baseline counters unless explicitly run with `--feature-set leaky`.

For wall-time prediction, `--feature-set wall` adds deployable proxies for
CVXPY modeling/setup overhead, amortized cone construction, and the candidate
cut policy (`lazy`, `scratch`, `warm`, `drop`). The ridge penalty default is
`1.0`, which was more stable than the previous under-regularized `1e-3` on the
leave-one-suite-out split.

Amortization CSVs are synthesized into compile-vs-cut rows before validation,
so the repeated-solve cases are part of the held-out accuracy. Rows that fail
final robust feasibility are excluded by default.

| target | held-out accuracy | lowest-accuracy held-out folds | representative misses |
|---|---:|---|---|
| core uplift | 43/49 (88%) | `quadratic_scale` 1/2, `quadratic_amortization` 2/3 | `q_m20_d12`, `q_grid_m20_d8`, `q_amort_m12_d8` |
| wall uplift | 40/49 (82%) | `quadratic_activity_controlled` 1/4, `ellipsoid_amortization` 4/6 | `active_090`, `q_active_050`, `amort_m200_d50` |

The wall model improved on this split with modeling-overhead and cut-policy
features. It still struggled on the quadratic activity rows and the conservative
`m200_d50` screen. Three base problems also appeared in other suites.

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
delta(epsilon) <= c * epsilon, with a conservative implementation at c = 1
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

This is exposed as `ResidualCompiler.compile_screened_problem`.
It solves the nominal problem, records `ScreenedAtom` diagnostics, and plans
nominally active atoms before constructing their conic constraints. Inactive or
expensive atoms remain in `CompiledModel.oracle_atoms`. `CompiledModel.solve`
now runs the outer cutting-plane loop and verifies all original atoms, including
quadratic atoms, before returning a robust solution. Unbounded nominal screens
fall back to planning without an activity estimate. Unbounded masters can be
recovered by compiling eligible deferred exact atoms within the configured
certificate policy and cone-size cap. See the [verified solve guide](guides/solves.md) for recovery controls and
the separate `solve_report` contract.

The frozen tables above describe the original implementation. Current benchmark
runs include `solve_master()` and independent final verification within one
elapsed interval. The
quadratic benchmark now shares the library's general ellipsoid oracle and
primal-dual stopping check, so new timings and iteration counts may differ.
Fresh summaries include `compiled_final_feasible_rate`; the validator requires
successful verification of both strategies and rejects missing nominal-screen
features. Historical summaries without the new feasibility evidence are excluded
with a warning rather than treated as verified.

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
- Warm-cut behavior is policy-dependent. Carrying all cuts can become slower;
  the current drop-inactive policy is deliberately simple and needs comparison
  against aggregation and more principled cut aging.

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
