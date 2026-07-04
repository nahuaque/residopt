# Benchmark Analysis

Generated: July 4, 2026

This document summarizes the current benchmark evidence for the residual
compiler prototype. The benchmarks are diagnostic rather than final performance
claims. They are intended to answer three questions:

1. When exact residual compilation is available, does it remove a meaningful
   oracle layer?
2. When does compilation lose, and what predicts the crossover?
3. Which timings are algorithmic and which are modeling-layer overhead?

The raw CSV outputs for the runs below were written under `tmp/benchmarks/`.
That directory is ignored by git; rerun the commands in this document to
regenerate them.

## Metrics

The benchmark tables use the following conventions.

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

The final feasibility check is a full pessimization pass over all robust atoms.
Rows marked `inner_verified_final_infeasible` are cases where the oracle loop
stopped according to its own inner tolerance but failed the requested robust
feasibility tolerance.

## Environment

All runs used the project `uv` environment and CLARABEL through CVXPY. The
measurements are local wall-clock timings, not controlled hardware benchmarks.
The solver-core timings come from CVXPY solver statistics and are useful mainly
for separating conic solve cost from Python/CVXPY canonicalization overhead.

## SOCP Ellipsoid Support Benchmarks

Command:

```bash
uv run python benchmarks/ellipsoid_support.py --repeat 5 --csv tmp/benchmarks/ellipsoid_smoke.csv
```

These instances use robust linear ellipsoidal constraints. The compiled model
uses exact SOCP support-function certificates. The cutting-plane baseline uses
an analytic ellipsoid support oracle, so this is a strong baseline: it is not
solving a generic inner optimization problem.

| case | baseline | m | d | comp | cut | uplift | core_up | iters | oracles | cuts | active | max residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | eager | 8 | 4 | 0.0089 | 0.0326 | 3.65x | 6.03x | 7 | 56 | 28 | 50% | 3.59e-06 |
| medium | eager | 24 | 6 | 0.0228 | 0.1213 | 5.31x | 5.36x | 11 | 264 | 84 | 29% | 7.98e-06 |
| large | eager | 48 | 8 | 0.0495 | 0.0791 | 1.61x | 1.56x | 6 | 288 | 90 | 27% | 9.31e-06 |
| m200_d50 | eager | 200 | 50 | 0.8129 | 0.2978 | 0.37x | 0.18x | 6 | 1200 | 319 | 10% | 2.04e-06 |
| m200_d50 | lazy | 200 | 50 | 0.7801 | 0.2849 | 0.36x | 0.14x | 6 | 700 | 318 | 10% | 2.03e-06 |

Scale command:

```bash
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3 --csv tmp/benchmarks/ellipsoid_scale_m200.csv
```

### Interpretation

The smoke cases show compilation removing the repeated oracle layer and winning
on both wall time and solver-core time. The `large` row is much weaker than the
`medium` row because only 13 of 48 robust constraints are active. The
cutting-plane method pays for 90 cuts, not 48 full SOCP cone blocks carried
through every interior-point iteration.

The `m200_d50` row is the important counterexample. Exact SOCP compilation loses
substantially:

- Active fraction is only 10%.
- The compiled SOCP carries all 200 lifted cones and 200 `q_i` systems.
- The lazy baseline reduces oracle calls from 1200 to 700 without changing the
  final active set or feasibility.
- The loss is not only CVXPY overhead. For the lazy row, `comp_core` is 0.3690s
  while `cut_core+orc` is 0.0526s.

This supports the revised cost-model thesis: compilation pays for the full
uncertainty structure; oracle methods pay mostly for discovered active
structure. Active-set fraction is therefore a first-order predictor even inside
the SOCP class.

## SOCP Tolerance Coupling

Command:

```bash
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --tolerance-sweep --repeat 3 --csv tmp/benchmarks/ellipsoid_tolerance.csv
```

| inner tolerance | cut | uplift | iters | oracles | cuts | final residual | feasible | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1e-06 | 0.1199 | 2.49x | 8 | 384 | 112 | 7.36e-07 | 100% | verified |
| 1e-05 | 0.0809 | 1.61x | 6 | 288 | 90 | 9.31e-06 | 100% | verified |
| 1e-04 | 0.0599 | 1.22x | 5 | 240 | 72 | 8.69e-05 | 0% | inner_verified_final_infeasible |
| 1e-03 | 0.0262 | 0.54x | 3 | 144 | 50 | 7.45e-04 | 0% | inner_verified_final_infeasible |

### Interpretation

This is the clearest support for the tolerance-coupling claim. Loose inner
tolerances make the cutting-plane loop look faster, but the returned points fail
the final robust feasibility check. The method reports convergence relative to
its inner oracle tolerance, yet the robust residual is above the requested
`1e-5` tolerance.

For this case, the largest swept inner tolerance that passes final feasibility is
`1e-5`. A practitioner using oracle cuts must either couple inner tolerance to
outer robust feasibility or accept silent robust constraint violation.

## Controlled SOCP Active-Fraction Sweep

Command:

```bash
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 3 --csv tmp/benchmarks/ellipsoid_activity.csv
```

The activity suite uses curved disk constraints in a shared subspace so the
observed active fraction follows the target fraction. The default baseline adds
all violated cuts per round.

| target active | observed active | comp | cut | uplift | core_up | iters | cuts | final residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 5% | 0.0698 | 0.0196 | 0.28x | 0.86x | 5 | 12 | 3.83e-06 |
| 10% | 10% | 0.0652 | 0.0181 | 0.28x | 1.17x | 4 | 19 | 8.80e-06 |
| 25% | 25% | 0.0831 | 0.0260 | 0.33x | 1.03x | 4 | 48 | 4.05e-09 |
| 50% | 50% | 0.0681 | 0.0403 | 0.59x | 1.04x | 4 | 95 | 2.12e-09 |
| 75% | 75% | 0.0689 | 0.0524 | 0.76x | 1.20x | 4 | 122 | 3.87e-07 |
| 90% | 90% | 0.0712 | 0.0360 | 0.51x | 0.96x | 3 | 109 | 8.12e-06 |

### Interpretation

The wall-time curve has the expected direction for most of the range: as active
fraction rises, the cutting-plane master accumulates more cuts and the advantage
of the oracle baseline shrinks. However, this is not yet a strong crossover
curve. The analytic ellipsoid support oracle is cheap and the all-cuts baseline
converges in only 3 to 5 rounds. In this class, the cutting-plane method is
already exploiting the same support-function structure that the compiler would
emit.

This suite is useful for cost-model diagnostics, not for a generic speedup
claim. It says that for exact SOCP atoms with cheap analytic pessimizers, full
compilation should be selected only when expected active fraction and repeated
solve amortization justify paying for all lifted cone blocks.

## Quadratic S-Lemma SDP Benchmarks

Command:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --repeat 5 --csv tmp/benchmarks/quadratic_smoke.csv
```

These instances use quadratic uncertain payloads over ellipsoids. The compiled
model uses the S-lemma SDP certificate. The cutting-plane baseline uses a
numerical trust-region pessimizer, recorded by `oracle_it`.

| case | baseline | m | d | comp | cut | uplift | core_up | iters | oracle_it | cuts | active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q_small | eager | 3 | 4 | 0.0078 | 0.0303 | 3.96x | 5.42x | 8 | 819 | 20 | 100% |
| q_medium | eager | 6 | 6 | 0.0137 | 0.0365 | 2.65x | 2.74x | 8 | 1615 | 24 | 50% |

Scale command:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite scale --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_scale.csv
```

| case | m | d | comp | comp_core | cut | cut_core | cut_oracle | uplift | core_up | oracle_it | active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q_m12_d8 | 12 | 8 | 0.0316 | 0.0097 | 0.0662 | 0.0042 | 0.0081 | 2.07x | 1.30x | 3226 | 58% |
| q_m20_d12 | 20 | 12 | 0.1039 | 0.0656 | 0.0719 | 0.0050 | 0.0119 | 0.72x | 0.26x | 4735 | 40% |

Activity command:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite activity --repeat 3 --baseline eager --csv tmp/benchmarks/quadratic_activity.csv
```

| case | target active | observed active | comp | cut | uplift | core_up | iters | oracle_it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q_active_025 | 25% | 25% | 0.0183 | 0.0557 | 2.97x | 3.21x | 12 | 3110 |
| q_active_050 | 50% | 38% | 0.0182 | 0.0311 | 1.71x | 2.14x | 7 | 1933 |
| q_active_075 | 75% | 50% | 0.0181 | 0.0417 | 2.31x | 2.43x | 8 | 2174 |
| q_active_100 | 100% | 50% | 0.0179 | 0.0451 | 2.51x | 2.89x | 8 | 2172 |

### Interpretation

The quadratic suite is the first benchmark where the oracle baseline is not just
a closed-form support evaluation. The trust-region pessimizer performs hundreds
to thousands of secular iterations. This changes the comparison:

- For small SDP blocks, compilation wins on wall time and core time.
- At `q_m12_d8`, compilation still wins, but less decisively.
- At `q_m20_d12`, compilation loses. The compiled core time jumps to 0.0656s,
  while the cutting-plane core plus oracle time is roughly 0.0169s.

This is the desired crossover behavior. The same certificate class can be either
the right choice or the wrong choice depending on block size, active fraction,
oracle cost, and expected cut rounds.

## Cost-Model Implications

The current evidence supports a cost model with at least these inputs:

1. `m`: number of robust atoms.
2. `d`: uncertainty dimension or cone/PSD block size per atom.
3. Estimated active fraction, preferably from a nominal solve plus one
   pessimization pass.
4. Expected cutting-plane rounds.
5. Oracle type and cost: closed-form support, numerical trust-region, transport
   inner problem, etc.
6. Modeling amortization: one-shot solve versus repeated solves with cached or
   parameterized models.
7. Certificate acceptability: exact, upper envelope, relaxation, or oracle.

A simple first decision rule should compare:

```text
compiled_core_cost + amortized_compiled_modeling_cost
```

against:

```text
expected_rounds * (screened_atoms * oracle_cost + master_solve_cost)
```

with a feasibility constraint that oracle tolerance must be tight enough to
certify the requested robust tolerance. This rule should be applied per atom
family or per screened group of atoms, not globally.

## Algorithmic Consequence

The most promising hybrid is activity-screened partial compilation:

1. Solve the nominal problem.
2. Pessimize once over all atoms.
3. Estimate near-active atoms and active fraction.
4. Compile atoms whose exact conic certificate is cheap enough under the cost
   model.
5. Leave the rest behind lazy oracle cuts.
6. Switch strategies if the active set grows beyond the predicted crossover.

This is different from a split based only on cone type. Exact SOCP atoms can be
left as oracles when active fraction is low and the oracle is analytic. Exact
SDP atoms can be compiled when the numerical oracle is expensive and the blocks
are small.

## Threats To Validity

- Timings are local and small-scale. They should not be reported as hardware
  independent.
- CVXPY canonicalization is a large part of wall-clock time in many compiled
  rows. Direct CLARABEL emission or CVXPY `Parameter` reuse could change the
  wall-time picture.
- The SOCP cutting-plane baseline already uses the analytic support function.
  It is therefore a strong, partially compiled baseline.
- The quadratic trust-region oracle is custom Python and may not represent a
  production-quality low-level implementation.
- Generated instances do not establish where real portfolio, regression, or DRO
  workloads sit on the active-fraction axis.
- Repeated-solve amortization is not yet measured. This matters for DRO and
  production robust modeling workflows.

## Next Experiments

1. Repeated-solve amortization: same robust structure, 50 perturbed data vectors,
   comparing cached compiled models, cutting-plane from scratch, and cutting
   with warm cuts.
2. Direct cone or parameterized CVXPY emission to remove or amortize
   canonicalization overhead.
3. Larger quadratic grid over `m`, `d`, and active fraction to estimate the SDP
   crossover surface.
4. A real-data family, such as robust regression on a public dataset or a
   Fama-French portfolio instance, to anchor active fractions in practice.
5. A numerical Wasserstein or sample-based inner supremum benchmark, where the
   oracle is more expensive than an ellipsoid norm.

## Reproduction Commands

```bash
uv run python benchmarks/ellipsoid_support.py --repeat 5 --csv tmp/benchmarks/ellipsoid_smoke.csv
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --tolerance-sweep --repeat 3 --csv tmp/benchmarks/ellipsoid_tolerance.csv
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3 --csv tmp/benchmarks/ellipsoid_scale_m200.csv
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 3 --csv tmp/benchmarks/ellipsoid_activity.csv
uv run python benchmarks/quadratic_ellipsoid.py --repeat 5 --csv tmp/benchmarks/quadratic_smoke.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite scale --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_scale.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite activity --repeat 3 --baseline eager --csv tmp/benchmarks/quadratic_activity.csv
```
