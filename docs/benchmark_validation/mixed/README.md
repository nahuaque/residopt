# Choosing strategies within a mixed model

This comparison pins the quadratic SDP from 0.2.0. See the [spectral
comparison](../spectral/README.md) for the same problems with SOCP available.

Can a cost rule improve on a fixed size threshold when cheap and expensive
constraints share one master? On 16 new synthetic problems, calibration
reduced the sum of median workload times by **39.9% without screening** and
**12.3% with screening**, relative to the corresponding size rule.

| Strategy | Sum of 16 medians | Initially compiled |
| --- | ---: | --- |
| Full compilation | 7.031 s | All atoms |
| Lazy cuts | 1.269 s | None |
| Fixed size rule | 1.588 s | Cone score at most 3,376 |
| Calibrated | 0.954 s | Per-atom choice without screening |
| Screened size rule | 1.146 s | Nominally active atoms within the size limit |
| Screened calibrated | 1.005 s | Per-atom choice on nominally active atoms |

The screened calibrated plan beat both full compilation and lazy cuts
on 10 problems. On its worst miss, seed 12010, it took 277 ms against
64 ms for lazy cuts (4.32×). On that same problem, skipping screening
let the selector defer all four quadratic atoms and finish in 36 ms.

Only three screened workloads changed compiled counts between the size
rule and calibration. All three used four solves. Without screening,
five workloads changed counts. Small timing differences on identical
plans can reflect noise. Each configuration uses one seed on one machine.
The results support testing the opt-in selector on the intended workload.

## What this comparison measures

Each problem has four linear ellipsoid, four budget and four quadratic
ellipsoid constraints. All have exact rewrites available. The comparison
measures the cost of choosing and enforcing a plan. It cannot isolate
the benefit of rejecting an unsafe rewrite.

- Uncertainty dimensions range from 6 to 20 in steps of two. At each
  dimension one problem has 3 decision variables, half the constraints
  generated tight and 4 solves. Another has 6 variables, three quarters
  tight and 10 solves. These three factors vary together. Seeds 12001–12016
  give distinct problem hashes disjoint from the [selector calibration
  and holdout sets](../selector/README.md).
- The fixed rule minimizes summed workload medians on the 144 quadratic
  calibration comparisons over the observed dimensions and zero. The
  cutoff is 14, equivalent to a cone score of `(14 + 1)^3 + 1 = 3376`
  for a quadratic counterpart. Every LP and SOCP here falls below it.
  The calibrated selector uses its shipped coefficients and 1.5 threshold.
- Six fresh trials per strategy per problem rotate the starting position.
  All arms use the [public solver benchmark](../../HybridBenchmark.md)
  with CLARABEL, robust tolerance `1e-5`, solver tolerances `1e-7` and all
  cuts retained. Timing includes model construction, optional screening,
  parameter updates, solver rounds, checks and report capture. Input
  generation is outside the timer. Lazy cuts reuse scenarios and prepared
  oracles across solves.
- All 576 trials and 4,032 solves verified without recovery. The largest
  residual upper bound was `9.916e-6`. The largest absolute objective
  difference against the paired full solve was `2.767e-5`, below the
  separate `1e-4` objective agreement limit.

## Reproduction

The [saved CSV](summary.csv) records seconds per workload (median of six
trials) and initial compiled counts. The measurements used the solver
and harness at `eead865` on December 13, 2026 with macOS arm64, Python
3.13.1, CVXPY 1.9.2, CLARABEL 0.11.1, NumPy 2.5.0 and SciPy 1.18.0.
Thread-count environment variables were unset.

Run the following from the repository root with a new output directory.

```bash
uv run python benchmarks/mixed_workloads.py --output tmp/benchmarks/mixed
```

The script saves environment details and source hashes in `meta.json`,
raw trials in `mixed_<seed>.json` and the complete table in `summary.csv`.
It rejects failed verification, recovery, missing repeats or excessive
objective gaps before reporting aggregate timings. For a check of the
published numbers without retiming, run
`uv run pytest -q tests/test_mixed_workloads.py`.
