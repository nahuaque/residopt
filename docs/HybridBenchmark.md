# Public solver benchmark and oracle preparation

This benchmark exercises `CompiledModel.solve()` with robust verification
enabled. The September 10, 2026 comparison measures the original caching
change. A December 13 follow-up measures the revised numerical checks.
The [standalone validation study](benchmark_validation/README.md) and
frozen paper artifacts remain separate.
The [calibrated selector study](benchmark_validation/selector/README.md)
uses this harness to compare planning policies on repeated solves.
The [mixed-workload study](benchmark_validation/mixed/README.md) compares
the calibrated policy with a fixed size rule, full compilation and lazy
cuts on new problems that combine three constraint families.

## Running the benchmark

The current harness defaults to automatic quadratic formulation selection
and [spectral batching](benchmark_validation/batching/README.md).
Pass `--formulation sdp` for the historical runs below or
`--formulation socp --no-batch-spectral` for individual spectral constraints.
Trial records include the requested policy, proposed quadratic templates
and the initial groups of atom IDs emitted together.

```bash
uv run python benchmarks/hybrid_solver.py --suite all --repeat 3 --workload-size 3 --output tmp/benchmarks/hybrid.json
```

Use `--suite smoke`, `--suite scale`, or `--suite recovery` for a subset;
`--case quadratic_d24` selects one named case within the selected suite.
`--solver` selects the CVXPY solver; it must support the cones required by the
chosen cases and any recovery. The recorded comparison uses CLARABEL.

The default comparison uses three strategies.

- **full**: force exact compilation of every atom.
- **oracle**: initially defer every atom and add scenario cuts.
- **hybrid**: use the default cost policy and nominal screening to select atoms.

All three call the public verified solve method. The oracle and hybrid arms
retain its normal unbounded-master recovery, so they may promote deferred atoms
to exact constraints. Initial/final compiled counts and each solve's recovery
record make that change explicit. In the recovery case, the nominal problem is
unbounded, but the robust problem has a finite optimum.

Each strategy gets fresh atom objects and the same seeded numerical data and
objective parameter updates. Data generation is outside the timer; atom
construction, screening, model compilation, solves, and final verification are
inside it. Generation never queries the oracles, so caches start cold. The
model, cuts, and prepared oracle data are reused within a trial's parameter
workload. Screening runs once. Repeats start fresh, and execution order rotates
across strategies. Timing trials run sequentially.

Since schema version 2, separate random streams generate targets and atom data.
Increasing `--workload-size` preserves every atom and all earlier targets.
The JSON records the generator as `independent-target-and-atom-streams`.
The historical comparisons below used version 1 with a fixed workload of
three. Its single random stream generated different atom data when the
workload length changed. Rerun both sides with the same generator for new comparisons.

JSON contains raw solve reports, objective/solution gaps against the verified
full-compilation reference, phase timings, oracle counters, package versions,
source and harness hashes, seeds, dimensions, and thread environment settings.
Failed trials stay in the output, produce a nonzero CLI exit, and contribute to
the failure count. Timing medians include successful trials only; a group with
no successes has null medians. Agreement gaps are diagnostics, separate from
the feasibility verification that determines trial success.

## Comparing cut retention

```bash
uv run python benchmarks/hybrid_solver.py --compare-cut-pools --suite all --repeat 4 --workload-size 20 --output tmp/benchmarks/pool-final.json
```

This comparison keeps full compilation as the reference and runs three
initially deferred strategies. `oracle` retains all cuts, `oracle_latest`
keeps the newest one per atom, and `oracle_reset` clears all scenario cuts
at the next solve. All three reuse prepared atoms and leave duplicate
suppression off to isolate retention. Every arm verifies the original atoms
and master constraints. Four repeats put each strategy first once per case.

Schema version 3 records the policy and each solve's retained, discarded,
added and skipped duplicate counts. `peak_cut_pool` is the maximum of
`cuts_retained + cuts_added` across a trial's solves. New cuts stay until the
next call, so even the reset strategy can have a large peak. `warm_seconds`
measures the complete sequence after the first solve, including parameter
updates and report capture. It is null for a single solve or an incomplete
trial. Summary counts for rounds, additions, discards and skipped duplicates
are medians of trial totals.

### Local results on December 13, 2026

The table gives median milliseconds per 20-solve workload including cold
setup, plus peak scenario counts for the two retention policies. The run used
Python 3.13.1, CVXPY 1.9.2 and CLARABEL 0.11.1 on macOS arm64.

| Case | Full | All | Latest | Reset | Peak with all | Peak with latest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ellipsoid, d=8 | 35.7 | 24.3 | 24.1 | 143.8 | 7 | 7 |
| Quadratic, d=8 | 207.1 | 107.5 | 227.8 | 484.2 | 27 | 12 |
| Mixed, d=8 | 196.1 | 35.0 | 48.9 | 196.9 | 8 | 7 |
| Ellipsoid, d=64 | 1044.0 | 887.4 | 479.8 | 635.7 | 228 | 36 |
| Quadratic, d=24 | 9298.1 | 1403.3 | 581.1 | 706.3 | 171 | 24 |
| Mixed, d=24 | 6577.3 | 561.9 | 424.3 | 620.8 | 98 | 17 |
| Unbounded nominal | 15.9 | 16.6 | 16.1 | 16.4 | 0 | 0 |

All 112 trials verified all 2,240 solves. The largest residual upper bound
was `9.94e-6` at tolerance `1e-5`. Across all comparisons with full compilation,
the largest absolute objective gap was `2.09e-5` and the largest Euclidean
solution gap was `2.35e-3`.

Keeping the newest cut per atom reduced wall time by 46% on the large
ellipsoid, 59% on the large quadratic and 24% on the large mixed case.
Smaller masters outweighed the extra solver calls on those workloads.
On the small quadratic, rounds rose from 34 to 64 and wall time more than
doubled. The small mixed case also slowed down. Each case uses a single
seeded problem, so these results support testing retention on the intended
workload. The public solver continues to retain all cuts by default.

## Reading the timings

`CompiledModel.compilation_timing` covers the compiler call. Its nominal solve
and screening oracle times are subsets of its total. A trial's `build_seconds`
also includes constructing the atoms, objective, and compiler.

`SolveReport.timing` records disjoint wall-clock phases for master solves,
oracles, cut selection and construction including master rebuilds, recovery compilation, and master
constraint checks. `overhead_seconds` is the remaining solve time. Two diagnostic
fields overlap those phases:

- `solver_core_seconds` is reported by the numerical solver and is already
  included in master time. It is null if any master call omits it.
- `final_verification_seconds` is the last complete oracle pass with no new
  cuts plus the master constraint check. It is already included in oracle and
  constraint-check time. Earlier oracle calls remain in `oracle_seconds`.

Per-atom `oracle_stats` count calls, reported oracle iterations, and elapsed
time, including attempted calls that raise. Each solve gets a fresh snapshot;
screening time is recorded separately in compilation diagnostics. Summary
`oracle_seconds` includes screening, whereas summary `oracle_calls` counts
solve-loop calls only. Scalar `total_seconds` includes the full trial, including
report capture and parameter updates; it is not the sum of overlapping fields.

## Current cache implementation

Ellipsoid atoms use the unit-ball shape `A = C / rho` and cache its LU
factorization on the first oracle call. Each query forms `S @ x + s0` in the
original coordinates, recomputes rows with substantial cancellation using
compensated arithmetic, then solves the transposed system. Transforming the
columns and offset separately can lose significant digits before they cancel.
Quadratic atoms also cache `A^-T H A^-1` and its eigendecomposition.
Each query checks the scenario against the ellipsoid and compares its value
in the original coordinates with the value computed on the unit ball.

Built-in atom fields and numerical data are immutable. Construction takes its
own copy of caller arrays, and immutable buffers prevent writes from being
re-enabled. Use `dataclasses.replace` for data changes and compile a model with
the replacement. Copies and restored serialized atoms validate/freeze their
data and start without prepared caches. This prevents cached factors from
silently becoming inconsistent with an atom's source data.

## Verification follow-up on December 13, 2026

The default three-strategy command was run locally on commit `5abb329` and again with the
revised checks. Both runs verified all 63 trials (189 solves), added 336 cuts
and reported a maximum residual upper bound of `9.06e-6` at tolerance `1e-5`.
The largest absolute change in a paired objective was `6.22e-15`.

The extra transpose solves and checks added work. These are local medians in
milliseconds for three repeats of the oracle strategy, including all three
solves per trial. Timing differences also include run-to-run variation.

| Case | Oracle before | Oracle revised | Total before | Total revised |
| --- | ---: | ---: | ---: | ---: |
| Ellipsoid, d=64 | 5.06 | 8.62 | 47.47 | 48.50 |
| Quadratic, d=24 | 18.16 | 20.52 | 107.93 | 112.92 |
| Mixed, d=24 | 4.70 | 6.64 | 27.89 | 32.94 |

## Historical caching comparison on September 10, 2026

The cached implementation measured below stored the transformed affine map
`C^-T [S, s0]` as well as the factorization of `C`. The current implementation
has removed that affine cache.

The saved [summary and provenance](hybrid_benchmark_summary.json) contains all
21 case/strategy groups before and after caching. Each run has 63 verified
trials and 189 verified parameter solves: seven cases, three strategies, three
repeats, and a workload of three solves. The maximum reported residual was
`9.06e-6`, within the requested `1e-5` robust tolerance. Both runs added 336 cuts.
The maximum before/after objective change was `4.0e-15`; the largest objective
gap between strategies was `2.30e-5`, and the largest solution-vector gap was
`1.90e-3`.

The table shows median milliseconds per trial for the oracle arm, including
cold preparation. Total time includes the full three-solve workload.

| Case | Oracle before | Oracle cached | Total before | Total cached |
| --- | ---: | ---: | ---: | ---: |
| Ellipsoid, d=8 | 0.59 | 0.86 | 6.26 | 7.25 |
| Ellipsoid, d=64 | 10.01 | 5.25 | 56.44 | 53.62 |
| Quadratic, d=8 | 13.38 | 12.10 | 72.16 | 70.18 |
| Quadratic, d=24 | 30.37 | 20.03 | 132.12 | 119.31 |
| Mixed, d=8 | 2.30 | 2.32 | 10.75 | 9.56 |
| Mixed, d=24 | 7.06 | 5.10 | 33.56 | 31.25 |
| Unbounded nominal | 0.23 | 0.24 | 5.09 | 4.74 |

On these larger cases, oracle time fell about 48% for ellipsoids, 34% for
quadratics, and 28% for mixed atoms. The larger quadratic case's total time
fell about 10%. Tiny ellipsoid cases regress: preparation and immutable-data
overhead can cost more than they save with a short workload. Small recovery
and mixed-case total-time differences should not be attributed to oracle
caching when their oracle time is essentially unchanged.

Conic solving still dominates the compiled quadratic cases. For d=24, full
compilation took about 1.72 seconds before and 1.74 seconds after; hybrid took
0.835 seconds before and 0.822 seconds after. The default policy remains a
heuristic. These results support later calibration of that policy but do not
justify replacing it with a rule derived from these few cases.

Measurements used macOS arm64, Python 3.13.1, NumPy 2.5.0, SciPy 1.18.0,
CVXPY 1.9.2, and Clarabel 0.11.1. Thread-count environment variables were unset.
These are local three-repeat measurements without confidence intervals, not a
portable speed guarantee. An earlier measurement pass showed the same larger
case oracle reductions (44% ellipsoid, 33% quadratic), with smaller total gains.

The uncached baseline was captured before adding factor/eigensystem reuse;
both implementations used identical timing instrumentation and benchmark
workloads. Full local reports are in `tmp/benchmarks/hybrid_uncached_final.json`
and `tmp/benchmarks/hybrid_cached_final.json`; the local uncached source snapshot
is in `tmp/benchmarks/uncached_source/`. Those temporary files are ignored by
Git. The checked-in summary preserves their aggregate results and source hashes.
