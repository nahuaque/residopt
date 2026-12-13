# Benchmark validation on unseen problems

The [batching study](batching/README.md) measures joint CVXPY assembly and
tests a local timing profile on repeated Halm fits. The
[spectral study](spectral/README.md) compares individual quadratic SOCPs
with SDP and retained cuts. The earlier quadratic studies use the SDP.

For repeated solves, see the [public compiler selector](selector/README.md)
and the [standalone wall-time predictor](workloads/README.md). Each has
separate calibration and holdout workloads. The nine CSVs and results below
remain the baseline for the original predictor.

On December 13, 2026 the predictor picked the faster strategy in **38 of 49
wall-time comparisons** on unseen problems. Those choices cost **32.09% more**
in aggregate than choosing the faster verified strategy in each pair.
Two misses on the same 50-solve workload account for 14.71 of the 15.39 extra
seconds. Accuracy alone understates the cost of those mistakes.

The nine summary CSVs in this directory contain the inputs for both splits.
They cover 34 distinct numerical problems, 176 paired single-solve trials
and 12 workloads of 50 solves each. All 49 comparisons passed final checks on
both sides. The production compiler's strategy policy is unchanged.

| Target and features | Held out | Correct pairs | Fastest total | Excess time | Excess fraction |
| --- | --- | ---: | ---: | ---: | ---: |
| Wall, wall features | Base problem | 38/49 (77.6%) | 47.954 s | 15.389 s | 32.09% |
| Wall, wall features | Suite | 35/49 (71.4%) | 47.954 s | 14.944 s | 31.16% |
| Core, a priori features | Base problem | 45/49 (91.8%) | 12.841 s | 0.200 s | 1.56% |
| Core, a priori features | Suite | 40/49 (81.6%) | 12.841 s | 0.231 s | 1.80% |

Each row compares compilation with one specified cut policy. The same
compiled time can therefore enter several pairs. The totals sum those
comparisons and should not be read as the time to run the experiment.
A correct choice costs zero extra seconds. A wrong choice costs the difference
between the two measured times. The excess fraction divides the sum of those
differences by the sum of the pairwise minimum times. Either choice wins a tie.

The most expensive miss was on [amort_m200_d50](ellipsoid_amortization.csv).
The model picked cached compilation (19.399 s) over carrying forward the latest
cut for each active atom (6.750 s). It also picked compilation over rebuilding
cuts from scratch (17.335 s). Core time excludes much of the modeling work,
so it answers a different question from elapsed time.

## Reproduce the validation

Run these commands from the repository root. They use the saved timings and
write row-level predictions, including the selected time and excess seconds.

```bash
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv --target wall --feature-set wall --protocol leave-one-problem-out --out tmp/benchmarks/wall_problem.csv
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv --target core --protocol leave-one-problem-out --out tmp/benchmarks/core_problem.csv
```

Change the protocol to `leave-one-suite-out` to hold out one filename at a
time. That remains the default for comparisons across suites. Both protocols
fit the scaler and ridge model on each training fold only, with penalty 1.
The alternate row split and post-solve features are diagnostic options.

For problem holdout, `base_problem_id` is a SHA-256 digest of the regression
matrix, unperturbed target, regularization coefficient, ordered atom types and
numerical constraint fields. It includes array shapes and canonical
little-endian float64 values. Names, solver settings, oracle cost estimates,
prepared state, cut policy, tolerance and workload length are excluded.
The digest groups byte-identical numerical inputs. Equivalent formulations
with reordered constraints or small floating-point differences may have
different hashes.

All variants of a problem go into one fold. In particular, three pairs span
different files in this dataset.

| Single solve | Repeated solves |
| --- | --- |
| `m200_d50` | `amort_m200_d50` |
| `active_050` | `amort_active_050` |
| `q_grid_m12_d8` | `q_amort_m12_d8` |

Problem holdout requires valid hashes, successful verification and at least
two distinct base problems. Validation rejects mixed timing protocols.
The [July paper snapshot](../benchmark_artifacts/README.md) predates these
checks and remains separate. Comparing its accuracy to this table would
conflate the changed timing protocol, solver implementation and validation split.

## Timing protocol

The standalone SOCP and SDP scripts share the `verified-v2` protocol.
A nominal screen measures an input feature on its own atom copies. Every
strategy starts with fresh atoms. Generating data, cloning inputs, computing
the hash and measuring the screen are outside the comparison. Neither arm
uses the screen to solve the problem. The [public solver benchmark](../HybridBenchmark.md)
includes screening in its hybrid strategy.

- **Wall time** measures one continuous interval per arm, starting before
  model construction. It includes solver calls, lazy oracle preparation,
  initial and new cuts, rebuilding masters, parameter updates, cut retention,
  and final verification of the master constraints and original atoms.
  The two single-solve arms alternate order across repeats.
- **Core time** adds solver-reported time to all oracle calls for each arm,
  including the final oracle pass. The separate verification timer overlaps
  oracle time. Phase counters are diagnostics and should not be added to wall time.
- **Repeated solves** start with the original target. The first interval
  (`cold_seconds`) includes initial construction. The remaining intervals
  reuse prepared atoms. The compiled arm also reuses its parameterized model.
  The scratch, warm and warm-drop baselines respectively start with no cuts,
  reuse every cut or keep the latest cut per active atom. The CSV separates
  total and median warm time. A one-solve workload has no warm median.
- **Aggregation** uses the ratio of the two median arm times for single solves.
  Minima and maxima of individual trial ratios describe variability.
  Repeated workloads use the full elapsed time per strategy. A comparison is
  eligible only if every repetition or workload solve passes on both sides.
  The separate tolerance sweep is excluded from predictor fitting.

## Rerun the measurements

These local measurements used macOS arm64, Python 3.13.1, CVXPY 1.9.2,
Clarabel 0.11.1, NumPy 2.5.0, SciPy 1.18.0 and scikit-learn 1.9.0. Thread-count
environment variables were unset. Small samples, a single local machine and
one run per repeated workload limit generalization. Several wall-time
comparisons are close to ties.

```bash
uv run python benchmarks/ellipsoid_support.py --repeat 5 --csv tmp/benchmarks/validation/ellipsoid_smoke.csv
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3 --csv tmp/benchmarks/validation/ellipsoid_scale_m200.csv
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 3 --csv tmp/benchmarks/validation/ellipsoid_activity.csv
uv run python benchmarks/ellipsoid_support.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/validation/ellipsoid_amortization.csv
uv run python benchmarks/quadratic_ellipsoid.py --repeat 5 --csv tmp/benchmarks/validation/quadratic_smoke.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite scale --repeat 5 --baseline eager --csv tmp/benchmarks/validation/quadratic_scale.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite activity --repeat 3 --baseline eager --csv tmp/benchmarks/validation/quadratic_activity_controlled.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite grid --repeat 5 --baseline eager --csv tmp/benchmarks/validation/quadratic_grid.csv
uv run python benchmarks/quadratic_ellipsoid.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/validation/quadratic_amortization.csv
```

Use `tmp/benchmarks/validation/*.csv` as the input to the validator for these
fresh measurements. Keep raw trials and prediction outputs outside that glob.
