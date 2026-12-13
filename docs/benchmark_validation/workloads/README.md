# Choosing a strategy for repeated solves

Use `--feature-set workload` to estimate wall time for a fixed number of solves.
The model estimates the cost of the first solve and the average cost of later
solves separately. It ranks the cut policies you supply against cached compilation.
It is an opt-in benchmark predictor. The compiler offers a separate
[opt-in selector](../selector/README.md) calibrated on public verified solves.

## Results on ten reserved workloads

**Both models picked the fastest strategy on all ten workloads** when fitted
on the expanded data and offered all four strategies. Each would have spent
9.261 seconds across those workloads. If only one cut policy is available,
the comparison is different. In 30 pairs, each matching compilation against
one policy, the new predictor reduced excess time from 36.115 to 3.774 seconds
on the same training data. Both got 25 of those 30 decisions right.

| Predictor | Training data | Correct pairs | Pairwise excess | Fastest choices | Excess for one choice per workload |
| --- | --- | ---: | ---: | ---: | ---: |
| Original wall model | Original | 26/30 | 1.331 s | 9/10 | 0.008 s |
| Original wall model | Expanded | 25/30 | 36.115 s | 10/10 | 0 s |
| Cold and warm model | Expanded | 25/30 | 3.774 s | 10/10 | 0 s |

The largest difference came from one 48-solve workload. Retaining every cut
took 53.286 seconds, compared with 19.412 for compilation. The original model
fitted on expanded data predicted that keeping every cut was faster. The new
model got that pair right but picked rebuilding from scratch (20.945 seconds)
over compilation in another pair. Both ranked retaining only the latest cut
for each active atom first (6.199 seconds).

The original model fitted on the smaller dataset had less pairwise excess on
this holdout than either expanded fit. On matched data, the new model reduced
excess for retaining all cuts from 35.387 to 1.513 seconds, while excess for
rebuilding from scratch increased from 0.728 to 2.261 seconds. Neither model
missed a comparison with the policy that drops inactive cuts. These local
results support keeping both models available. They do not establish a general
speedup.

## Development data and validation

The [original data](../README.md) contains 40 single-solve comparisons and
nine repeated comparisons on just three base problems. The expanded set adds
[20 calibration problems](calibration.csv), giving 23 repeated workloads and
69 repeated pairs. All validation folds group by the numerical base problem
hash. This keeps policy variants and one-shot versions together.

The table below reports leave-one-problem-out results on repeated workloads
only. We used these results to develop the features. The ten [reserved
problems](holdout.csv) were measured after choosing the repeated model and
were excluded from fitting and feature selection.

| Predictor | Training data | Correct pairs | Pairwise excess | Fastest choices | Excess for one choice per workload |
| --- | --- | ---: | ---: | ---: | ---: |
| Original wall model | Original | 5/9 | 14.909 s | 0/3 | 12.845 s |
| Original wall model | Expanded | 58/69 | 34.737 s | 19/23 | 0.377 s |
| Cold and warm model | Expanded | 63/69 | 2.309 s | 21/23 | 0.318 s |

With the expanded fit, the new model got 8/9 of the original repeated pairs
right when each base problem was held out. The remaining miss cost 0.44 ms.
Both expanded models made identical predictions on the single-solve cases.
No comparisons in these tables include failed solves.

Pairwise excess sums the time lost against the faster measured arm of each
pair. The compiled measurement therefore enters three comparisons per workload.
For the single choice metric, rank all candidates by predicted time once,
then compare that choice with the fastest measured strategy. The ranking
uses no held-out timings. Neither metric charges for fitting the predictor or
measuring the nominal screen. Both use the [verified-v2 timing protocol](../README.md#timing-protocol).

## How the predictor works

For a workload of size `N`, estimated time is `cold + (N - 1) * warm_mean`.
Training uses the measured first interval and the remaining total divided
by `N - 1`. Standardized ridge regressions of log seconds use penalty 1 by
default. The compiled model has two outputs and uses one reference per
workload. The cut models have separate first and later solve features.

Inputs are the family, observation count `n`, decision dimension `p`, atom
count `m`, uncertainty dimension `d`, nominal screened active fraction,
workload length and cut policy. The later solve model distinguishes retaining
all cuts from retaining the most recent active cuts. For the former it uses
`(N - 1) * m * screened_active_fraction` as a proxy for cut accumulation.
The predictor uses no observed cut counts, final activity or measured
timings from the candidate workload. Single-solve rows use the original
wall-time predictor. The workload option defaults to wall time and requires
disjoint base problems.

To choose before solving, run this example from the repository root with the
benchmark dependencies installed.

```python
from pathlib import Path
from benchmarks.decision_rule import Workload, fit_workloads, load_rows

root = Path("docs/benchmark_validation")
files = [*sorted(root.glob("*amortization.csv")), root / "workloads/calibration.csv"]
model = fit_workloads(load_rows(files, include_infeasible=False))
problem = Workload("socp", n=192, p=24, m=192, d=52, active=1.0, size=48)
policies = ["cut_scratch_lazy", "cut_warm_lazy", "cut_warm_drop_lazy"]
print(model.choose(problem, policies))  # cut_warm_drop_lazy
```

Omit unsupported policies from the list. Cached compilation is always a
candidate. The returned strategy name refers to the standalone regression
benchmark. It is a workload-level choice and does not authorize any compiler
rewrite.

## Reproduce the comparison

Run from the repository root. The first command scores the reserved
workloads. The second runs grouped cross-validation on the development data.

```bash
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv docs/benchmark_validation/workloads/calibration.csv --target wall --feature-set workload --holdout docs/benchmark_validation/workloads/holdout.csv --out tmp/benchmarks/workload_pairs.csv --workload-out tmp/benchmarks/workload_choices.csv
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv docs/benchmark_validation/workloads/calibration.csv --target wall --feature-set workload --protocol leave-one-problem-out
```

Use `--feature-set wall` for the original predictor with the same training
data. Also omit `calibration.csv` to reproduce its original training set.
Keep the holdout CSV separate from all training files.

To regenerate the two sets of measurements, run the following sequentially.

```bash
uv run python benchmarks/repeated_workloads.py --split calibration --out tmp/benchmarks/calibration.csv
uv run python benchmarks/repeated_workloads.py --split holdout --out tmp/benchmarks/holdout.csv
```

The new runs used the same local environment as the original validation
study on December 13, 2026. All 1,968 solves verified across 120 strategy
runs. Workloads use CLARABEL, a fixed tolerance and small target perturbations.
The new cases span 5 to 48 solves with one measurement per strategy.
The sample is small, timings vary, and the same synthetic generators produced
both splits. The saved training data covers lazy cuts only. Recalibrate for
other solvers, tolerances, separation modes or substantially different workloads.
