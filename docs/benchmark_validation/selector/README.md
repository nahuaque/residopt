# Calibrated strategy selection for repeated solves

This study uses `formulation="sdp"`. The [spectral SOCP study](../spectral/README.md)
uses a separate fit on the same numerical problems.

`CalibratedSelector()` estimates when to defer a quadratic ellipsoid atom to
the oracle. Pass it as the compiler's `strategy_selector`. The [usage example](../../guides/ellipsoids.md#calibrated-selector-for-repeated-solves)
shows how to set the expected solve count, solver and tolerance. The packaged
coefficients require no fitting, benchmark files or scikit-learn at runtime.
The score heuristic remains the default.

## Results on reserved problems

On December 13, 2026 the measured selector reduced the sum of median workload
times from **20.310 s to 9.976 s** on 17 reserved synthetic problems. Each
problem ran with and without nominal screening and at both tolerances, giving
68 comparisons. Three fresh trials per strategy gave 4,968 verified solves.
All residual upper bounds met the requested tolerance. The largest absolute
objective difference from the fully compiled reference was `2.57e-5`.

| Family | Comparisons | Default | Always defer | Calibrated |
| --- | ---: | ---: | ---: | ---: |
| Quadratic ellipsoid | 40 | 16.233 s | 13.720 s | 8.018 s |
| Mixed | 8 | 2.784 s | 0.976 s | 0.670 s |
| Linear ellipsoid | 20 | 1.293 s | 2.065 s | 1.288 s |

The default compiled all eligible atoms in these cases. Screening restricts
that set to nominally active atoms for every strategy. The selector keeps the
default rule for linear ellipsoids and budget atoms. Small timing differences
on identical plans reflect measurement noise. The eight mixed comparisons
come from just two base problems. The [mixed-workload study](../mixed/README.md)
adds 16 independent problems and a size rule fitted on calibration data.

For the 40 quadratic comparisons the selector chose the faster of the two
reference strategies **34 times**, compared with **22** for the default.
Charging each choice the measured median of its reference strategy gives
0.463 s of excess over the faster strategy in each pair, down from 8.651 s.
The table reports actual independent timings of the selector, including
planning overhead. These two calculations answer different questions.

Some choices were expensive. On the unscreened 16-solve `quadratic_9107`
workload at `1e-5`, deferral took 331 ms against 173 ms for compilation.
Much of the benefit came from avoiding large PSD constraints. Four
comparisons on one problem share numerical data. The 68 comparisons
represent 17 independent base problems. Results may change with solver
versions, hardware, objective drift and cut retention.

## Calibration and scope

The [calibration data](calibration.csv) covers 36 quadratic base problems,
144 paired comparisons and 4,784 verified solves. Each reference strategy
ran twice in alternating order. The [holdout](holdout.csv) used fresh seeds
and rotated the three strategies through every starting position. A hash of
the atom data and initial target keeps all tolerance, horizon and screening
variants of each numerical problem together. No holdout time is an input to
fitting or planning.

These measurements use the public verified solver with all cuts retained.
The [standalone predictor](../workloads/README.md) measures a different cut
loop and is trained separately. Both follow the same cost decomposition.
For each strategy, the estimate for N solves is
`first + (N - 1) * later`. The first interval includes constructing the
model, optional screening, cold preparation, the first solve and its checks.
The later rate is mean wall time per subsequent solve including parameter
updates, oracle calls, master rebuilds, final checks and report capture.
Each trial starts with fresh atoms. Failed, incomplete or recovered runs
invalidate the comparison. The benchmark also rejects objective differences
above ten times the requested residual tolerance for these scaled cases.

Four ridge regressions predict log seconds with standardized features, unit
penalty and an unpenalized intercept. The inputs are log uncertainty dimension,
log atom count, log decision dimension, whether screening supplied activity,
log active fraction (zero feature without a screen) and log tolerance relative
to `1e-5`. The later oracle rate also uses log workload length to account
for cut accumulation. Standardization is folded into the packaged slopes and
intercepts. The selector uses only inputs available at planning time.

Development used leave-one-base-problem-out validation. Requiring a predicted
oracle speedup above 1.5 improved correct decisions from 109 to 119 of 144
and reduced excess time from 2.233 s to 0.608 s compared with switching at
parity. This threshold was chosen on development data and fixed before
holdout evaluation. A preliminary linear ellipsoid fit increased excess time
on its development split, so linear support stays on the default heuristic.

The fitted range is 1–16 atoms, 1–8 decision coordinates, uncertainty
dimensions 4–24 and 2–50 solves, with either no activity estimate or
25–100% nominal activity. The solver must be CLARABEL with robust tolerance
`1e-5` or `1e-6`. The runs used Python 3.13.1, CVXPY 1.9.2, CLARABEL 0.11.1,
NumPy 2.5.0 and SciPy 1.18.0 on macOS arm64. Solver tolerances were one
hundredth of the robust tolerance. The selector assumes similar targets,
default oracle termination and default cut retention. Changing solve options
after planning does not trigger a new decision. In a mixed model the estimate
uses a homogeneous workload of the same size as a proxy. Estimates across
atoms cannot be added. Hard rewrite restrictions, recovery and original-atom
verification still apply.

## Reproduction

From the repository root, reproduce the fit and metrics from the saved CSVs.

```python
import csv
from pathlib import Path
from benchmarks.calibrate_selector import cross_validate, fit, holdout_metrics

root = Path("docs/benchmark_validation/selector")
with (root / "calibration.csv").open() as f:
    calibration = list(csv.DictReader(f))
with (root / "holdout.csv").open() as f:
    holdout = list(csv.DictReader(f))
print(fit(calibration))
print(cross_validate(calibration))
print(holdout_metrics(holdout))
```

For fresh timings run the following sequentially. The calibration command
prints new coefficients. The holdout command always evaluates the packaged
selector. Neither command changes the package. Each writes raw JSON beside
the paired CSV so failures can be inspected.

```bash
uv run python benchmarks/calibrate_selector.py --split calibration --output tmp/benchmarks/selector/calibration.csv
uv run python benchmarks/calibrate_selector.py --split holdout --output tmp/benchmarks/selector/holdout.csv
```
