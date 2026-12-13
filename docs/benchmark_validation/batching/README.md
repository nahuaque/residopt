# Spectral batching and repeated solves

Batching helped most on models with many small quadratic ellipsoids. On
Halm's 16-group case it reduced median time from **60.58 to 43.79 ms** with
the spectral formulation fixed. On two groups of dimension 64, the larger
gain came from choosing how to handle repeated updates. Retaining cuts
reduced the median from **409.47 to 154.17 ms** for 30 small updates.
Larger updates made that advantage much less predictable.

## What changes in the model

Each built-in quadratic ellipsoid keeps the [spectral lift](../spectral/README.md)
with its own multiplier, rotated vector and weights. The compiler joins
the linking equations with a sparse block diagonal matrix and emits one
vectorized CVXPY cone constraint across all selected coordinates. A sparse
matrix with one row per atom sums its weights. Its transpose broadcasts
the matching multiplier to each coordinate. Every atom still contributes
its own bound, d linking equalities, d three-dimensional cones and a
nonnegative multiplier. The score remains 10d + 2.

With at least two compatible candidates, automatic selection allows d ≥ 2.
A single automatic candidate still needs d ≥ 4. Explicit SDP requests,
failed scale checks and custom implementations stay outside the batch.
The compiler plans first, then applies the certificate rules, cone limits,
screening and strategy policy per atom. Even if only one selected atom
remains, it keeps its proposed formulation. Recovery can create a separate
batch. Check `model.spectral_batches` for groups actually emitted and
`model.solve_report.checks` for the individual feasibility checks.

## Halm networks

The [per-network results](halm.csv) use Halm's calibration benchmark at
`b4675a8`. Each cell below is the median wall time in milliseconds over
five evaluation seeds (300–304), after taking the median of three rotated
trials per seed. The two tables share these seeds. All arms use ResidOpt's
public verified solver with CLARABEL at tolerance 1e-6. Times include
fresh setup, parameter updates, solver calls, cuts and ResidOpt verification.
Halm checks every solution independently outside the timer. Across 1,080
calibration fits and 4,260 evaluation fits, the largest spread in checked
squared objectives was 4.74e-7.

### Isolating assembly cost

| Six fits | Previous automatic | Individual SOCP | Batched SOCP | Time saved by batching |
| --- | ---: | ---: | ---: | ---: |
| 16 groups of dimension 2 | 77.39 | 60.58 | 43.79 | 27.7% |
| Dimensions 2, 4, 8, 24 twice | 49.42 | 46.94 | 38.65 | 17.7% |

The previous automatic arm disables batching and uses SDP at dimension
two. The individual arm forces spectral emission with batching disabled.
The batched arm uses current defaults. The last column compares the two
SOCP arms. Batching won that comparison on all five networks in each case.

### Choosing a strategy for a sequence

Each network here has 131 decision coordinates and two quadratic groups
of dimension 64. The selected arm uses a local `SpectralProfile` for a known
update pattern. The two pure reference plans are batched compilation and
keeping all cuts. The selected arm measures another run of its chosen plan.

| Case | Fits | Step | Individual SOCP | Batched SOCP | Cuts | Selected | Plan | Faster plan chosen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| startup | 2 | 1e-5 | 36.15 | 35.22 | 52.22 | 35.53 | Compile | 5/5 |
| reuse | 30 | 1e-5 | 405.62 | 409.47 | 154.17 | 151.59 | Cuts | 5/5 |
| movement | 30 | 1e-3 | 409.00 | 409.30 | 390.59 | 411.43 | Compile | 2/5 |

For each step size we measured both pure plans on three other networks
(seeds 200–202), each with 30 fits. `SpectralProfile.from_trials` takes
the median of each timing component across these paired trials. Startup
uses the small-step profile with a shorter requested sequence.

| Calibration step | Compile first | Compile later | Cuts first | Cuts later |
| --- | ---: | ---: | ---: | ---: |
| 1e-5 | 22.30 | 12.77 | 43.09 | 3.53 |
| 1e-3 | 22.44 | 12.65 | 43.27 | 12.46 |

For N solves the selector compares `first + (N - 1) * later` for both
plans. It chooses cuts only if compilation is predicted to take over 1.5
times as long. On the larger steps, measured cut times ranged from 378
to 604 ms. Compilation was slower on three networks. The selector uses a
mean later cost and cannot anticipate the trajectory of future cuts.

Calibration is an offline expense excluded from evaluation times. Collect
representative sequences only when they can be reused. Use the same solver
settings, hardware, cut policy and type of update. The caller supplies the
profile. The selector checks model dimensions, solver, tolerance, eligibility,
batching, screening and sequence length. Identical dimensions alone cannot
identify the right update pattern. See the [standalone example](../../../examples/repeated_spectral.py).

Halm's original hybrid test uses an SDP score cap of 730 to admit dimensions
through eight. The spectral equivalent is 82. Dimension ten scores 102,
so 730 now admits both groups. The measurements here use explicit pure
plans and the selector, independent of this historical cap.

## Synthetic comparisons

The [calibration](calibration.csv) and [holdout](holdout.csv) repeat the
[selector protocol](../selector/README.md) with spectral batching enabled.
We reused the earlier problem splits to compare policies. The fitted
coefficients use only the 36 calibration problems (144 comparisons, 4,784
verified solves). Leaving one numerical problem out at a time gave 141/144
correct choices and 0.00439 s excess over the faster measured plan.

The 17 reserved problems produced 68 comparisons and 4,968 verified solves.
Summed medians were 3.011 s for the default, 16.541 s for cuts and 3.002 s
for the selector. On the 40 quadratic comparisons the selector and default
made the same decisions, choosing the faster plan 38 times with 0.000542 s
total excess. The small timing difference reflects separate measurements.
The local Halm profiles play no role in this fit.

The [mixed comparison](mixed.csv) uses the same 16 problems as the
[earlier study](../mixed/README.md). Each contains four budget supports,
four ellipsoid supports and four quadratic ellipsoids. Four rotations of
four arms gave 1,792 verified solves at tolerance 1e-5. The maximum objective
difference was 2.77e-5, within the ten-tolerance agreement criterion.
Times include model construction, any nominal screen and verification.

| Arm | Sum of median sequence times |
| --- | ---: |
| Individual spectral compilation | 0.701 s |
| Batched spectral compilation | 0.651 s |
| Retain all cuts | 1.260 s |
| Screened calibrated selection with batching | 0.518 s |

Batched compilation beat individual assembly on 16/16 workloads and cuts
on 10/16. The screened arm changes which constraints are compiled as well.

## Reproduction

Recorded December 13, 2026 on macOS arm64 with Python 3.13.1,
NumPy 2.5.0, SciPy 1.18.0, CVXPY 1.9.2 and CLARABEL 0.11.1. Run the
commands sequentially from ResidOpt with a fresh output directory.
Calibration prints the fitted coefficients. Holdout evaluates the packaged
coefficients. The last command requires the optional sibling Halm checkout
and confines constructor substitutions to the benchmark process.

```bash
uv run python benchmarks/calibrate_selector.py --formulation socp --batch-spectral --split calibration --output tmp/benchmarks/batching/calibration.csv
uv run python benchmarks/calibrate_selector.py --formulation socp --batch-spectral --split holdout --output tmp/benchmarks/batching/holdout.csv
uv run python benchmarks/mixed_workloads.py --compare-batching --output tmp/benchmarks/batching/mixed
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../halm:../halm/src uv run python benchmarks/halm_repeated.py --output tmp/benchmarks/batching/halm.csv
```
