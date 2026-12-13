# Spectral SOCP for quadratic ellipsoids

These runs use individual constraint assembly. The reproduction scripts
set `batch_spectral=False`. See the [follow-up study](../batching/README.md)
for the current default and local timing profiles.

The largest improvement came from changing the compiled formulation. On
Halm's startup case, ResidOpt took **35.23 ms** with the automatic policy
and **2,709.40 ms** with the SDP pinned, a **76.9×** ratio of medians.
Retaining cuts was faster on the longer sequences. The new calibration
did not improve the choices on the synthetic quadratic holdout.

## What the compiler emits

For a fixed symmetric Hessian and nonsingular shape, set `A = C / rho`.
In unit-ball coordinates diagonalize `A⁻ᵀ H A⁻¹ = U diag(η) Uᵀ`. A
congruence makes the leading block of the S-lemma matrix diagonal.
This is the [simplified S-lemma, Lemma 2.2](https://arxiv.org/pdf/2012.04688#page=4).
The spectral counterpart uses the following constraints.

1. λ ≥ 0, with margins mᵢ = λ − ηᵢ/2.
2. Aᵀ U z = Sx + s₀.
3. ‖(zᵢ, mᵢ − wᵢ)‖₂ ≤ mᵢ + wᵢ for each coordinate.
4. λ + Σwᵢ ≤ (g − r)ᵀx + h − r₀.

The cones enforce mᵢ,wᵢ ≥ 0 and 4mᵢwᵢ ≥ zᵢ². A zero margin forces zᵢ = 0.
Positive margins allow elimination of the weights by the Schur complement.
This covers repeated eigenvalues, indefinite Hessians and concave interior
maxima. This study used one vectorized cone constraint per atom. The
current default stacks compatible atoms in a single vectorized constraint.

The equality keeps the original affine term together. Computing transformed
coefficients separately can give 0.5 in place of 2/3 on the cancellation
regression in [the tests](../../../tests/test_spectral_ellipsoid.py).
Automatic selection considers d ≥ 4 in isolation and d ≥ 2 for groups of
compatible candidates. With L = 1/√(d ε) for double precision ε, it rejects the spectral
path if any of the following exceed L.

- The squares of the spectral norms of A and its inverse, or the squared
  condition number of A.
- The largest absolute entry of H times the squared inverse norm.
- The largest absolute entry of S or s₀ times max(1, ‖A⁻¹‖₂).

This heuristic catches gross amplification. It gives no numerical error
guarantee for arbitrary decisions, and the fallback SDP can also be poorly
conditioned. An explicit `formulation="socp"` bypasses only the dimension
threshold. It raises on excluded scales. Numerical or solver failures
remain visible. The compiler never silently changes a selected formulation
after applying the cone cap. Spectral compilation shares its factorization
and eigenpairs with the oracle. Every verified solve checks all original
atoms and the master constraints.

## Unit-ball SDP fallback

If the shape fails the first scale test, automatic selection in 0.3.0
uses the `unit_ball_quadratic_ellipsoid_sdp` template. Forming AᵀA would
square the condition number. With y = Ab and B = A⁻ᵀ H A⁻¹, the same
S-lemma certificate instead requires λ ≥ 0, Aᵀq = Sx + s₀ and

```text
⎡ λI − B/2             −q/2            ⎤
⎣  −qᵀ/2    (g − r)ᵀx + h − r₀ − λ  ⎦  ⪰ 0.
```

The compiler obtains B by two linear solves. It multiplies both sides of
the linking equation by the same power of two to bring the smallest
singular value of the link into [1, 2). Factoring 2ᵏA = QR and setting
q = Qu gives a triangular link Rᵀu = 2ᵏ(Sx + s₀). This leaves the
original affine data in the same basis. The d equalities add d to the
original SDP score. The compiler checks the resulting score against the
cap before emission or recovery. The unit-ball template has no fitted
timings. Explicit `formulation="sdp"` retains the original coordinates,
as does the automatic fallback for large coefficients alone.

The [regression tests](../../../tests/test_quadratic_formulations.py)
use a rotated eight-dimensional ellipsoid with objective
½‖y‖² + y₂ on the unit ball. Its maximum is 1.5. At condition numbers
4,872 and 5,000 the original SDP failed locally with CLARABEL. Automatic
selection now verifies 1.5 on both CLARABEL and SCS at those values and
at 4,870, just below the spectral cutoff. Separate tests check uniform
scales of 1e-150 and 1e150 and compare 24 mixed-dimension models against
the original SDP. These checks cover specific inputs. Extremely
ill-conditioned data can still prevent a reliable solve or oracle bound.

## Mixed workloads

The [16 mixed cases](mixed.csv) use the same numerical inputs as the
[0.2.0 comparison](../mixed/README.md). Each has four budget, four
linear ellipsoid and four quadratic ellipsoid constraints. Each arm ran
five times with rotated order. The table sums per-case median wall times,
including fresh atom construction, setup, screening when enabled, parameter
updates and verification. All 2,800 solves met the robust tolerance of
1e-5. The largest objective gap from the full SDP reference was 2.77e-5.

| Arm in the CSV | Quadratic plan | Total |
| --- | --- | ---: |
| full | SDP | 7.073 s |
| spectral | SOCP | 0.712 s |
| lazy | Retain cuts for every family | 1.280 s |
| selected | Calibrated, all compiled as in spectral | 0.706 s |
| screen_selected | Calibrated with nominal screening | 0.541 s |

Spectral compilation beat SDP on all 16 cases and lazy cuts on eight.
The screened selector beat both spectral compilation and lazy cuts on 13
cases. Its worst time relative to lazy cuts was 1.73×. The unscreened
selector made the same decisions as full spectral compilation. The small
timing difference between them reflects run variation and policy overhead.
These measurements cannot isolate a benefit from calibration or from
certificate restrictions. All rewrites here are exact.

Across all five trials of the spectral arm, final verification accounted
for 17.2% of total wall time. This included 9.7% in original-atom oracles
and 7.5% in master checks. These percentages use sums of raw trial times.

## Separate calibration for SOCP

The [calibration](calibration.csv) and [holdout](holdout.csv) repeat
the [SDP protocol](../selector/README.md) with SOCP pinned. The same 36
training problems give 144 comparisons and 4,784 verified solves. Fitting
uses only training timings. Grouped cross-validation chose the faster arm
134 times with 0.00645 s aggregate excess. Always compiling eligible atoms
achieved the same result. The estimate compares first and subsequent
costs against retained cuts at the existing 1.5× deferral threshold.

On 17 reserved problems, 68 comparisons and 4,968 verified solves,
the sums of medians were 3.239 s for the default, 16.493 s for cuts and
3.232 s for the selector. The selector and default both compiled every
eligible quadratic atom. They chose the faster strategy on 38 of the 40
quadratic comparisons with 0.00661 s aggregate excess. Each problem
contributes both screening modes at both tolerances. The profile covers
dimensions 4–24 and at most eight decision coordinates. It does not
extrapolate to the large Halm networks. The SDP fit remains available
for the original SDP template.

## Halm sensor networks

The [per-network results](halm.csv) come from Halm commit `2df64aa`.
Each entry below is milliseconds for a whole sequence including setup.
Take the median of three rotated trials per seed, then the median over
seeds 100–104. A dash indicates an omitted arm. Automatic compilation
uses the spectral template from dimension four, so the pinned SOCP arm
is redundant when all groups are at least that large.

| Case | Fits | ResidOpt SDP | Automatic | Forced SOCP | Retained cuts | Direct SOCP | Direct with ResidOpt oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| startup | 2 | 2709.40 | 35.23 | — | 46.42 | 23.33 | 27.19 |
| reuse | 30 | — | 408.58 | — | 140.90 | 252.90 | 308.26 |
| movement | 30 | — | 406.52 | — | 369.86 | 253.70 | 306.92 |
| wide | 6 | 110.76 | 14.29 | — | 92.44 | 10.70 | 11.98 |
| mixed | 6 | 313.16 | 52.21 | 50.33 | 1172.89 | 27.79 | 37.92 |
| local | 6 | 77.00 | 76.54 | 60.97 | 1054.00 | 24.92 | 39.93 |
| small | 6 | 9.76 | 9.68 | 8.52 | 115.16 | 6.93 | 7.97 |

All 5,820 fits passed Halm's checks at tolerance 1e-6 and its objective
agreement test. The largest squared-objective spread was 3.68e-6.
The startup case has two groups of dimension 64 and 131 decision
coordinates. Speedups over pinned SDP ranged from 64.6× to 82.7× by seed.
The original 114× comparison used a direct implementation with different
checks. Halm batches cones across groups and transforms coefficients
directly. The `oracle` column in the CSV times that direct model with
ResidOpt oracles. The `cuts` column times actual separation. Halm also
audits every ResidOpt result outside the ResidOpt timer.

The 16 small groups in `local` show room for cross-atom batching.
The direct arms also differ in setup, linking equalities and master
verification, so their gap does not measure batching alone. The 30-fit
streams move along one direction with steps 1e-5 and 1e-3 respectively.
They illustrate why retaining cuts can still pay off.

**Migrating a cone cap.** Halm's original hybrid comparison used 730
to allow SDP dimensions through eight. The linked spectral score is
10d + 2, so dimension ten now scores 102 and fits under 730. For these
networks, a cap of 82 restores the original split. Pin the SDP when
reproducing the prior formulation, or use a selector on uncertainty
dimension if the cutoff should be independent of formulation.

## Reproduction

Recorded December 13, 2026 on macOS arm64 with Python 3.13.1,
CVXPY 1.9.2, CLARABEL 0.11.1, NumPy 2.5.0 and SciPy 1.18.0.
Run sequentially from the ResidOpt checkout. Calibration prints the fit,
and holdout evaluates the coefficients packaged in the library. The
optional last command requires Halm at `../halm`. Its constructor overrides
are confined to the benchmark process.

```bash
uv run python benchmarks/calibrate_selector.py --formulation socp --split calibration --output tmp/benchmarks/spectral/calibration.csv
uv run python benchmarks/calibrate_selector.py --formulation socp --split holdout --output tmp/benchmarks/spectral/holdout.csv
uv run python benchmarks/mixed_workloads.py --compare-formulations --output tmp/benchmarks/spectral/mixed
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../halm:../halm/src uv run python benchmarks/halm_formulations.py --output tmp/benchmarks/spectral/halm.csv
```
