# Fixed and adaptive enforcement across four robust LP families

**Continued promotion paid off most in blending with large price changes.**
Promoting a row on its second violation took 17.0% less time there than
freezing the same formulation after solve one. When prices changed by
only ±2%, freezing performed just as well. In routing, compiling all eight
robust rows up front beat unlimited promotion on every sequence.

We timed [eight policies](#what-we-compared) on 128 matched sequences of
18 solves each. All **73,728 timed solves** passed independent checks
at 1e-6. The maximum measured constraint violation was 9.30 × 10⁻⁷.
The largest objective spread, including 2,304 reference solves, was
1.60 × 10⁻⁸. These are numerical checks on synthetic continuous LPs.
The [research assessment](research.md#what-the-guarantee-covers) explains
the exact rewrite and the scope of the guarantee.

## What does adaptation buy?

**Isolate later decisions.** Unlimited and freeze made identical first-solve
promotions in every paired trial. Unlimited promoted additional rows on
92 of 128 sequences. Across all sequences, it took 3.2% less time than
freeze and won 76 pairs. The other 36 sequences had no later promotions.
Their timing differences include the cost of keeping promotion available
and measurement noise.

**Compare complete policies.** Unlimited was faster by geometric mean
than any one fixed policy applied to all 128 sequences. It saved 3.8%
against full compilation and 8.8% against nominal screening. Choosing the
fastest fixed policy separately for each sequence would reverse that
ranking. Unlimited took 2.4% longer than this hindsight reference and won
58 of 128 pairs. The cost-aware policy took 1.002× the time of unlimited
overall, with a 95% interval spanning 1.

| Family | Unlimited / best fixed | Wins | What happened |
| --- | ---: | ---: | --- |
| Production | 0.965 | 20/32 | Screening was the fastest fixed policy on 27 sequences. The interval for unlimited against best fixed includes parity. |
| Blending | 0.904 | 29/32 | Promotion during solve one captured most of the gain for small updates. Later changes mattered for large updates. |
| Routing | 1.228 | 0/32 | Full compilation needed only 18 master solves, compared with 22.5 on average for unlimited. |
| Staffing | 1.027 | 9/32 | Screening left just 0.2 cuts per sequence on average. There was little work left to avoid. |

These comparisons suggest testing a rule for **when to compile up front**
before refining forecasts of later promotions. No family label or future
update entered the decisions. The study covers one size per family, one
horizon and one uncertainty budget. It does not establish a general rule
for industrial problems.

## Paired results

Each cell gives a geometric mean of paired time ratios with a 95%
bootstrap interval. Values below 1 favor the numerator. Each family
contributes 16 starting LPs, each with two update sizes. See the
[resampling method](#timing-and-checks) below.

**Best fixed** is the lowest median time among full, cuts, screen and
width on each sequence. This comparison assumes free selection in
hindsight and can favor unusually low timings. It covers only the four
tested plans. In particular, cuts and width make identical choices on
routing and staffing.

| Time ratio | Production | Blending | Routing | Staffing | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unlimited / Freeze | 0.977 [0.955, 1.000] | 0.911 [0.884, 0.939] | 0.996 [0.981, 1.011] | 0.992 [0.983, 1.000] | 0.968 [0.958, 0.979] |
| Unlimited / Full | 0.803 [0.779, 0.829] | 0.871 [0.845, 0.902] | 1.225 [1.194, 1.257] | 1.000 [0.977, 1.022] | 0.962 [0.949, 0.976] |
| Unlimited / Cuts | 0.687 [0.651, 0.723] | 0.396 [0.373, 0.421] | 0.895 [0.845, 0.949] | 0.313 [0.296, 0.331] | 0.525 [0.511, 0.541] |
| Unlimited / Screen | 0.960 [0.927, 0.995] | 0.771 [0.747, 0.798] | 0.919 [0.885, 0.954] | 1.016 [1.004, 1.030] | 0.912 [0.898, 0.927] |
| Unlimited / Width | 0.618 [0.579, 0.657] | 0.429 [0.402, 0.458] | 0.890 [0.839, 0.945] | 0.310 [0.293, 0.329] | 0.520 [0.504, 0.537] |
| Unlimited / One batch | 0.969 [0.949, 0.990] | 0.804 [0.769, 0.847] | 0.986 [0.941, 1.025] | 0.955 [0.925, 0.981] | 0.925 [0.908, 0.943] |
| Unlimited / Best fixed | 0.965 [0.931, 1.001] | 0.904 [0.881, 0.931] | 1.228 [1.196, 1.260] | 1.027 [1.013, 1.042] | 1.024 [1.010, 1.039] |
| Cost-aware / Unlimited | 0.987 [0.971, 1.000] | 0.998 [0.989, 1.006] | 1.013 [1.005, 1.021] | 1.009 [1.005, 1.014] | 1.002 [0.997, 1.006] |
| Cost-aware / Best fixed | 0.952 [0.922, 0.983] | 0.902 [0.879, 0.926] | 1.243 [1.207, 1.279] | 1.037 [1.024, 1.050] | 1.026 [1.013, 1.039] |

### Breakdown by update size

Wins count sequences where the numerator took less time. For example,
in production, allowing more promotions cost 3.1% with small updates
and saved 7.5% with large updates.

| Workload | Unlimited / freeze | Wins | Unlimited / best fixed | Wins | Cost-aware / unlimited | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Production ±2% | 1.031 [1.014, 1.049] | 5/16 | 0.956 [0.913, 1.004] | 11/16 | 0.973 [0.954, 0.992] | 12/16 |
| Production ±30% | 0.925 [0.890, 0.963] | 13/16 | 0.974 [0.932, 1.015] | 9/16 | 1.000 [0.981, 1.017] | 7/16 |
| Production | 0.977 [0.955, 1.000] | 18/32 | 0.965 [0.931, 1.001] | 20/32 | 0.987 [0.971, 1.000] | 19/32 |
| Blending ±2% | 1.000 [0.977, 1.017] | 8/16 | 0.877 [0.838, 0.919] | 15/16 | 0.999 [0.987, 1.008] | 6/16 |
| Blending ±30% | 0.830 [0.790, 0.873] | 15/16 | 0.932 [0.907, 0.956] | 14/16 | 0.998 [0.985, 1.010] | 8/16 |
| Blending | 0.911 [0.884, 0.939] | 23/32 | 0.904 [0.881, 0.931] | 29/32 | 0.998 [0.989, 1.006] | 14/32 |
| Routing ±2% | 1.004 [0.995, 1.014] | 9/16 | 1.145 [1.115, 1.176] | 0/16 | 1.010 [1.002, 1.017] | 2/16 |
| Routing ±30% | 0.989 [0.955, 1.021] | 7/16 | 1.317 [1.273, 1.366] | 0/16 | 1.016 [1.003, 1.031] | 3/16 |
| Routing | 0.996 [0.981, 1.011] | 16/32 | 1.228 [1.196, 1.260] | 0/32 | 1.013 [1.005, 1.021] | 5/32 |
| Staffing ±2% | 1.010 [0.996, 1.024] | 8/16 | 1.034 [1.009, 1.059] | 5/16 | 1.008 [1.004, 1.012] | 1/16 |
| Staffing ±30% | 0.975 [0.958, 0.991] | 11/16 | 1.021 [1.001, 1.040] | 4/16 | 1.010 [1.005, 1.018] | 3/16 |
| Staffing | 0.992 [0.983, 1.000] | 19/32 | 1.027 [1.013, 1.042] | 9/32 | 1.009 [1.005, 1.014] | 4/32 |
| All | 0.968 [0.958, 0.979] | 76/128 | 1.024 [1.010, 1.039] | 58/128 | 1.002 [0.997, 1.006] | 42/128 |

### End-to-end time

Milliseconds per 18-solve sequence, taking the median across 16 starting
LPs after reducing each plan's four repetitions to a median. Dividing
these table entries can give a different result from pairing first.

| Workload | Full | Cuts | Screen | Width | One batch | Freeze | Unlimited | Cost-aware | Best fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production ±2% | 68.2 | 64.0 | 56.1 | 77.3 | 52.9 | 53.2 | 55.2 | 53.1 | 55.0 |
| Production ±30% | 135.9 | 191.1 | 111.8 | 199.0 | 125.5 | 123.2 | 112.7 | 113.9 | 111.8 |
| Blending ±2% | 94.9 | 129.7 | 87.9 | 127.1 | 79.1 | 74.0 | 74.1 | 74.2 | 86.1 |
| Blending ±30% | 231.4 | 828.1 | 301.7 | 658.2 | 307.3 | 263.5 | 218.1 | 216.5 | 231.4 |
| Routing ±2% | 18.3 | 21.4 | 23.0 | 21.8 | 20.3 | 20.8 | 20.8 | 21.2 | 18.3 |
| Routing ±30% | 20.5 | 32.9 | 28.7 | 33.2 | 28.6 | 27.4 | 27.1 | 27.9 | 20.5 |
| Staffing ±2% | 37.4 | 90.1 | 38.4 | 91.3 | 38.3 | 38.1 | 38.3 | 38.9 | 37.4 |
| Staffing ±30% | 69.9 | 313.4 | 67.6 | 314.1 | 73.9 | 69.4 | 68.7 | 69.4 | 67.6 |

## Work and memory

In blending, continued promotion cut the average number of master solves
from 42.6 to 27.2 while increasing the final column count from 653 to
789. In routing, the same decision saved only 1.6 masters on average.
The smaller final LP relative to full compilation did not make up for
the extra solves there.

The following means give each of the 32 sequences per family equal weight
after taking the median over repetitions. First includes construction
and any nominal screen. Verify sums final verification across all 18
solves. Both are included in total milliseconds. Masters exclude the
nominal screening solve. Cuts count all additions, including cuts later
retired. Native dimensions are rounded means after solves 1, 9 and 18.
The [trial data](enforcement.csv) include dimensions at every solve.

Peak is the absolute high-water resident memory of a fresh Python process
per family and plan in a [separate replay](enforcement_memory.csv).
Each worker ran all 32 sequences once with garbage collection between
sequences. The figures include imports and allocator effects. The CSV
also records the high-water mark before the first sequence. This is a
coarse process measurement. A timing-dependent policy can make different
decisions on replay. Across the four timed repetitions, the number of
rows promoted by the cost-aware policy varied on 10 of 128 sequences.
The parent checked all 18,432 replay objectives against fresh reference
solves.

| Family | Plan | ms | First ms | Verify ms | Masters | Cuts | Rows 1 → 9 → 18 | Columns 1 → 9 → 18 | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production | Full | 102.9 | 12.1 | 13.1 | 18.0 | 0.0 | 880 → 880 → 880 | 800 → 800 → 800 | 117.0 |
| Production | Cuts | 132.1 | 18.5 | 34.9 | 54.8 | 181.5 | 175 → 243 → 294 | 32 → 32 → 32 | 123.8 |
| Production | Screen | 86.6 | 12.7 | 13.4 | 22.3 | 6.0 | 649 → 652 → 655 | 569 → 569 → 569 | 119.3 |
| Production | Width | 144.0 | 21.1 | 29.3 | 53.1 | 134.9 | 319 → 375 → 415 | 200 → 200 → 200 | 122.5 |
| Production | One batch | 88.6 | 14.4 | 20.3 | 37.4 | 70.6 | 368 → 389 → 405 | 267 → 267 → 267 | 118.7 |
| Production | Freeze | 87.5 | 14.7 | 20.0 | 36.2 | 66.1 | 384 → 403 → 418 | 284 → 284 → 284 | 118.5 |
| Production | Unlimited | 83.5 | 14.6 | 18.3 | 27.1 | 34.0 | 384 → 493 → 531 | 284 → 399 → 439 | 119.5 |
| Production | Cost-aware | 82.7 | 14.7 | 18.1 | 30.0 | 44.2 | 384 → 456 → 475 | 284 → 356 → 371 | 117.9 |
| Blending | Full | 161.5 | 14.3 | 11.8 | 18.0 | 0.0 | 1017 → 1017 → 1017 | 940 → 940 → 940 | 117.9 |
| Blending | Cuts | 474.1 | 32.6 | 85.2 | 95.5 | 631.3 | 245 → 535 → 748 | 40 → 40 → 40 | 175.6 |
| Blending | Screen | 198.7 | 19.0 | 17.5 | 42.5 | 57.2 | 799 → 828 → 852 | 718 → 718 → 718 | 128.2 |
| Blending | Width | 406.2 | 31.5 | 60.4 | 91.7 | 430.9 | 356 → 552 → 710 | 202 → 202 → 202 | 154.5 |
| Blending | One batch | 196.6 | 19.7 | 24.9 | 53.4 | 139.1 | 656 → 711 → 759 | 560 → 560 → 560 | 129.9 |
| Blending | Freeze | 167.7 | 20.9 | 19.0 | 42.6 | 83.4 | 737 → 767 → 792 | 653 → 653 → 653 | 125.9 |
| Blending | Unlimited | 145.0 | 20.9 | 15.6 | 27.2 | 32.0 | 737 → 853 → 870 | 653 → 772 → 789 | 122.3 |
| Blending | Cost-aware | 144.7 | 21.1 | 15.4 | 28.1 | 34.5 | 737 → 849 → 856 | 653 → 767 → 772 | 123.1 |
| Routing | Full | 19.7 | 5.9 | 3.6 | 18.0 | 0.0 | 516 → 516 → 516 | 328 → 328 → 328 | 112.6 |
| Routing | Cuts | 27.8 | 7.7 | 6.7 | 29.3 | 24.3 | 363 → 370 → 372 | 160 → 160 → 160 | 113.1 |
| Routing | Screen | 26.5 | 10.2 | 4.5 | 23.1 | 5.9 | 444 → 446 → 447 | 253 → 253 → 253 | 114.4 |
| Routing | Width | 28.0 | 7.7 | 6.7 | 29.3 | 24.3 | 363 → 370 → 372 | 160 → 160 → 160 | 112.5 |
| Routing | One batch | 25.0 | 7.6 | 5.1 | 25.8 | 13.0 | 412 → 416 → 417 | 219 → 219 → 219 | 113.1 |
| Routing | Freeze | 24.5 | 8.0 | 5.0 | 24.1 | 9.5 | 434 → 437 → 438 | 244 → 244 → 244 | 113.3 |
| Routing | Unlimited | 24.4 | 8.0 | 5.0 | 22.5 | 6.4 | 434 → 458 → 459 | 244 → 268 → 270 | 113.5 |
| Routing | Cost-aware | 24.7 | 8.1 | 5.0 | 22.5 | 6.5 | 434 → 458 → 458 | 244 → 268 → 269 | 113.4 |
| Staffing | Full | 54.4 | 8.6 | 6.4 | 18.0 | 0.0 | 624 → 624 → 624 | 528 → 528 → 528 | 112.4 |
| Staffing | Cuts | 201.5 | 26.7 | 45.1 | 77.2 | 311.6 | 276 → 398 → 480 | 72 → 72 → 72 | 125.2 |
| Staffing | Screen | 53.2 | 10.7 | 6.3 | 18.2 | 0.2 | 560 → 560 → 560 | 464 → 464 → 464 | 114.7 |
| Staffing | Width | 203.5 | 26.9 | 45.2 | 77.2 | 311.6 | 276 → 398 → 480 | 72 → 72 → 72 | 123.0 |
| Staffing | One batch | 57.8 | 12.4 | 8.0 | 27.0 | 29.5 | 486 → 490 → 493 | 384 → 384 → 384 | 114.0 |
| Staffing | Freeze | 54.8 | 12.6 | 7.7 | 23.8 | 24.6 | 496 → 498 → 500 | 396 → 396 → 396 | 113.8 |
| Staffing | Unlimited | 54.1 | 12.5 | 7.7 | 21.5 | 21.0 | 496 → 511 → 516 | 396 → 412 → 418 | 114.1 |
| Staffing | Cost-aware | 54.6 | 12.7 | 7.7 | 21.6 | 21.1 | 496 → 510 → 515 | 396 → 411 → 416 | 115.0 |

## What we compared

All policies use the same nominal constraints, batched budget verification,
retained cuts and persistent HiGHS backend. **Fixed** means that each row's
enforcement method stays fixed. The master can still grow as new scenarios
arrive. Promotion permanently replaces the cuts of a deferred row with its
exact LP counterpart. All promotions use incremental insertion.

| Policy | CSV arm | Decision |
| --- | --- | --- |
| Full | `full` | Compile every robust row in a batch. This is a timed competitor. |
| Cuts | `cuts` | Start with the nominal LP, add all violated scenario cuts and retain them. |
| Screen | `screened` | Solve the nominal LP once. Compile rows with robust residual at least −1e-4 there and keep all other rows on cuts. |
| Width | `width` | Compile rows with at most 12 uncertain coefficients. Keep wider rows on cuts. |
| One batch | `one_batch` | Start on cuts. Promote all rows reaching their second violation in the first qualifying round, then stop promoting. |
| Freeze | `frozen` | Follow unlimited through solve one, then clear eligibility counters while preserving cuts, counterparts and the solver workspace. |
| Unlimited | `unlimited` | Start on cuts and promote on the second violation with no batch limit. |
| Cost-aware | `rounds` | Use the [avoided master solve estimate](master_solves.md#how-the-forecast-works) to decide which eligible rows to promote. |

The first four plans form the fixed comparison set. All policies know
the 18-solve horizon. Only the cost-aware rule uses the remaining horizon
to price promotion. The width cutoff was fixed before measurement to
separate the narrow and wide rows in both mixed models. Screening and
promotion use the existing thresholds. Pilot seed 43 and warmup seed 42
are excluded from the sample.

## Workloads

Each family has 16 fresh starting LPs. For each LP, two 18-solve sequences
share the first problem and the same random draws for 17 updates, scaled
to ±2% or ±30%. Only prices, wages or deterministic demand balances
change. The robust rows and their one-sided uncertainty budget of 2.5
stay fixed. All variables are continuous.

| Family | Seeds | Decisions | Robust rows | Uncertain entries per row | Changes |
| --- | --- | ---: | ---: | --- | --- |
| Production | 16000–16015 | 32 | 48 | 6 and 24 | Product margins |
| Blending | 16100–16115 | 40 | 36 | 8 and 40 | Ingredient prices |
| Routing | 16200–16215 | 160 | 8 | 20 | Commodity demands |
| Staffing | 16300–16315 | 72 | 24 | 18 | Shift wages |

Production uses the [crowded product-mix generator](../../../benchmarks/budgeted_linear.py)
with alternating widths and capacity fractions from 45.5% to 48.5%.
The common minimization harness minimizes negative margin. This smaller
instance shape differs from the earlier [insertion experiment](README.md#controls-and-reproduction).
The other three [generators](families.md#workloads-and-comparison) retain
their earlier dimensions. Width compiles half the rows in production and
blending. It makes the same decisions as cuts in routing and staffing.
Those duplicate decisions can differ in measured time. The comparison
cannot isolate row width from the other differences between families.

## Timing and checks

The [driver](../../../benchmarks/enforcement.py) shuffles family and update
size within each seed block. After an untimed warmup it runs four fresh
models per plan and input. Each of two orders is paired with its reverse.
Within each family and update size, every policy occupies each position
eight times and each ordered pair of distinct policies occurs consecutively
eight times within a repetition. Measurements use the [same software
and HiGHS tolerances](README.md#protocol) as the product-mix study.

The [shared trial](../../../benchmarks/promotion_families.py) times model
and policy construction, screening, all parameter changes, solves, final
verification, copying solutions and recording native dimensions. It
excludes input generation, the independent reference, post-solve audits
and file output. A separate vectorized CVXPY LP constructs the entire
counterpart directly and solves it with HiGHS. It gives a reference
objective at every update independently of the compiler's full plan.

Every trial requires optimal status, checks for all original rows, one
native build and consistent cut and promotion accounting. We compare
first-solve promotion IDs and round numbers for freeze and unlimited
on every repetition. A separate audit sorts positive exposures and adds
the two largest and half the third to nominal use. It checks every robust
row, variable bounds, balances and recomputed objective at 1e-6. We also
require the objective spread across all plans, repetitions and the
reference to be at most 1e-6 for each update.

Take the median of four end-to-end times for each plan on each sequence.
Divide paired medians before taking the geometric mean across sequences.
A win requires a strictly lower median. Intervals use the 2.5th and
97.5th percentiles of 10,000 bootstrap resamples of starting LPs within
families, keeping both update sizes together. The pooled result gives
equal weight to each family. Repetitions measure timing variation on
the same instances. These descriptive intervals cover synthetic inputs
on one machine, with no adjustment for multiple comparisons.

## Reproduce

From the repository root, summarize the [saved trials](enforcement.csv).
The command checks the full schedule, verification fields, policy
restrictions, native dimensions and matched first-solve events before
reporting paired statistics.

```bash
uv run --locked python benchmarks/enforcement.py --summarize docs/benchmark_validation/budget/enforcement.csv
```

Choose new paths for fresh measurements. Run the peak memory study
separately on macOS or Linux.

```bash
uv run --locked python benchmarks/enforcement.py --csv tmp/benchmarks/enforcement.csv
uv run --locked python benchmarks/enforcement.py --summarize tmp/benchmarks/enforcement.csv
uv run --locked python benchmarks/enforcement.py --memory tmp/benchmarks/enforcement_memory.csv
```
