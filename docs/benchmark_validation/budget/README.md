# Budgeted production LPs

On twelve synthetic product mixes, batching reduced the elapsed time for
all twelve full LPs and all twelve screened plans. Screening with batching
finished close to a hand-vectorized CVXPY LP. Each was faster on some
instances. The [measurements](production.csv) are from one machine.

## Six consecutive solves

Median elapsed milliseconds across six seeds per case, including the first
build and all six solves. Each comparison uses HiGHS through CVXPY.

| Method | Few bottlenecks | Closely spaced limits |
| --- | ---: | ---: |
| General budget support, individual | 134.45 | 160.06 |
| Sparse coefficient rows, individual | 147.89 | 171.04 |
| Sparse coefficient rows, batched | 43.23 | 68.14 |
| Screened sparse rows, individual | 37.25 | 104.43 |
| Screened sparse rows, batched | 25.93 | 49.64 |
| Vectorized full CVXPY LP | 27.44 | 50.78 |

The general template uses a dense 12-by-48 exposure map per row. The
specialized atom stores 12 indexed deviations. Individual sparse rows
cost more time here than individual general rows. Packing the threshold
and slack variables into two vectors and grouping the verification work
reduced the full sparse model's median time by factors of 3.42 and 2.51.
The experiment measures their combined effect.

Screening selected three of 96 rows in every few-bottleneck case and
36–49 in the crowded cases. Both screened approaches checked every row
after each update. Each added one cut on crowded seeds 9101 and 9104 and
none on the other ten instances. This workload mainly tests the cost of
building and checking LP rows. It tells us little about repeated cut
generation.

The screened batched plan beat the vectorized LP on
four of six seeds in each case. The small differences in median time
provide little evidence of a general speed advantage over vectorization.
These comparisons do not measure a persistent solver backend or the
benefits of learning a strategy across workloads.

## Protocol

- Each LP maximizes margin on 48 product quantities between zero and one.
  Each of 96 resource rows has 12 uncertain coefficients. Positive changes
  range from 10% to 60% of the nominal coefficient. The uncertainty budget
  is 2.5. At any proposed decision, the audit sorts all deviations and
  adds the two largest positive exposures and half the next to nominal use.
- Three resources in the first case have 46%, 47% and 48% of full-volume
  capacity. Other capacities range from 65% to 85%. The second case uses
  45.5% to 48.5% throughout. Five margin updates vary by up to 2% from the
  initial margin. Generated inputs are shared across methods.
- After one untimed warmup per method, seeds 9100–9105 rotate the starting
  method once each. One trial per seed includes model and atom construction,
  any nominal solve and screening, all parameter updates, solver calls, cuts
  and verification. Input generation and CSV writing are outside the timer.
  Cold time ends after the first verified solve.
- Every arm includes nominal capacity constraints. The vectorized baseline
  uses the nonzero deviation indices and a sparse sum matrix. All six
  methods check original robust constraints, box bounds and objective values
  independently. Residopt also performs its own verification. All 432 timed
  solves passed at tolerance 1e-6. The maximum measured violation was below
  1e-12 and objective spreads were at most 1e-6 on every update.
- macOS arm64, Python 3.13.1, CVXPY 1.9.2, HiGHS 1.15.1, SciPy 1.18.0,
  NumPy 2.5.0. HiGHS used one thread and 1e-8 primal and dual feasibility
  tolerances.

Run the [benchmark](../../../benchmarks/budgeted_linear.py) from a source
checkout with a new output path.

```bash
uv run python benchmarks/budgeted_linear.py --csv tmp/benchmarks/budget-production.csv
```

## Persistent HiGHS

The largest gains came from adding scenario cuts to a live LP.
Screening with persistent HiGHS had the lowest median time in all three
cases. On the shifting workload, the screened plan took 96.69 ms and the
cuts-only plan took 110.58 ms. The fully compiled LP took about 137 ms with
either backend.

The [paired measurements](persistent.csv) compare the same Residopt plan
using HiGHS through CVXPY and through the persistent backend. All times
are median milliseconds across six seeds. The first pair includes setup and
all six solves. The second pair includes just the five subsequent updates
and solves. Each median is calculated separately.

| Workload | Plan | All six, CVXPY | All six, persistent | Speedup | Next five, CVXPY | Next five, persistent |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Few bottlenecks | Full LP | 48.38 | 40.99 | 1.18× | 28.81 | 22.65 |
| Few bottlenecks | Screened | 29.40 | 26.85 | 1.09× | 14.84 | 12.16 |
| Few bottlenecks | Cuts | 54.63 | 31.01 | 1.76× | 28.75 | 16.44 |
| Closely spaced limits | Full LP | 66.86 | 63.86 | 1.05× | 42.38 | 39.07 |
| Closely spaced limits | Screened | 48.99 | 44.22 | 1.11× | 28.41 | 23.73 |
| Closely spaced limits | Cuts | 166.43 | 53.32 | 3.12× | 77.47 | 22.91 |
| Shifting margins | Full LP | 137.88 | 137.34 | 1.00× | 112.81 | 111.64 |
| Shifting margins | Screened | 154.12 | 96.69 | 1.59× | 129.34 | 75.91 |
| Shifting margins | Cuts | 635.57 | 110.58 | 5.75× | 540.34 | 82.42 |

- The first two cases use the product-mix generator above with new seeds
  9200–9205. Shifting margins uses the same closely spaced limits and
  initial margin, with changes up to 35% instead of 2%. Each trial starts
  with a fresh model. All plans batch verification and keep every installed
  cut. The cuts plan defers all robust rows with `max_cone_score=0`.
- After one untimed warmup per plan and backend, the three pairs rotate
  through the starting position. Each ordering also runs in reverse.
  The timer includes model construction, nominal screening when used,
  parameter changes, all master attempts, cut management, verification
  and independent audits. The nominal screen uses CVXPY in both arms.
  Solver options, machine and software versions match the study above.
- All 648 timed solves passed the same independent robust, box and
  objective checks at 1e-6. Across the six methods the largest objective
  spread at any update was below 1.3e-13. Maximum violation was below
  1.2e-12. The 54 persistent trials built 54 native LPs and reused them
  516 times across 570 master attempts. Build and reuse counts are blank
  for CVXPY. They exclude the nominal screen.
- On shifting margins, persistent screening added 6–22 cuts per trial
  and persistent cuts-only added 145–225. Reoptimization can change
  which solution of a degenerate LP is returned, and thus later cuts
  and round counts. Timings capture those differences too. These are
  synthetic workloads on one machine with one trial per seed and method.
  Small timing differences may reflect noise.

Run from the checkout with a fresh output path.

```bash
uv run python benchmarks/budgeted_linear.py --persistent --csv tmp/benchmarks/persistent.csv
```

## Adaptive promotion

Starting on cuts and promoting once was faster than staying on cuts in
37 of 40 paired trials. It beat the full LP in all 40. Screening was
faster than one promotion round in 38 trials and had the lowest median
time in every workload. When the nominal LP identifies the important
rows early, screening avoids both the first cuts and a later rebuild.

The table gives median elapsed milliseconds across ten seeds from the
[raw measurements](promotion.csv). Each trial includes building the
model and six verified solves with persistent HiGHS.

| Resource limits | Margin changes | Full LP | Screened | Cuts | One promotion round | Unlimited rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Few bottlenecks | ±2% | 38.14 | 24.25 | 32.19 | 26.37 | 26.58 |
| Closely spaced | ±2% | 61.19 | 42.04 | 50.11 | 46.83 | 54.60 |
| Closely spaced | ±35% | 123.28 | 83.94 | 111.03 | 98.88 | 149.97 |
| Few bottlenecks | ±35% | 67.27 | 26.56 | 62.09 | 37.29 | 32.37 |

With few bottlenecks and large margin changes, a single promotion round
reduced the median number of master attempts from 26 to 10 and the final
cut count from 34.5 to 3. Allowing further promotions helped here. With
closely spaced limits and large changes, unlimited promotion took 6–11
extra LP builds per trial. It reduced the median final cut count from
97.5 with one promotion round to 19.5, but took 149.97 ms against
98.88 ms. A smaller cut pool alone is a poor guide to elapsed time.

- The generator, audit, solver options and machine match the preceding
  study. Seeds 9400–9409 cover both capacity patterns and both margin
  ranges. Each plan gets one untimed warmup. Each occupies each position
  twice per workload, once in each direction. The same seed across margin
  ranges shares the initial problem. These are synthetic data with one
  timed trial per plan and input. Small differences may reflect noise.
- All five plans batch compatible rows and start with nominal limits.
  `batched` compiles all 96 rows. `screened` uses nominal activity.
  `cuts` keeps every robust row deferred. `adaptive` and `unlimited`
  start deferred. They promote rows that reach their second violation in
  the same round together. Only `adaptive` stops after one such round.
  All plans retain cuts until their own row is promoted.
- `compiled` is the initial count. Add `promoted` for the final count.
  `cuts` counts newly installed scenarios and `retired` counts those
  replaced by permanent LPs. Each trial checked the cut pool, the
  number of compiled rows and one native build plus one rebuild per
  promotion round. Timing includes those rebuilds and any nominal screen.
- All 1,200 timed solves passed independent robust, box and objective
  checks at 1e-6. Across the five plans the largest objective spread at
  any update was below 6.2e-12. The largest violation was below 1.5e-11.

Run from the checkout with a fresh output path.

```bash
uv run python benchmarks/budgeted_linear.py --promotion --csv tmp/benchmarks/promotion.csv
```
