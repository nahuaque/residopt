# Budgeted production LPs

On twelve synthetic product mixes, batching reduced the elapsed time for
all twelve full LPs and all twelve screened plans. Screening with batching
finished close to a hand-vectorized CVXPY LP. Each was faster on some
instances. The [measurements](production.csv) are from one machine.

See the [research assessment](research.md) for a comparison restricted
to repeated workloads and a controlled test of promotion after solve one.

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

## LP strategy selection

The [LP selector](../../../README.md#strategy-selector-for-robust-lps)
worked best relative to screening on crowded problems with wide rows
and repeated margin changes. On that workload, selecting promotion
reduced median time from 283.33 to 170.54 ms. Starting directly with
promotion took 169.38 ms. For a single solve, the selector paid for a
screen and then used cuts. Screening alone was faster on all ten seeds.

Median elapsed milliseconds across ten seeds per workload from the
[paired measurements](selector.csv). Each entry includes a fresh build
and six verified solves, except for the last row, which has one solve.
Shape gives resource count × product count. Widths here count uncertain
coefficients per resource, before adding the threshold variable.

| Workload | Shape | Widths | Margin changes | Full LP | Screened | Cuts | Adaptive | Selector | Selected plan |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Small, crowded | 16 × 16 | 6 | ±35% | 11.38 | 13.19 | 23.44 | 18.81 | 11.50 | Full |
| Few bottlenecks | 80 × 40 | 10 | ±2% | 29.71 | 20.64 | 22.73 | 22.43 | 20.69 | Screened |
| Crowded | 80 × 40 | 10 | ±35% | 85.84 | 68.32 | 95.14 | 74.33 | 67.97 | Screened |
| Wide, few bottlenecks | 100 × 52 | 44 | ±35% | 211.96 | 32.20 | 100.60 | 35.23 | 32.80 | Screened |
| Wide, crowded | 100 × 52 | 44 | ±2% | 184.36 | 108.83 | 81.56 | 76.16 | 81.74 | Adaptive |
| Wide, shifting | 100 × 52 | 44 | ±35% | 463.61 | 283.33 | 180.42 | 169.38 | 170.54 | Adaptive |
| Mixed, crowded | 120 × 52 | 6 and 44 | ±35% | 319.76 | 193.98 | 175.87 | 139.94 | 170.38 | Adaptive with narrow rows compiled |
| Single, crowded | 100 × 52 | 44 | — | 51.94 | 37.25 | 38.17 | 36.29 | 44.57 | Cuts |

For each workload and seed, divide each measured time by the fastest
of the **four fixed plans** on that input. Each pair gets equal weight
in the geometric mean. The selector ran separately and paid all its own
planning costs. Small differences between runs of the same plan can
reflect timing noise.

| Method | Geometric mean ratio | Worst ratio | Total time across 80 inputs |
| --- | ---: | ---: | ---: |
| Full LP | 2.02× | 7.62× | 13.71 s |
| Screened | 1.20× | 2.04× | 7.66 s |
| Cuts | 1.44× | 3.97× | 7.25 s |
| Adaptive | 1.12× | 2.00× | 5.81 s |
| Selector | 1.08× | 1.54× | 6.03 s |

Adaptive promotion had the lowest total time. The selector had the
lowest geometric mean and worst ratio. In the mixed case it immediately
compiled 10–23 active narrow rows and left wide rows on cuts with one
possible promotion round. That split beat screening on nine seeds, but
its median was 22% higher than starting every row on adaptive cuts.
These results support selecting across workloads. They leave open when
compiling the narrow rows up front pays off.

### Protocol and limits

- Pilot runs on separate seeds 9470–9472 and 9480–9481 informed two
  round-number thresholds. At most 192 auxiliary variables triggers full
  compilation. Otherwise the selector solves the nominal LP once and
  packs whole active groups from narrowest to widest up to 1,024
  auxiliaries. A row with `d` deviations costs `d + 1`. If active groups
  exceed that limit the remaining rows use cuts for a single solve and
  allow one promotion round for repeated solves. The policy sees the
  initial problem and solve count only. It never sees future prices or
  timings from the benchmark.
- Test seeds 9600–9609 use the same generator, capacity ranges, audit,
  solver, software versions and machine as the preceding experiments.
  Mixed rows alternate widths. Cases with the same shape, widths and
  capacity pattern share the initial problem for a given seed. All
  methods get the same inputs and retain cuts until promotion.
- Each method has an untimed warmup. The starting order rotates and
  reverses so each method occupies each position twice per workload.
  One trial per input and method times model construction, any nominal
  solve and screening, parameter changes, all master attempts including
  rebuilds, verification and independent checks. Input generation and
  CSV writing are outside the timer. The selector's `screening_seconds`
  is a subset of its total time.
- All 2,150 timed solves passed independent robust, box and objective
  checks at 1e-6. Maximum violation was below 3.1e-11 and maximum objective
  spread across plans at any update was below 1e-12. The trial also
  checks the selected auxiliary count against the emitted row strategies
  and audits promotions, cut counts and native builds.
- This tests synthetic product mixes with positive deviations and a
  budget of 2.5 on one machine. The limits are heuristics. The comparison
  does not establish their suitability for other problem families, solver
  settings or update patterns.

Run from the checkout with a fresh output path.

```bash
uv run python benchmarks/budgeted_linear.py --selector --csv tmp/benchmarks/lp-selector.csv
```

## Cost-aware promotion

The [research assessment](research.md) found that continuing to promote
every repeatedly violated row could make later solves slower. On 98 fresh
product-mix sequences, the cost rule still promoted 403 rows after solve
one in 43 sequences. It triggered **109 later rebuilds** compared with 633
under unlimited promotion. Its geometric mean time was 22% lower than
unlimited promotion and 26% lower than cuts alone.

**One batch remains a strong baseline.** The cost rule took 0.993 times
the one-batch time by geometric mean of paired ratios. It won 36 of 98
comparisons and took 15.78 seconds in total against 15.44 seconds for one
batch. It helped on longer sequences with few bottlenecks and shifting
margins, but cost 9% more by geometric mean on the long mixed-width
sequences. Screening had the lowest median time in six of seven cases.

Median milliseconds per sequence across 14 seeds from the
[raw measurements](cost_aware.csv), including setup and all solves.

| Limits and margin changes | Solves | Full LP | Screened | Cuts | One batch | Unlimited | Frozen | Cost-aware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Few, small | 6 | 43.40 | 27.07 | 34.60 | 29.94 | 30.24 | 30.42 | 30.79 |
| Crowded, small | 6 | 66.89 | 47.73 | 64.15 | 52.94 | 76.67 | 59.21 | 54.15 |
| Few, large | 6 | 80.61 | 30.58 | 66.05 | 33.72 | 35.37 | 33.97 | 33.76 |
| Crowded, large | 6 | 135.49 | 102.54 | 121.83 | 110.14 | 185.81 | 109.53 | 107.50 |
| Few, large | 18 | 222.70 | 63.78 | 158.62 | 68.13 | 70.40 | 67.95 | 68.97 |
| Crowded, large | 18 | 402.20 | 293.63 | 373.88 | 322.04 | 527.54 | 325.57 | 308.01 |
| Crowded, mixed widths, large | 18 | 988.82 | 588.37 | 572.73 | 444.21 | 898.35 | 455.39 | 509.87 |

### Decision rule

The [policy](../../../src/residopt/_promotion.py) starts with the same
eligibility checks and violation threshold as one-batch promotion. For a
cut-only round, it splits the measured time for the violating oracle pass,
cut handling and the following master solve equally among all installed
cuts in that round. This counts shared work once. It excludes the first
master, the terminal verification and rounds that install exact LPs.

Let $T_i$ be the accumulated share in seconds for row $i$, $s$ the number
of verified solves so far plus the current solve, $H$ the expected number
of solves remaining after this one, floored at zero, and $d_i$ the number
of uncertain coordinates. For a candidate row, estimate

- avoided separation time as $T_i H / s$,
- LP expansion time as $(d_i + 1)(a + (H + 1)b)$, covering setup and
  carrying the new variables in the next master and future solves.

The default allowances are $a = 5$ microseconds for setup and $b = 1$
microsecond per solve per auxiliary variable. These are tunable heuristics
(`setup_seconds_per_auxiliary` and `solve_seconds_per_auxiliary`, in seconds).
The first successful master time on the backend, updated after a structural
rebuild, estimates the shared rebuild cost. Set `rebuild_seconds` to
override it. Switching between CVXPY and persistent HiGHS resets timing
evidence. The solve count and committed violation counts persist.

Keep rows with strictly positive estimated savings after expansion. Promote
those rows together only if their combined savings exceed one rebuild.
Every other violated candidate gets a cut. Reconsider it on the next new
violation. No promotion occurs when $H=0$. All original rows still undergo
verification on every solve. A decision in `solve_report.promotion_decisions`
can precede a failed installation. The separate `promotions` field records
installed counterparts.

### Evaluation and limits

- Seeds 9800–9813 use 96 resources, 48 products and 12 uncertain
  coefficients per row. The mixed case uses 120 resources, 52 products
  and alternating widths of 6 and 44. Changes are within 2% or 35% of
  the initial margins. The two horizons share the first six solves for
  corresponding seeds and cases. The policy sees the expected length,
  with no access to future updates.
- The [benchmark](../../../benchmarks/budgeted_linear.py) uses the same
  generator, hardware, software, solver options and timing boundaries as
  the earlier promotion study. Each plan runs once per input on persistent
  HiGHS after an untimed warmup. Rotating and reversing the order puts
  each plan in each position twice. The frozen plan allows unlimited
  promotion on solve one, then disables further promotions. The cost rule
  applies from solve one, so this comparison measures whole policies.
- The CSV records all installed rows and batches, with separate counts for
  solves after the first. The cost rule made 1,330 batch decisions covering
  4,400 candidate evaluations, including reconsiderations. All 7,644 solves
  passed independent robust, box and objective checks at 1e-6. Maximum
  violation was below 1.1e-10 and maximum paired objective spread below
  2.6e-11. The benchmark checks installed promotions against decisions and
  audits cut counts and native builds.
- Equal shares approximate which rows cause extra rounds. Retained cuts
  can eliminate future violations and LP expansion can alter later solver
  work. The rates have no independent calibration. Wall-clock noise can
  change the selected rows. One run per input on a single synthetic family
  gives little evidence for small differences or transfer to other LPs.

Reproduce with a fresh output path.

```bash
uv run --locked python benchmarks/budgeted_linear.py --cost-aware --csv tmp/benchmarks/cost-aware.csv
```
