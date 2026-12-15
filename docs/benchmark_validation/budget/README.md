# Budgeted production LPs

On twelve synthetic product mixes, batching reduced the elapsed time for
all twelve full LPs and all twelve screened plans. Screening with batching
finished close to a hand-vectorized CVXPY LP. Each was faster on some
instances. The [measurements](production.csv) are from one machine.

The [research assessment](research.md) separates initial selection from
later promotion. The [unified comparison](enforcement.md) measures eight
fixed and adaptive strategies on the same production, blending, routing
and staffing sequences. The [initial plan study](initial_plan.md) tests
a size rule on fresh dimensions and two new generators, with the
existing LP selector as a timed competitor. The [checkpoint study](revisit.md)
revisits that decision after two updates on six families.
The [cross-family study](families.md) compares cost-aware and unlimited
incremental promotion on blending, routing and shift coverage problems.
The [follow-up study](master_solves.md) estimates avoided master solves
directly and tests individual promotion decisions by replay.
A [two-row counterexample](separation_gap.md) proves a sharp bound on
how much promoting one row can increase the work of separating another.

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

The [LP selector](../../guides/linear-programs.md#strategy-selector-for-robust-lps)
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

This study uses the original elapsed-time estimate, now available with
`CostAwarePromotionPolicy(estimate_recurrence=False)`. The follow-up
[repeat-cut study](#estimating-repeat-cuts) tests the new default within
this opt-in policy.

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

## Estimating repeat cuts

A row can require several cuts today and none on later updates. The
opt-in `CostAwarePromotionPolicy` now counts how often a row needs new
cuts across verified solves and uses that estimate to discount the
time it expects to save. The original rule is available with
`estimate_recurrence=False`. Other promotion policies are unchanged.

**Mixed-width results.** Across 54 sequences, the new rule promoted 331
rows after solve one, down from 498 under the original cost rule. Later
rebuilds fell from 130 to 77 and the extra LP variables introduced by
those promotions fell from 15,575 to 9,976. The trade-off was 7,676 cuts
instead of 6,579 across the complete sequences.

By geometric mean of paired time ratios, the new rule was **3.3% faster**
than the original cost rule and tied one batch to within 0.1%. It won
32 of 54 comparisons against elapsed time and 26 against one batch.
Total mixed-width time was 17.92 seconds, compared with 18.69 for the
original rule and 17.90 for one batch. The original rule was slightly
faster by geometric mean on both uniform-width controls.

Median end-to-end milliseconds per 18-solve sequence from the
[raw measurements](recurrence.csv). The last two columns compare the
new rule with the elapsed-time rule across 18 paired inputs per case.
The time ratio uses individual pairs, so it can differ from the ratio
of medians.

| Case | One batch | Elapsed time | Repeat estimate | Time ratio | Later promotions, old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two widths, large changes | 441.15 | 470.18 | 434.68 | 0.948 | 273 → 193 |
| Three widths, large changes | 410.27 | 402.28 | 407.17 | 0.964 | 210 → 131 |
| Two widths, small changes | 140.60 | 141.23 | 134.16 | 0.989 | 15 → 7 |
| Uniform, crowded | 316.97 | 294.49 | 299.92 | 1.005 | 255 → 180 |
| Uniform, few bottlenecks | 70.60 | 69.79 | 68.27 | 1.032 | 7 → 7 |

### What the compiler observes

The [estimator](../../../src/residopt/_promotion.py) keeps the elapsed-time
rule on solve one. For each still-deferred row, start counting opportunities
after its first verified solve with a new cut. Let $n$ be the number of
subsequent completed solves and $r$ the number of these solves that added
at least one cut for that row. The next decision uses

$$
p = (r + 1)/(n + 6).
$$

This is a smoothed estimate of the probability of needing at least one
cut per future solve. A Beta(1, 5) prior starts it at one in six. Repeated
cuts during the same solve contribute to measured work but count as a
single active solve. Quiet updates lower the rate. The estimate uses no
future updates. Failed solves and master-only calls supply no recurrence
observations. Pruning keeps the history. Switching backends resets the
measured work and preserves the repeat counts.

For $H$ future solves, the new estimate of avoided work is the smaller
of the original $T_i H/s$ and $pH$ times the average measured work per
active solve. Only solves with measured cut-only rounds enter that average.
The current solve can supply a partial timing observation, but enters the
repeat counts only after verification. A cut installed alongside a
promotion counts as activity without charging the rebuild as avoidable
work. The same row size charges and shared rebuild test apply to both
rules. The report exposes $p$, $r$ and $n$ as `cut_probability`,
`repeat_solves` and `opportunities` on each `PromotionEstimate`.

### Forecast checks and limitations

- The one-batch control supplies a common path for scoring. For each
  deferred row that adds cuts both on a previous solve and on this one,
  predict how many **subsequent** solves will need cuts for it. Score
  once per row per solve, before updating the history, and skip the last
  solve. The observed target is the number of future increases in that
  row's retained cut count. All control promotions here occurred during
  solve one.
- Across 3,821 mixed-width forecasts, mean absolute error was **1.17
  solves** for the smoothed estimate, 1.25 for a fixed one-in-six rate
  and 2.94 for the fraction of all prior solves that added a cut for
  the row. The elapsed-time rule makes no probability prediction.
  The CSV gives sums of absolute errors on control rows only. Divide
  by the total number of forecasts. These overlapping observations
  are correlated. On small margin changes alone the fixed rate was
  slightly better.
- As a check on unnecessary promotions, count later promotions for
  which the one-batch control never added a cut to the same row on any
  subsequent solve. This fell from 89 to 54 in the mixed cases, or
  17.9% to 16.3% of later promotions. All were observable on the control.
  The two strategies can visit different master solutions. This proxy
  cannot establish the value of an individual rewrite.
- Development used seeds 9800–9813 and 10100–10111. An early version
  pooled activity among rows of the same width. It did worse on mixed
  cases than a fixed rate in the second pilot. The final estimate uses
  each row's own history. Width still affects the cost of the LP.
  The prior is a heuristic chosen using synthetic examples.

### Reproduce the comparison

The [benchmark](../../../benchmarks/budgeted_linear.py) uses fresh seeds
10400–10417. Each of three plans occupies each position six times per
case, with both order directions and an untimed warmup. The two-width
cases use 120 resources, 52 products and widths 6 and 44. The three-width
case uses 108 resources, 48 products and widths 5, 16 and 40. Mixed cases
have closely spaced limits. Uniform controls use 96 resources, 48 products
and width 12. Margin changes are within 35% of the initial values, or
2% in the small-change case, which shares the initial two-width problem.

All 4,860 solves across 90 sequences and three plans passed the same
independent audits at 1e-6. Maximum violation was below 9.7e-11 and
maximum objective spread below 5.3e-11. The machine, solver settings
and timer match the elapsed-time study. Trace collection is timed and
the forecast replay is outside the timer. The CSV uses `adaptive` for one
batch, `cost_aware` for elapsed time and `recurrence` for the new rule.
The results reflect one timed run per plan and input on one machine.
Wall-clock measurements can affect the decisions as well as the timings.

```bash
uv run --locked python benchmarks/budgeted_linear.py --recurrence --csv tmp/benchmarks/recurrence.csv
```

## Incremental HiGHS promotion

**With in-place insertion, continuing promotion after solve one took
7.9% less time than freezing the formulation.** With a rebuild per
promotion batch it took 33.8% more. These are geometric means of paired
end-to-end time ratios across 54 sequences. The [raw measurements](incremental.csv)
include the first solve, with identical promotion decisions in each
continued and frozen pair. Only later solves can benefit from continued
adaptation. On solves 2–18 alone, the corresponding ratios were 0.910
with insertion and 1.362 with rebuilding.

| Resource limits | Continued / frozen, rebuild | Continued / frozen, insert | Continued wins with insertion |
| --- | ---: | ---: | ---: |
| Crowded, widths 6 and 44 | 1.728 | 1.014 | 5/18 |
| Crowded, width 12 | 1.574 | 0.913 | 15/18 |
| Few bottlenecks, width 12 | 0.880 | 0.844 | 15/18 |

The clearest reversal was on crowded, uniform-width rows. Mixed widths
still favored freezing slightly. With few bottlenecks only six sequences
had later promotions. The others measure timing variation. Summing all
54 elapsed times gives 13.44 seconds for continued insertion and 14.03
for frozen insertion, a 4.2% reduction. The geometric mean gives equal
weight to relative changes on short and long sequences.

### Separating model reuse from basis reuse

With unlimited batches, in-place promotion reduced native builds from
733 to 54 and took less time on all 54 inputs. Of 679 insertions, 118
preserved a valid basis directly and 561 needed repair. Clearing the
basis after insertion still saved 29.1% against rebuilding. Keeping or
repairing it saved a further 9.5% against clearing it and won 49 of 54
pairs. These percentages use paired geometric means.

Median milliseconds per 18-solve sequence, calculated separately for
each column. The first three columns use unlimited promotion. The last
two use insertion. Ratios above are computed per seed before aggregation.

| Resource limits | Rebuild | Insert, reset basis | Insert, warm basis | One batch | Cost-aware |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crowded, widths 6 and 44 | 800.50 | 498.11 | 421.73 | 432.09 | 420.49 |
| Crowded, width 12 | 469.40 | 284.82 | 252.57 | 285.13 | 253.08 |
| Few bottlenecks, width 12 | 68.47 | 62.24 | 61.73 | 63.95 | 63.02 |

Relative to rebuilding under the same policy, insertion reduced time
by 35.9% with unlimited batches, 9.7% with the repeat estimator and
5.7% with one batch. The cost-aware policy responded to cheaper updates,
increasing its batches from 125 to 242. With insertion it promoted 478
rows after solve one, versus 1,225 under unlimited promotion. Their
paired geometric mean times were within 0.5%, with 27 wins each.
Cheaper insertion makes unlimited promotion a stronger baseline for
future cost models.

All 8,748 timed solves passed. The largest independent violation was
below 7.3e-11 and the largest objective spread below 1.3e-11.

### What changes in HiGHS

The [native backend](../../../src/residopt/_highs.py) keeps the original
CVXPY inverse map. Each promoted block adds nonnegative, zero-cost
columns for the budget multipliers and slacks, followed by their exposure
and limit rows. Retiring cuts can shift both surviving cuts and previously
installed blocks. Their native row indices are updated so CVXPY receives
the corresponding dual values. The public problem remains a complete LP
that can be solved from scratch. A change to the original coefficient
matrix still rebuilds the entire formulation.

HiGHS can [extend a basis on insertion](https://github.com/ERGO-Code/HiGHS/blob/v1.15.1/highs/lp_data/HighsInterface.cpp#L1276-L1378).
[Deleting a nonbasic row](https://github.com/ERGO-Code/HiGHS/blob/v1.15.1/highs/lp_data/HighsInterface.cpp#L741-L774)
can leave too many basic variables. When a previously valid basis loses
validity but the status arrays still match the revised LP, Residopt
marks those statuses as `alien` and [asks HiGHS to check and repair them](https://github.com/ERGO-Code/HiGHS/blob/v1.15.1/highs/lp_data/Highs.cpp#L2595-L2655).
Counters measure validity immediately before reoptimization. They do
not track reuse of an LU factorization. A solver without a simplex basis
can still use incremental promotion.

### Controls and reproduction

- The [benchmark](../../../benchmarks/incremental_highs.py) uses 18 solves
  per product mix with margin changes up to 35%, uncertainty budget 2.5
  and the same machine and solver settings as the six-solve study.
  Mixed widths alternate between 6 and 44 across 120 resources and 52
  products. Both other cases have width 12, 96 resources and 48 products.
- Each case uses seeds 10800–10817, separate from the development trials.
  Each of the nine plans runs once per input after untimed warmups.
  Rotations in both directions put each plan in each position twice.
  The timer includes model construction, all solves, promotion and cut
  management, verification and independent checks. Input generation,
  cross-plan comparisons and file output are outside the timer.
- `adaptive` allows one promotion round. `unlimited` permits promotion
  on the second violation of each deferred row. `frozen` uses
  the unlimited rule through solve one, then disables further promotion.
  The benchmark checks identical first-solve promotion IDs and rounds
  within each frozen and continued pair. `recurrence` uses the cost-aware
  policy with repeat estimates. The measured price of the revised master
  includes insertion or rebuilding, so the policy can select different
  batches in each mode.
- `rebuild` recreates the native LP after each promotion. `insert` enables
  `incremental_highs=True`. The `reset` control uses insertion, skips basis
  repair and clears the basis after each update. This intervention can
  change presolve, solver trajectories and subsequent decisions. The
  comparison measures the effect of this warm start on the workload.
- Each solve checks all original rows, bounds and objective independently
  at 1e-6. The benchmark also checks promotion and cut counts, inserted
  dimensions and native builds. Results are from one machine and one
  synthetic family. A small difference may reflect timing noise.

```bash
uv run --locked python benchmarks/incremental_highs.py --csv tmp/benchmarks/incremental.csv
```

## Repeated policy comparisons

The [four-run follow-up](incremental_repeated.csv) repeats the eight main
policy and backend combinations on the original inputs. It omits the
basis reset control. [The formulation as an online decision](../../AdaptiveFormulations.md#when-is-it-worth-predicting-the-future)
reports the paired results for each workload. Both studies find that
the largest cost-aware gains came from avoiding expensive rebuilds on
crowded problems.

### Single runs and repeats

Each cell gives the geometric mean percentage change in total time and
the number of wins for the first policy. Negative means faster. The
three columns of 18 seeds are from the [original runs](incremental.csv).
The last two columns summarize those runs and the four fresh repetitions
separately. The repeats use the median per input and policy before pairing.

| Mode | Comparison | Few | Mixed | Uniform, crowded | Original, 54 | Repeated, 54 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rebuild | Simple vs freeze | −12.0% (11) | +72.8% (0) | +57.4% (0) | +33.8% (11) | +33.4% (13) |
| Rebuild | Cost-aware vs simple | +2.8% (4) | −43.0% (18) | −39.6% (18) | −29.3% (40) | −29.5% (44) |
| Rebuild | Cost-aware vs freeze | −9.5% (11) | −1.6% (9) | −5.0% (14) | −5.4% (34) | −6.0% (38) |
| Rebuild | One batch vs freeze | +0.9% (7) | −3.1% (15) | +0.2% (9) | −0.7% (31) | −1.4% (33) |
| Insert | Simple vs freeze | −15.6% (15) | +1.4% (5) | −8.7% (15) | −7.9% (35) | −7.8% (37) |
| Insert | Cost-aware vs simple | +1.5% (5) | −2.9% (12) | +0.2% (10) | −0.4% (27) | −0.8% (29) |
| Insert | Cost-aware vs freeze | −14.3% (14) | −1.5% (8) | −8.5% (13) | −8.3% (35) | −8.5% (42) |
| Insert | One batch vs freeze | 0.0% (8) | +0.3% (10) | +1.5% (5) | +0.6% (23) | +0.6% (21) |

The columns correspond to `few_long`, `mixed_long` and `shifting_long`.
All three use price changes up to 35%. Simple means `unlimited`, freeze
means `frozen`, cost-aware means `recurrence` and one batch means `adaptive`.
Only simple and freeze share first-solve promotions by design. On the
repeats, cost-aware differed from freeze on the first solve in at least
one repetition for 27 of 54 inputs with rebuilds and 14 with insertion.

### Work per 18-solve sequence

Each entry gives **milliseconds / master solves / cuts added**. Take the
median of each quantity over four runs per input, then the arithmetic
mean over the 18 inputs. Ratios of these means can differ from the
geometric means of paired ratios above.

| Mode | Policy | Few | Mixed | Uniform, crowded |
| --- | --- | ---: | ---: | ---: |
| Rebuild | Freeze | 80.4 / 26.8 / 10.3 | 459.9 / 66.7 / 218.5 | 295.3 / 60.5 / 196.9 |
| Rebuild | Simple | 67.3 / 20.3 / 3.0 | 794.8 / 40.2 / 72.4 | 469.7 / 39.8 / 62.3 |
| Rebuild | Cost-aware | 69.0 / 21.1 / 3.8 | 450.4 / 61.6 / 187.2 | 281.0 / 55.4 / 151.8 |
| Rebuild | One batch | 80.1 / 26.8 / 10.3 | 446.7 / 68.4 / 235.9 | 292.0 / 62.2 / 213.0 |
| Insert | Freeze | 75.3 / 26.8 / 10.3 | 421.9 / 66.6 / 217.7 | 278.3 / 60.6 / 196.9 |
| Insert | Simple | 62.0 / 20.3 / 3.0 | 424.8 / 40.2 / 72.4 | 251.7 / 39.8 / 62.3 |
| Insert | Cost-aware | 62.2 / 20.3 / 3.0 | 410.4 / 58.5 / 157.6 | 253.7 / 51.4 / 121.8 |
| Insert | One batch | 76.4 / 26.8 / 10.3 | 420.6 / 68.6 / 236.1 | 280.3 / 62.2 / 213.2 |

On mixed widths, simple promotion cut mean master solves from 66.6 to
40.2 with insertion but still took slightly longer than freezing. The
cost-aware rule used more masters than simple and finished sooner.
The LP being solved changes along with the number of solves.

### Protocol and validation

The [benchmark](../../../benchmarks/incremental_highs.py) uses the same
generator, seeds, solver settings, audit and timing boundary as the
[original experiment](#controls-and-reproduction). It starts a fresh
model for every trial. After warmup, each input runs two rotations of
the eight plans, four positions apart, each followed by its reverse.
All plans therefore have the same mean position on each input.
The few and uniform crowded cases share nominal and deviation matrices
at a given seed. The 54 pairs describe three workload designs, and the
repetitions measure variability on those same inputs.

The simple, frozen and one-batch policies repeated their solve and cut
counts exactly. The cost-aware policy uses observed time to choose rows.
Across its 108 input and backend combinations the number of master solves
varied in 26 and cuts added varied in 36. On mixed widths with insertion,
the median coefficient of variation of time across the four runs was
1.7% over 72 input and policy combinations (population standard deviation
divided by mean). Small differences warrant caution.

All 31,104 timed solves passed independent checks at 1e-6. The maximum
violation was below 7.3e-11 and maximum objective spread across plans
and repetitions below 9.7e-12.

Summarize either saved design or run fresh measurements with a new path.

```bash
study=docs/benchmark_validation/budget
uv run --locked python benchmarks/incremental_highs.py --summarize "$study/incremental.csv"
uv run --locked python benchmarks/incremental_highs.py --summarize "$study/incremental_repeated.csv"
uv run --locked python benchmarks/incremental_highs.py --repeated --csv tmp/benchmarks/incremental_repeated.csv
```
