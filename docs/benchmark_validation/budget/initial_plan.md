# Can LP size predict when to compile up front?

**The size rule worked for routing but did not reliably beat full
compilation.** We tested a choice between compiling every robust row
and starting with cuts, then promoting rows on their second violation.
On 160 fresh sequences, including selection time, the rule took 5.3%
less time than always using unlimited promotion and 12.8% less than the
existing LP selector. It took **1.0% more time than always compiling**,
with a 95% bootstrap interval for the time ratio of 0.998–1.022.

The [rule](#decision-before-solve-one) picked the faster method on all
20 routing sequences but only 4 of 20 smaller blends. It chose promotion
for wide allocation and wide procurement, which have exactly the same
dimensions. Full compilation won 18 of 20 wide allocation comparisons.
In procurement the size of the updates could reverse the ranking.

**Keep the rule experimental.** The current evidence supports timing full
compilation as a baseline even when allowing later promotions substantially
improves a cuts-based plan. On smaller blends with large price changes,
continued promotion saved 27.7% against freezing after the first solve.
It still cost 10.8% more than compiling up front.

## How often did the rule choose well?

The first three columns after shape use the separate timings of full and
unlimited. Count how often the chosen method was faster, how often it
cost over 5% more than the faster method, and its worst time ratio.
The 5% band is descriptive. The last three columns use the independently
timed run of the rule, including the decision. Values below 1 favor the
rule. All ratios aggregate paired medians by geometric mean.

| Shape | Faster choice | Over 5% slower | Worst ratio | Rule / full | Rule / unlimited | Rule / selector |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Production | 15/20 | 3 | 1.095 | 0.946 | 1.002 | 1.024 |
| Blending | 4/20 | 11 | 1.312 | 1.076 | 1.008 | 0.820 |
| Routing | 20/20 | 0 | 1.000 | 0.987 | 0.763 | 0.649 |
| Staffing | 13/20 | 5 | 1.223 | 0.999 | 1.006 | 0.992 |
| Allocation, narrow | 18/20 | 1 | 1.072 | 1.000 | 0.800 | 1.004 |
| Allocation, wide | 2/20 | 16 | 1.269 | 1.105 | 1.007 | 0.772 |
| Procurement, narrow | 8/20 | 11 | 1.354 | 0.986 | 1.034 | 0.983 |
| Procurement, wide | 9/20 | 9 | 1.229 | 0.990 | 1.002 | 0.811 |
| All | 89/160 | 56 | 1.354 | 1.010 | 0.947 | 0.872 |

**How much did selection cost?** Counting the auxiliary variables and
deciding took a median 3.1 µs over 640 calls. The maximum was 46.5 µs.
The rule took 1.000× the independently timed chosen branch overall
(0.996–1.003). Small differences between runs of the same method reflect
timing variation. Both selectors reproduced the work of their chosen
methods on every repetition.

**What did the relative cutoff add?** Using only the absolute limit of
192 would switch routing to unlimited and leave all other decisions
unchanged. Using the separate branch medians, the relative cutoff saved
22.7% on routing and 3.2% overall. This offline comparison holds the
two candidate policies fixed. Comparing with the existing selector also
changes whether the compiler screens for active constraints.

## What can the starting LP tell us?

In **25 of 80 matched pairs** the faster method differed between the
two update sizes, even though the entire first LP was identical.
For wide procurement this happened on 9 of 10 pairs. Unlimited
promotion saved 16.2% against full compilation with ±2% updates and
cost 16.4% more with ±30% updates.

To measure the cost of making one decision before seeing the updates,
choose the better of full and unlimited in hindsight for each starting
LP, minimizing the geometric mean across both continuations. Compare
that shared choice with choosing freely on each continuation.

- Even the best shared choice cost **1.3%** extra overall (1.009–1.017×)
  and **6.2%** extra on wide procurement (1.039–1.085×).
- The size rule's chosen branch cost **3.6%** more than the best shared
  choice overall and **5.0%** more than choosing freely.

This is an exploratory bound on the recorded medians for two policies
with equally weighted continuations. It includes timing noise. A rule
using only the first LP has to make the same choice for both. A policy
that can observe the update process or change course has more options.
The [checkpoint experiment](revisit.md) measures the value of revisiting
the choice after solve three.

### Effect of the update size

Ratios below 1 favor unlimited promotion. Freeze matches its first solve,
then disables further promotions. Brackets give 95% bootstrap intervals.

| Shape | Unlimited / full ±2% | Unlimited / full ±30% | Unlimited / freeze ±2% | Unlimited / freeze ±30% |
| --- | ---: | ---: | ---: | ---: |
| Production | 0.903 [0.855, 0.957] | 0.988 [0.950, 1.028] | 1.024 [0.993, 1.062] | 0.948 [0.914, 0.981] |
| Blending | 1.028 [0.967, 1.100] | 1.108 [1.057, 1.159] | 1.029 [0.996, 1.065] | 0.723 [0.683, 0.768] |
| Routing | 1.260 [1.199, 1.327] | 1.327 [1.261, 1.404] | 0.987 [0.972, 0.997] | 1.028 [0.997, 1.061] |
| Staffing | 0.996 [0.963, 1.038] | 0.989 [0.935, 1.055] | 1.006 [0.992, 1.023] | 0.935 [0.855, 1.006] |
| Allocation, narrow | 1.123 [1.057, 1.184] | 1.392 [1.345, 1.444] | 1.024 [1.005, 1.047] | 0.780 [0.709, 0.847] |
| Allocation, wide | 1.082 [1.033, 1.126] | 1.114 [1.066, 1.165] | 0.986 [0.975, 0.998] | 0.845 [0.735, 0.949] |
| Procurement, narrow | 0.854 [0.809, 0.909] | 1.064 [1.000, 1.134] | 1.004 [0.980, 1.031] | 1.010 [0.961, 1.061] |
| Procurement, wide | 0.838 [0.793, 0.890] | 1.164 [1.124, 1.202] | 1.020 [0.979, 1.067] | 0.713 [0.659, 0.775] |

## End-to-end results

The numerator is the timed rule. Resized covers the four familiar
generators at new sizes. New covers allocation and procurement at two
widths each. Each group contributes 80 sequences. Wins count strictly
lower median times for the rule.

Best of two takes the lower measured time of full and unlimited for
each sequence. Best fixed takes the lowest among full, cuts, screening
and the static width rule. Both use hindsight. Chosen branch uses the
separately timed policy selected by the rule. Selection across noisy
timings can exaggerate the advantage of hindsight.

| Denominator | Resized | New | All | Wins for rule |
| --- | ---: | ---: | ---: | ---: |
| Full | 1.001 [0.981, 1.022] | 1.019 [1.006, 1.032] | 1.010 [0.998, 1.022] | 81/160 |
| Cuts | 0.473 [0.456, 0.491] | 0.629 [0.595, 0.666] | 0.546 [0.528, 0.564] | 144/160 |
| Screen | 0.857 [0.834, 0.880] | 0.818 [0.791, 0.846] | 0.837 [0.819, 0.856] | 123/160 |
| Width | 0.476 [0.457, 0.495] | 0.711 [0.686, 0.736] | 0.581 [0.566, 0.597] | 137/160 |
| One batch | 0.858 [0.837, 0.878] | 0.838 [0.806, 0.873] | 0.848 [0.829, 0.868] | 107/160 |
| Freeze | 0.896 [0.880, 0.910] | 0.874 [0.851, 0.897] | 0.885 [0.871, 0.898] | 109/160 |
| Unlimited | 0.938 [0.928, 0.948] | 0.956 [0.942, 0.971] | 0.947 [0.938, 0.956] | 90/160 |
| Cost-aware | 0.937 [0.925, 0.948] | 0.950 [0.933, 0.967] | 0.944 [0.933, 0.954] | 107/160 |
| LP selector | 0.857 [0.835, 0.880] | 0.886 [0.866, 0.907] | 0.872 [0.857, 0.887] | 115/160 |
| Best of two | 1.031 [1.018, 1.047] | 1.068 [1.056, 1.081] | 1.050 [1.040, 1.060] | 50/160 |
| Best fixed | 1.031 [1.013, 1.051] | 1.070 [1.055, 1.085] | 1.050 [1.038, 1.063] | 50/160 |
| Chosen branch | 1.001 [0.996, 1.006] | 0.999 [0.993, 1.004] | 1.000 [0.996, 1.003] | 81/160 |

### Median milliseconds per 18-solve sequence

Each cell takes the median across 20 sequences after reducing four
repetitions per policy and input to a median. Dividing these cells
can differ from pairing first.

| Shape | Full | Cuts | Screen | Width | One batch | Freeze | Unlimited | Cost-aware | LP selector | Rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production | 56.6 | 76.9 | 51.4 | 75.2 | 53.1 | 53.8 | 54.4 | 54.2 | 50.8 | 54.6 |
| Blending | 63.5 | 177.7 | 95.0 | 154.6 | 93.7 | 80.1 | 68.9 | 68.5 | 94.5 | 71.1 |
| Routing | 25.3 | 39.5 | 36.4 | 38.9 | 32.7 | 32.2 | 33.6 | 33.8 | 37.3 | 25.3 |
| Staffing | 36.3 | 123.9 | 35.8 | 125.0 | 35.0 | 36.0 | 36.4 | 36.4 | 36.7 | 37.6 |
| Allocation, narrow | 27.3 | 44.3 | 35.5 | 27.7 | 40.7 | 40.2 | 34.3 | 33.8 | 26.8 | 26.9 |
| Allocation, wide | 40.3 | 139.0 | 48.2 | 139.6 | 46.4 | 44.9 | 44.0 | 43.9 | 48.7 | 43.5 |
| Procurement, narrow | 25.7 | 27.4 | 27.4 | 26.3 | 25.1 | 24.8 | 25.5 | 27.5 | 26.2 | 25.3 |
| Procurement, wide | 33.7 | 47.0 | 41.0 | 47.0 | 35.7 | 41.2 | 35.2 | 35.8 | 42.9 | 35.8 |

All **115,200 timed solves** passed the independent checks at 1e-6.
The largest constraint violation was 2.44 × 10⁻⁷. The maximum objective
spread, including 2,880 separate reference solves, was 8.07 × 10⁻⁹.

## Decision before solve one

The [benchmark](../../../benchmarks/initial_plan.py) counts auxiliary
variables in a full budget counterpart. Every row here is eligible for
the exact rewrite and needs one threshold plus one slack per uncertain
coefficient. With `n` original decision variables, the rule is

```python
auxiliaries = len(losses) + np.count_nonzero(losses)
plan = "full" if auxiliaries <= max(192, 2 * n) else "unlimited"
```

Full compiles every row in a batch. Unlimited starts with scenario
cuts and permanently compiles a row on its second violation using
incremental insertion in HiGHS. The rule sees only the deviation matrix.
It uses no family labels, observed timings, forecasts, nominal solutions
or future updates. Timing includes scanning the dense matrix and choosing
the plan. The rule is experimental and lives in the benchmark.

The 192 cutoff comes from [`LPStrategySelector`](../../guides/linear-programs.md#strategy-selector-for-robust-lps).
We added a relative limit of two auxiliaries per original decision to
allow a larger counterpart when the original LP is already large. This
choice was motivated by the [earlier routing and blending results](enforcement.md)
and fixed before timing the new sample. Only routing here exercises
the relative limit. These data cannot identify an optimal multiplier.

The comparison includes all [eight previous policies](enforcement.md#what-we-compared)
and a separate timed run of `LPStrategySelector()` with initialized
parameters. The existing selector compiles both narrow cases up front.
Elsewhere it solves the nominal LP once and compiles active rows.
Even the largest full expansion here fits within its 1,024 active
variable limit, so its adaptive branch is untested in this comparison.

## Matched inputs

The four earlier generators use new dimensions. Two additional generators
each supply narrow and wide variants. Each row in the table has ten
seeds and two price, wage or demand update sizes, ±2% and ±30%.
Each sequence has 18 solves and a one-sided uncertainty budget of 2.5.

| Shape | Seeds | Decisions | Robust rows | Widths | Auxiliaries | Rule |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Production | 17000–17009 | 24 | 32 | 6 and 20 | 448 | Unlimited |
| Blending | 17100–17109 | 28 | 24 | 6 and 28 | 432 | Unlimited |
| Routing | 17200–17209 | 240 | 10 | 24 | 250 | Full |
| Staffing | 17300–17309 | 48 | 16 | 18 | 304 | Unlimited |
| Allocation, narrow | 17400–17409 | 48 | 12 | 8 | 108 | Full |
| Allocation, wide | 17400–17409 | 48 | 12 | 24 | 300 | Unlimited |
| Procurement, narrow | 17500–17509 | 48 | 12 | 8 | 108 | Full |
| Procurement, wide | 17500–17509 | 48 | 12 | 24 | 300 | Unlimited |

Routing splits 24 commodities over ten hubs of capacity 3.2. Staffing
covers a repeating 16-period cycle with shifts lasting 4, 6 or 8 periods.
The [original generators](enforcement.md#workloads) describe the remaining
production, blending, routing and staffing assumptions.

Allocation maximizes return with a unit budget, a 12% cap per asset and
12 limits on uncertain exposure. Equal weights are robustly feasible.
Procurement minimizes cost with four supplier groups, exactly three units
from each group and 12 minimum requirements on uncertain yields.
Ordering a quarter unit from each supplier is robustly feasible.

In both new families, the nominal matrix, limits, objective path and
balances are identical across widths. The eight uncertain coefficients
per row in the narrow case retain their deviations in the wide case,
which adds 16 more. This changes both the expansion size and the
uncertainty set. A wider counterpart can also change the optimal solution
and the work needed for separation.

## Measurement and validation

We used the [same software, HiGHS options](README.md#protocol) and
[shared trial](../../../benchmarks/promotion_families.py) as in the
eight-policy comparison. The timer includes model construction,
selection, any nominal screen, all updates, master solves, promotion,
final verification and recording native dimensions. Generating data,
solving the reference LP, independent audits and file output are outside
the timer. The warmup (seed 42) and pilot (43) are separate.

Each plan gets four fresh runs per sequence, in two orders and their
reverses. Within a shape and update size, each policy takes each position
four times and each ordered pair of distinct policies appears consecutively
four times. The schedule shuffles shapes and update sizes within each
seed block.

Each update must pass the [original checks](enforcement.md#timing-and-checks)
on status, objective, bounds, balances, robust rows and native LP edits.
The reference is a separately assembled CVXPY counterpart. Freeze and
unlimited must have identical first-solve promotion events. Both selectors
must reproduce their chosen plan's master and cut counts, promotion counts,
first-solve events and native dimensions at every solve.

For each sequence take the median of four end-to-end times per policy
before dividing. Report geometric means of paired ratios and percentile
intervals from 10,000 bootstrap samples. Resample ten seeds independently
within each of six families, keeping widths and update sizes together.
Every shape gets equal weight overall. The two new generators jointly
account for half the sequences. Intervals describe input variation on
one machine with no multiple-comparison adjustment. The sample covers
one horizon and one uncertainty budget, all on synthetic continuous LPs.

## Reproduce

Validate and summarize the [saved trials](initial_plan.csv) from the
repository root.

```bash
uv run --locked python benchmarks/initial_plan.py --summarize docs/benchmark_validation/budget/initial_plan.csv
```

To time the ten policies again, choose an unused output path.

```bash
uv run --locked python benchmarks/initial_plan.py --csv tmp/benchmarks/initial_plan.csv
uv run --locked python benchmarks/initial_plan.py --summarize tmp/benchmarks/initial_plan.csv
```
