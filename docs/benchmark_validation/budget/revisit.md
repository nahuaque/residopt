# Should the compiler finish after observing two updates?

**The first two updates were a poor guide to the next fifteen.** Across
288 sequences from six synthetic LP families, a rule that revisited
the formulation after solve three took 6.2% longer than the
[initial size rule](initial_plan.md), 4.8% longer than full compilation
and 1.5% longer than unlimited incremental promotion. The rule stays
experimental.

The clearest example is procurement. Start with cuts and promote a row
on its second violation. After solve three, either compile all remaining
rows (finish) or continue promoting individual rows (unlimited).
**Finishing won 24 of 24 comparisons when later updates were large, and
2 of 24 when they were small.** Each early history led to both futures.
The policy had to choose before it knew which one would follow.

This is a test of a particular timing decision. Every early history
is followed equally often by each update range. By construction, the
early range gives no information about which range comes next. It can
still affect the current formulation through the cuts, promoted rows
and solver state accumulated so far.

## What the checkpoint achieved

The [revisit policy](#decision-and-controls) finishes if an objective
coefficient or demand changed by more than 10% during the first two
updates. It chose finish on all 144 paths with large early changes.
On eight of those paths, every row was already compiled. The other
136 required a new batch. Measuring movement and deciding took a
median of 10.3 µs across 1,152 trials.

Each entry gives a geometric mean of paired time ratios with a 95%
bootstrap interval. Values below 1 favor the numerator. The first
two columns cover 144 sequences each. Wins use all 288 sequences.
Chosen branch uses the independent timing of whichever continuation
the rule selected. Best continuation takes the faster of finish and
unlimited on each path in hindsight.

| Revisit divided by | Same range | Range switched | All | Wins for revisit |
| --- | ---: | ---: | ---: | ---: |
| Full | 0.999 [0.985, 1.012] | 1.099 [1.084, 1.114] | 1.048 [1.035, 1.060] | 107/288 |
| Unlimited | 0.983 [0.976, 0.991] | 1.049 [1.043, 1.055] | 1.015 [1.010, 1.020] | 119/288 |
| Size | 1.025 [1.015, 1.036] | 1.100 [1.090, 1.110] | 1.062 [1.053, 1.071] | 98/288 |
| Freeze | 0.921 [0.909, 0.934] | 0.987 [0.970, 1.004] | 0.954 [0.940, 0.967] | 143/288 |
| Finish | 0.934 [0.927, 0.941] | 1.036 [1.028, 1.045] | 0.984 [0.978, 0.989] | 163/288 |
| Chosen branch | 1.000 [0.996, 1.003] | 1.000 [0.997, 1.003] | 1.000 [0.998, 1.002] | 144/288 |
| Best continuation | 1.011 [1.006, 1.016] | 1.095 [1.087, 1.104] | 1.052 [1.048, 1.057] | 70/288 |

### Did the update range persist?

When the update range persisted, revisiting saved 1.7% against unlimited.
When it changed, revisiting cost 4.9% more. The size rule was faster
on average in both groups. The arrow separates the two early updates
from the following fifteen. Each row has 72 sequences.

| Updates | Revisit / full | Revisit / unlimited | Revisit / size | Finish / unlimited |
| --- | ---: | ---: | ---: | ---: |
| Small → small | 0.975 [0.955, 0.994] | 1.000 [0.995, 1.006] | 1.037 [1.026, 1.048] | 1.146 [1.130, 1.163] |
| Small → large | 1.063 [1.044, 1.082] | 0.997 [0.993, 1.001] | 1.054 [1.046, 1.062] | 0.931 [0.917, 0.945] |
| Large → small | 1.137 [1.119, 1.154] | 1.103 [1.090, 1.117] | 1.148 [1.133, 1.164] | 1.100 [1.087, 1.115] |
| Large → large | 1.023 [1.012, 1.034] | 0.967 [0.953, 0.980] | 1.014 [0.998, 1.030] | 0.968 [0.955, 0.980] |

For example, after two large updates the policy always finished.
Against unlimited that saved 3.3% if large changes continued and cost
10.3% if the updates became small. After two small updates it always
continued with unlimited, missing the 6.9% saving available from
finishing when large changes followed.

## How much could better decisions save?

We used the measured end-to-end times of finish and unlimited to compare
three hindsight choices. Both policies pay for the same first three
solves. For a group of paths we choose the branch with the lower
geometric mean time on that group.

1. Choose once per starting LP, sharing one decision across four paths.
2. Choose once per observed history, sharing one decision across its
   two possible futures.
3. Choose separately for each complete path, knowing the future.

The first choice cost only **0.12%** more than the second (95% interval
0.06–0.19%). The second cost **2.7%** more than the third. The actual
rule picked the faster continuation on 139 of 288 paths. Its chosen
branch cost 2.5% more than the best choice per observed history.

The faster continuation changed across **95 of 144** paired futures.
Timing noise can flip the winner, particularly when both branches have
the same work. As a sensitivity check, 61 pairs still reversed when the
slower continuation had to cost over 1.05× the faster one in **both**
futures. This margin was chosen after measurement.

Even with free selection and advance knowledge, the best continuation
took 1.009× the time of the size rule overall (1.001–1.017×). In routing,
waiting three solves left it 28.5% slower than compiling up front.
These comparisons concern only the two measured continuations at this
checkpoint. Selection on noisy medians can exaggerate the savings.

## Results by family

Each family contributes 48 sequences. Finishing helped on some blending
and procurement paths. The size rule chose full compilation on routing,
where the cost of starting on cuts was largest in relative terms.

| Family | Revisit / full | Revisit / unlimited | Revisit / size | Finish / unlimited | Best continuation / full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production | 0.895 [0.869, 0.922] | 1.041 [1.020, 1.062] | 1.044 [1.023, 1.065] | 1.090 [1.050, 1.130] | 0.839 [0.810, 0.868] |
| Blending | 0.986 [0.961, 1.012] | 0.988 [0.978, 0.998] | 0.990 [0.981, 0.999] | 0.987 [0.970, 1.003] | 0.926 [0.901, 0.948] |
| Routing | 1.330 [1.278, 1.385] | 1.021 [1.015, 1.027] | 1.329 [1.277, 1.381] | 1.034 [1.022, 1.046] | 1.285 [1.240, 1.331] |
| Staffing | 1.082 [1.057, 1.109] | 1.038 [1.028, 1.047] | 1.033 [1.021, 1.044] | 1.071 [1.052, 1.090] | 1.040 [1.009, 1.072] |
| Allocation | 1.096 [1.071, 1.121] | 1.010 [1.001, 1.019] | 1.011 [1.003, 1.021] | 1.017 [1.004, 1.031] | 1.063 [1.043, 1.084] |
| Procurement | 0.950 [0.919, 0.981] | 0.996 [0.984, 1.009] | 0.999 [0.985, 1.014] | 0.998 [0.971, 1.026] | 0.882 [0.847, 0.916] |
| All | 1.048 [1.035, 1.060] | 1.015 [1.010, 1.020] | 1.062 [1.053, 1.071] | 1.032 [1.023, 1.042] | 0.996 [0.982, 1.008] |

### Elapsed milliseconds per 18-solve sequence

Median across sequences after taking the median of four repetitions in
each cell. Ratios above pair times before aggregation.

| Family | Full | Unlimited | Size | Freeze | Finish | Revisit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Production | 84.2 | 68.9 | 69.8 | 64.4 | 77.6 | 76.1 |
| Blending | 103.3 | 108.4 | 108.7 | 121.9 | 99.8 | 105.3 |
| Routing | 23.1 | 30.1 | 23.3 | 29.4 | 30.6 | 30.7 |
| Staffing | 44.6 | 47.4 | 48.2 | 50.1 | 51.1 | 50.3 |
| Allocation | 63.7 | 68.8 | 69.6 | 71.7 | 68.6 | 72.0 |
| Procurement | 47.4 | 50.0 | 50.1 | 55.0 | 47.4 | 48.5 |

### What did waiting cost?

Times are in milliseconds. The first three solves include construction.
The rest includes the decision, any assembly and insertion, and the final
15 verified solves. Rows added counts robust constraints compiled at the
checkpoint under finish. Assembly is the part of that time spent preparing
the new formulation before the next solve. Masters saved compares the
number of remaining master solves under unlimited with the 15 needed
under finish. Values are means of per-sequence medians.

| Family | First 3, full | First 3, unlimited | Rest, full | Rest, unlimited | Rest, finish | Rows added | Assembly | Masters saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production | 19.41 | 21.60 | 64.46 | 51.01 | 55.51 | 24.96 | 2.08 | 3.92 |
| Blending | 22.57 | 29.27 | 83.90 | 78.33 | 72.68 | 10.71 | 1.37 | 4.44 |
| Routing | 9.19 | 13.91 | 13.89 | 16.40 | 17.34 | 2.33 | 0.85 | 0.77 |
| Staffing | 12.86 | 16.14 | 34.84 | 33.73 | 36.77 | 5.46 | 1.11 | 1.08 |
| Allocation | 15.76 | 21.67 | 48.49 | 48.10 | 48.44 | 1.96 | 0.78 | 1.06 |
| Procurement | 13.06 | 11.99 | 36.08 | 36.50 | 34.63 | 12.42 | 1.44 | 6.42 |

In production, finishing saved 3.92 master solves on average but added
about 25 permanent counterparts. The remaining work took 55.51 ms
versus 51.01 ms for unlimited. In procurement, finishing saved 6.42
master solves and reduced mean remaining time from 36.50 to 34.63 ms.
The paired ratios show how these averages combine different futures.

All **124,416 timed solves** passed the independent checks at 1e-6.
The maximum measured violation was 5.14 × 10⁻¹² and the largest
objective spread, including 5,184 reference solves, was 4.26 × 10⁻¹³.

## Decision and controls

The [experiment](../../../benchmarks/revisit.py) asks whether two observed
updates justify compiling all remaining rows. All policies solve the same
continuous budgeted LP for 18 steps. Every robust row has an exact LP
counterpart and a one-sided uncertainty budget of 2.5. We fixed the
decision point and threshold before measuring the test seeds.

| Policy | CSV arm | Action |
| --- | --- | --- |
| Full | `full` | Compile the full batched counterpart before solving. |
| Unlimited | `unlimited` | Start on cuts. Permanently compile a row on its second violation, with no batch limit. |
| Size | `initial` | Apply the [initial size rule](initial_plan.md#decision-before-solve-one) before solving. It picks full for routing and unlimited elsewhere here. |
| Freeze | `frozen` | Match unlimited on solve one, then stop promoting rows and retain cuts. |
| Finish | `finish` | Match unlimited for three solves, then compile every remaining row before the next update. |
| Revisit | `revisit` | Match unlimited for three solves. Choose between finish and unlimited using the two updates observed so far. |

**Revisit** checks each cost coefficient and deterministic demand against
its initial value. If any absolute relative change exceeds 10% on solve
two or three, finish. Otherwise continue unlimited promotion. Initial
values are nonzero in these generators. Revisit receives only past and
current data. It makes no other workload-level decision. An ordinary
second-violation promotion can still happen on any solve while rows
remain deferred.

The [trial](../../../benchmarks/promotion_families.py) uses the compiler's
internal installation routine for this experiment. A completion batch
uses the authorized exact rewrites and removes the corresponding scenario
cuts. Certificates record the checkpoint decision separately from the
usual violation-based reason. The next master synchronizes cuts and
inserts the new columns and rows into the persistent HiGHS model. Every
trial must use one native build, with no rebuild on insertion. There is
no change to the public strategy defaults.

## Matched inputs

The [six generators](initial_plan.md#matched-inputs) use fresh sizes and
12 seeds each. For every starting LP, the same random draws produce
four paths. Updates on solves 2–3 are small (up to ±2%) or large
(up to ±30%) relative to the starting values. Independently, solves
4–18 use one of the same two ranges. The following update is never
visible to the checkpoint. Each early history has two continuations
with identical starting LPs and first three solves. All four paths
have equal weight. In the CSV, the suffix of `family` identifies the
early range and `regime` identifies the later range.

| Family | Seeds | Decisions | Robust rows | Uncertain entries per row | Changes |
| --- | --- | ---: | ---: | --- | --- |
| Production | 18000–18011 | 28 | 40 | 6 and 22 | Product margins |
| Blending | 18100–18111 | 32 | 30 | 8 and 32 | Ingredient prices |
| Routing | 18200–18211 | 198 | 9 | 22 | Demand transfers across commodity pairs |
| Staffing | 18300–18311 | 60 | 20 | 18 | Shift wages |
| Allocation | 18400–18411 | 56 | 16 | 32 | Asset returns |
| Procurement | 18500–18511 | 48 | 16 | 32 | Supplier costs |

Routing uses 22 commodities and nine hubs of capacity 3.3. Staffing
uses a repeating 20-period cycle. Allocation and procurement keep
the earlier unit budget and group purchase requirements, respectively.
The robust coefficients and limits stay fixed along a path.

## Timing and checks

We use the [same software and solver settings](README.md#protocol) and
[verification protocol](enforcement.md#timing-and-checks) as the previous
studies. One pilot (seed 43) and one warmup (42) are excluded. Each
policy gets a fresh model on each of four repetitions per sequence.
Two orders and their reverses balance each position and each ordered
pair of adjacent policies eight times per family and path across the
12 seeds. Family and path order are shuffled within each seed block.

Elapsed time includes planning, construction, all 18 solves, verification,
the checkpoint decision and any insertion. The first three solves count
in full. `prefix_seconds` ends after solve three. `checkpoint_seconds`
times the decision, including the input slices. `assembly_seconds` covers
collecting the remaining rows and building their counterparts. Native
insertion is charged within solve four. `completed` counts newly installed
rows at the checkpoint. `promoted` includes both ordinary promotions and
checkpoint installations. Input generation, reference solves, independent
audits and file output are outside the timer.

The reference is a separately assembled CVXPY LP. Each update must match
its objective and pass independent checks of the original robust rows,
bounds, balances and recomputed objective at 1e-6. We also check the
spread across every measured objective and the reference. For matching
histories the saved promotion events, counts of cuts and masters, and
native dimensions through solve three must agree. Each timed selection
must reproduce its separately timed branch's work. Finishing must leave
zero cuts, the full LP dimensions and one master per remaining solve.

We divide median times over four repetitions on each path, then take
geometric means. A win requires a strictly lower median. Intervals are
the 2.5th and 97.5th percentiles over 10,000 bootstrap samples, drawing
starting LPs within each family and retaining all four paths together.
These describe variation on synthetic inputs on one machine, with no
adjustment for multiple comparisons. Results depend on the 18-solve
horizon and the chosen mixture of stable and changing workloads.

## Reproduce

From the repository root, validate and summarize the [saved trials](revisit.csv).

```bash
uv run --locked python benchmarks/revisit.py --summarize docs/benchmark_validation/budget/revisit.csv
```

Choose a fresh path to repeat the timings.

```bash
uv run --locked python benchmarks/revisit.py --csv tmp/benchmarks/revisit.csv
uv run --locked python benchmarks/revisit.py --summarize tmp/benchmarks/revisit.csv
```
