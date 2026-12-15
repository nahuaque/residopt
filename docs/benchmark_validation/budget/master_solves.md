# Estimating avoided master solves

**The new estimate closed most of the gap in master solves. Unlimited
incremental promotion remained the stronger baseline.** On 192 matched
sequences the new policy took 0.33% more time than unlimited promotion
and won 71 comparisons. The paired 95% bootstrap interval for the time
ratio was 0.9994–1.0069. The measurements do not establish a speedup.

Against the previous cost-aware rule the new one took 0.84% less time
and won 104 comparisons. The clearest gain came on blends with large
price changes, where it took 7.1% less time and won 30 of 32 pairs.
In routing the previous rule was faster on average at both update sizes.
The new option is experimental and leaves existing policy defaults intact.

## End-to-end time

Each column compares the new rule to one baseline. Ratios below one
favor the new rule. Wins count strictly lower per-sequence median times.
The [initial measurements](master_solves.csv) and [replication](master_solves_replication.csv)
use disjoint starting LPs. Initial and replication time ratios against
unlimited promotion were 1.0049 and 1.0016 respectively.

| Family | Updates | vs. unlimited | Wins | vs. previous cost rule | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blending | ±2% | 1.0056 | 12/32 | 0.9886 | 15/32 |
| Blending | ±30% | 1.0157 | 11/32 | 0.9289 | 30/32 |
| Routing | ±2% | 1.0043 | 6/32 | 1.0131 | 13/32 |
| Routing | ±30% | 0.9950 | 15/32 | 1.0245 | 14/32 |
| Staffing | ±2% | 0.9979 | 14/32 | 1.0142 | 11/32 |
| Staffing | ±30% | 1.0011 | 13/32 | 0.9835 | 21/32 |
| All | Both | **1.0033** | **71/192** | **0.9916** | **104/192** |

The pooled interval against the previous rule is 0.9836–0.9997.
Summing the 192 median times gives 14.62 seconds for unlimited promotion,
15.31 for the previous rule and 14.74 for the new rule. Sums give more
weight to the slower blends. The following counts include all six
repetitions per policy.

| Policy | Master solves | Cuts added | Promoted constraints | Promotion batches |
| --- | ---: | ---: | ---: | ---: |
| Unlimited | 27,510 | 22,446 | 19,614 | 4,890 |
| Previous cost rule | 31,549 | 31,918 | 17,338 | 2,972 |
| Master estimate | 28,002 | 23,674 | 19,065 | 4,278 |

The previous rule required 4,039 more masters than unlimited promotion.
The new one required 492 more, closing 87.8% of that gap. It used 12.5%
fewer batches than unlimited promotion. Fewer batches did not offset the
additional separation and decision work across these workloads.

All 62,208 timed solves and 3,456 reference solves passed. The largest
independently measured violation on the timed paths was below 2.8e-7.
The maximum objective spread including the reference LP was below 6.6e-9.

## Did a specific batch save master solves?

A separate [replay](master_solves_audit.csv) and [replication](master_solves_audit_replication.csv)
test the predicted counts. Start with unlimited promotion during solve one.
On subsequent solves, take the first nonempty batch proposed before the
shared update charge. Record its forecast on a control path that keeps
using cuts. Rerun the same input and force exactly that batch instead.
Disable all other promotions after solve one on both paths. Check the
same decision history up to intervention, the installed batch, and
objective agreement against the full LP. Count the difference in extra
masters on updates **after** the intervention solve. A negative value
means the revised LP needed more rounds. The CSV's `accepted` records
whether the batch would have cleared the shared charge on the control.

Of 192 sequences, 132 had such a proposal. The remaining 60 stay in
the files with empty intervention fields. The batch saved future masters
in 73 cases, had no effect in 53 and increased the count in six. Across
these 132 decisions the mean forecast was **1.49** avoided masters
and the mean observation was **2.58**. Mean absolute error was 2.48
masters, compared with 2.70 for predicting zero every time. Median
absolute error was 1.19 versus 1.00 for zero.

| Workload with ±30% changes | Proposals | Mean forecast | Mean observed |
| --- | ---: | ---: | ---: |
| Blending | 32 | 2.08 | 5.94 |
| Routing | 29 | 1.97 | 1.10 |
| Staffing | 30 | 1.20 | 3.30 |

The estimator missed large savings in some blends and staffing sequences
and overestimated savings on routing. Individual decisions ranged from
three extra masters to 28 saved. The model cannot predict a negative
saving. The replay is conditional on a proposal and a frozen continuation.
It tests one decision per eligible sequence and cannot measure the value
of all the overlapping decisions in a fully adaptive run.

A [separate construction](separation_gap.md) shows how a negative saving
can arise. Promoting one row can prevent another row from discovering
a useful cut early. The replay alone cannot identify the cause of the
six observed increases.

## How the forecast works

A **master solve** is one optimization of the current LP. A parameter
update needs a first master even if every row is compiled. Each further
round of cuts needs one additional master, however many rows add cuts
together. The [estimator](../../../src/residopt/_promotion.py) compares
two forecasts for the remaining $H$ updates, excluding the current solve.
Both choices need an immediate follow-up master.

1. For a row that has generated a cut, estimate the chance of more cuts
   on a future update as $p=(r+1)/(n+6)$. Here $n$ counts verified updates
   since its first active solve and $r$ counts those with a repeat.
   The initial probability is 1/6. Rows without any observed or pending
   cuts contribute zero.
2. On each active solve count how many cuts the row generated. Estimate
   $p_{ik}$, the probability row $i$ needs at least $k$ cuts on a future
   solve, by multiplying $p$ by the fraction of active solves reaching
   that depth. Include the current partial count and the cut the row
   would get if deferred. Only verified solves update persistent counts.
   A cut coinciding with a promotion contributes to depth, but that
   round does not set the price of separation.
3. For the set $D$ of deferred rows, estimate extra masters as
   $M(D)=H \sum_{k\ge1}(1-\prod_{i\in D}(1-p_{ik}))$.
   This approximates the expected maximum cut depth assuming independent
   row activity and overlapping rounds. Credit batch $B$ with
   $M(D)-M(D\setminus B)$. This counts each shared round once. Actual
   rows can be correlated, first become active in different rounds or
   change their behavior after another row is compiled.
4. Sort candidates by expected cuts per new auxiliary variable. Consider
   the first row, the first two, and so on. Compute marginal savings by
   adding rows back in reverse rank order. This considers a limited set
   of batches. It does not search every subset. The row-level
   `avoided_seconds` values describe marginal contributions in rank order.
   The estimates and selected IDs are reported in original model order.
5. Price a saved round at the mean measured time of a cut-only round,
   including the violating oracle pass, cut handling and the follow-up
   master. Keep the existing per-variable setup and carrying costs.
   Choose the prefix with the greatest positive net savings, then require
   it to beat a single shared update charge. With no measured price or
   no remaining updates, keep cutting. The automatic charge subtracts
   the mean cut-only **master** time from the first or most recently
   revised master time, floored at zero. An explicit `rebuild_seconds`
   supplies the entire charge. Changing backends clears the timing data.

The decision report gives the forecast before the shared charge test.
`proposed_atoms` can therefore be nonempty when `selected_atoms` is empty.
A proposal changes enforcement only if accepted and successfully installed.
All candidates still require an authorized exact rewrite. All original
rows and the revised master must pass verification.

## Timing design

The [benchmark](../../../benchmarks/master_solves.py) uses the [same three
synthetic families](families.md#workloads-and-comparison), with new seeds
14000–14015 for blending, 14100–14115 for routing and 14200–14215 for
staffing. The replication adds 1,000 to each seed. The two update sizes
share the initial problem and scaled random draws. Pilot seeds 42–46
are excluded. Both samples use the same policy settings.

Each policy starts with a fresh model, retained cuts, a second-violation
threshold, unlimited promotion batches, batched LPs, incremental insertion
and persistent HiGHS. Both cost-aware variants know the 18-solve horizon.
The new variant changes both how saved work is estimated and how the
shared charge is computed. This experiment measures the combined effect.

After warmup, each sequence runs six times per policy, once in each
permutation of the three policies. Time includes construction, updates,
optimization, verification and saving solutions. A separately assembled
full LP supplies reference objectives. Independent checks of the original
robust rows, bounds, balances and objectives are outside the timer.
Hardware, solver settings, audit tolerance (1e-6) and the paired bootstrap
method match the [previous experiment](families.md#timing-and-checks).
Each policy's per-sequence median is computed before taking ratios.
Intervals resample starting problems within families, keeping the two
update sizes together. They describe this machine and these workloads.

## Reproduce

From the checkout, analyze the saved data with the locked environment.

```bash
study=docs/benchmark_validation/budget
uv run --locked python benchmarks/master_solves.py --pooled "$study/master_solves.csv" "$study/master_solves_replication.csv"
uv run --locked python benchmarks/master_solves.py --score "$study/master_solves_audit.csv"
uv run --locked python benchmarks/master_solves.py --replication --score "$study/master_solves_audit_replication.csv"
```

For new measurements choose fresh paths. Repeat both commands with
`--replication` and separate filenames for the second seed range.

```bash
uv run --locked python benchmarks/master_solves.py --csv tmp/benchmarks/master_solves.csv
uv run --locked python benchmarks/master_solves.py --audit tmp/benchmarks/master_solves_audit.csv
```
