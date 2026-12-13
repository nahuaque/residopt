# When does changing a robust LP formulation pay off?

> Can a certificate-aware compiler choose and revise the enforcement strategy
> of individual robust linear constraints across repeated solves, achieving
> lower end-to-end computational cost while preserving the original robustness
> guarantee?

**Yes for some workloads.** At revision `3a2f26b`, Residopt can compile
individual budget rows, defer others to separation and later replace their
cuts with exact LP counterparts. In the repeated product mixes below, the
selector came close to the fastest measured plan. But every promotion it
made happened during the first solve. Reusing the resulting formulation
accounts for much of the evidence. A separate experiment found that
continuing to promote after the first solve helped in a narrow regime and
cost time overall when each promotion required rebuilding the native LP.
The [incremental HiGHS follow-up](README.md#incremental-highs-promotion)
finds a benefit from continued promotion on some longer sequences.
The [cross-family study](families.md) finds no consistent additional
speedup from using the cost estimator to decide which rows to promote.

## What the guarantee covers

Consider a fixed collection of robust rows with uncertainty sets independent
of the decision. Between solves, the objective or base constraints may change
through parameters. The robust row data stay fixed. For one parameter value,
let $F$ be the original robust feasible set and $M$ the projection of the
current master onto the original decision variables.

**Invariant.** For the exact budget templates and valid scenario cuts,
$F \subseteq M$ after any sequence of additions, pruning and promotions.

*Argument.* An exact counterpart projects to precisely the feasible set of
its row. Each scenario cut is necessary for that row, so imposing any subset
of its cuts admits every robust feasible decision. Removing a cut preserves
that inclusion. Promotion replaces a row's subset of cuts with its exact
counterpart while leaving the other rows in force. Intersecting with the
same base constraints gives the inclusion at every step. A parameter
update changes the base problem for both sets and leaves the scenario cuts
valid. In exact arithmetic a master optimum that passes all original rows
is therefore also a robust optimum for that parameter value.

The [compiler](../../../src/residopt/compiler.py) checks certificate scope,
label and cone limits before authorizing an exact rewrite of the original
model. It checks all original rows, including those already compiled, and
the current master before returning a verified objective. In floating point
the result is a feasibility check at the specified tolerance. Optimality
still depends on solver accuracy. This argument assumes valid oracles and
exact rewrites. The LP trials exercise two enforcement methods for exact
budget constraints. They do not measure the independent benefit of richer
certificate labels or establish a guarantee for arbitrary custom atoms.

## Repeated solves only

The [selector study](README.md#lp-strategy-selection) includes ten single
solves. Excluding them leaves 70 sequences of six solves each in
[selector.csv](selector.csv). For each sequence divide each time by the
minimum time among full compilation, screening, cuts and the one-batch
promotion policy. The selector runs separately. The geometric mean gives
each sequence equal weight. The sum weights slower instances more heavily.

| Policy | Geometric mean ratio | Worst ratio | Total time |
| --- | ---: | ---: | ---: |
| Full LP | 2.12× | 7.62× | 13.18 s |
| Nominal screening | 1.22× | 2.04× | 7.28 s |
| Retained cuts | 1.49× | 3.97× | 6.85 s |
| One promotion batch | 1.13× | 2.00× | 5.44 s |
| LP selector | 1.05× | 1.28× | 5.57 s |

The selector reduced total time by 58% against full compilation, 24%
against screening and 19% against cuts. The selector took 2.4% longer
than starting directly on cuts with one promotion batch.
In the mixed-width case the selector compiled narrow rows first
and deferred the wide ones. The one-batch policy beat this split on all
ten seeds. Evidence for choosing among workloads is stronger than the
evidence for this particular split within a workload.

## When did the strategy actually change?

A **round** is one master attempt inside a call to `solve()`. A **solve**
is one parameter value in a sequence. The [event trace](trace.csv) records
each promotion as `atom_id@round`. Replay matched the saved non-timing
fields of the [selector](selector.csv) and [promotion](promotion.csv) trials.

| Study and policy | Sequences | Rows promoted on solve 1 | Rows promoted on solves 2–6 | Sequences with later promotions |
| --- | ---: | ---: | ---: | ---: |
| Selector study, LP selector | 70 | 500 | 0 | 0 |
| Selector study, one batch | 70 | 799 | 1 | 1 |
| Promotion study, one batch | 40 | 272 | 0 | 0 |
| Promotion study, unlimited batches | 40 | 298 | 222 | 24 |

All 500 selector promotions occurred in round two of solve one, across
30 sequences. The default allows one batch per model on a row's second
violation. That limit often exhausts the opportunity to revise before
the first parameter change. Promotion is permanent. There is no demotion.

## Holding the first solve fixed

Both arms start on cuts and allow unlimited batches on the second
violation. In the frozen arm, the benchmark disables further promotions
at entry to solve two by clearing the eligible violation counters.
Both arms retain installed cuts, exact counterparts and the persistent
HiGHS workspace. Both may still add cuts. The benchmark checks identical
first-solve promotion events and objective agreement at each step.

The [paired trials](freeze.csv) use the four [promotion study](README.md#adaptive-promotion)
workloads, seeds 9400–9409 and four repetitions per sequence, twice in
each order after warmup. Each trial starts from a fresh model. Timing
includes model construction, all six solves, updates, cuts, rebuilds,
verification and independent audits. The table gives the median of
the ten per-seed median times in milliseconds. The last column takes
the geometric mean of the ten **paired** continued-to-frozen ratios.

| Resource limits | Margin changes | Frozen | Continued | Paired ratio |
| --- | ---: | ---: | ---: | ---: |
| Few bottlenecks | ±2% | 26.78 | 26.92 | 1.03× |
| Crowded | ±2% | 51.00 | 54.64 | 1.12× |
| Crowded | ±35% | 104.70 | 163.69 | 1.49× |
| Few bottlenecks | ±35% | 35.24 | 34.32 | 0.95× |

Continuing cost 13% more across 40 sequences by geometric mean. Restricting
time to solves 2–6 raised that penalty to 21%. Of the 24 sequences where
later promotions occurred, five benefited. All five had few bottlenecks
and large margin changes. Their geometric mean time fell by 11%. In the
crowded case with large changes, continuing added four to nine native LP
builds per sequence and lost on every seed. The five successful sequences
are an exploratory subgroup identified after observing the outcomes.

All 1,920 timed solves passed independent robust, box and objective checks
at 1e-6. Maximum violation was below 1.5e-11 and paired objective spread
below 1.6e-13. The full selector study's 2,150 solves passed the same
checks. These are synthetic data from one machine. Different margin ranges
can share an initial problem. Repetitions measure timing noise on the
same instances.

## Next hypothesis

Promote a batch only when the expected separation work avoided over the
remaining solves exceeds the incremental cost of the expanded LP, the row
rewrites and **one shared rebuild**. Count a shared separation round only
once. Charge final verification under either strategy. Test the rule against
freezing, one batch and unlimited batches, varying the remaining horizon
and the persistence of bottlenecks. Hold out problem families such as
blending and routing before drawing broader conclusions.

The [follow-up benchmark](README.md#cost-aware-promotion) tests the first
version of this policy on fresh product mixes. It avoided most later
rebuilds relative to unlimited promotion. The one-batch rule remained
competitive, especially for mixed widths.

A [second comparison](README.md#estimating-repeat-cuts) estimates how
often a row will need new cuts across verified solves. It reduced later
rebuilds from 130 to 77 on 54 mixed-width sequences and matched one
batch in geometric mean time. A general speed advantage from continued
adaptation remains an open question.

## What changes with incremental promotion?

A [paired experiment](README.md#incremental-highs-promotion) repeated
the freeze comparison with 54 new 18-solve sequences. The unlimited
policy made the same first-solve promotions as its frozen control for
each backend mode. Continuing after solve one cost 33.8% more time
with rebuilding and saved 7.9% with incremental insertion, by paired
geometric mean. The gain was strongest on uniform-width rows. Mixed
widths still cost 1.4% more than freezing.

The cost-aware policy and unlimited promotion were within 0.5% of
each other with insertion on these product mixes.

## Does the cost estimate transfer to other families?

With incremental insertion enabled for both policies, cost-aware
promotion won **80 of 192** matched comparisons across [blending,
routing and staffing](families.md). Its paired geometric mean time was
1.9% higher, with similar overall results in two disjoint samples.
The cost-aware policy won 40 of 64 routing comparisons. It lost 31 of
32 blending comparisons with large price changes, where it generated
roughly twice as many cuts. The cost estimator remains experimental.

## Does estimating avoided master solves help?

The [direct estimate and replay study](master_solves.md) compared three
policies on 192 fresh sequences. Estimating shared separation rounds
closed 87.8% of the previous rule's excess master solves relative to
unlimited incremental promotion. The new rule took 0.84% less time than
the previous one and 0.33% more than unlimited promotion. Its largest
gain was on blends with large price changes.

The replay isolated one proposed batch on each of 132 eligible sequences.
It saved future master solves in 73 and increased their number in six.
The model underestimated large savings in some blends and staffing
examples. Unlimited incremental promotion remains a useful baseline.
These trials leave open whether revision beats fixed strategies in
these additional families.

## Reproduce

Run the [audit](../../../benchmarks/promotion_audit.py) in a source checkout
with the locked development dependencies and fresh output paths. The trace
checks exact agreement with the saved non-timing fields, so changes in
solver versions or returned optima can cause a replay mismatch. The freeze
intervention depends on the compiler's internal promotion counters.

```bash
uv run --locked python benchmarks/promotion_audit.py trace --csv tmp/benchmarks/trace.csv
uv run --locked python benchmarks/promotion_audit.py compare --csv tmp/benchmarks/freeze.csv
```
