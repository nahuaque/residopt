# When does changing a robust LP formulation pay off?

> Can a certificate-aware compiler choose and revise the enforcement strategy
> of individual robust linear constraints across repeated solves, achieving
> lower end-to-end computational cost while preserving the original robustness
> guarantee?

**Yes for some repeated budgeted LPs.** The clearest result is that the
cost of changing the native LP can reverse the decision to keep adapting.
Across 54 product-mix sequences, allowing further promotions after solve
one cost **33.8% more** than freezing promotions when HiGHS rebuilt the
LP. With in-place insertion it cost **7.9% less**. Both comparisons use
paired geometric means and hold the first solve fixed within each pair.

## What the evidence supports

| Question | Finding |
| --- | --- |
| Can the compiler revise individual rows safely? | Yes, for the [exact budget templates](#what-the-guarantee-covers). A row can move permanently from scenario cuts to an exact LP counterpart. |
| Can it choose a useful initial plan? | On [70 repeated product mixes](#repeated-solves-only) the selector took 1.05× the fastest measured candidate by geometric mean. All 500 selector promotions happened during solve one. |
| Does continued revision pay? | [Sometimes](#what-changes-with-incremental-promotion). With insertion, continued promotion won 35 of 54 pairs in the original product mixes and [76 of 128](enforcement.md#breakdown-by-update-size) across four families. |
| Does forecasting the savings improve on a simple rule? | [No consistent speedup](#does-estimating-avoided-master-solves-help) over promoting each eligible row on its second violation, with no batch limit. |
| Does revision beat the best fixed choice across families? | [It depends on the workload](#adaptive-and-fixed-enforcement). Unlimited promotion beat the fastest measured fixed strategy on 29 of 32 blending sequences and none of the 32 routing sequences. |
| Can size alone predict when to compile? | [Only partly](#choosing-before-solve-one). On 160 fresh sequences a size rule beat unlimited promotion by 5.3% overall but took 1.0% longer than full compilation. |
| Does waiting for two updates improve the choice? | [The tested rule](#revisiting-the-plan-after-solve-three) took 6.2% longer than the initial size rule. Compiling all remaining rows helped most when large updates followed. |

**Research priority.** Measure [how long an update pattern must persist](#next-experiment)
to justify committing more rows to the LP.
The evidence so far comes from synthetic continuous LPs on one machine.
Performance on industrial workloads and the separate contribution of
richer certificate labels remain open questions.

## Research contribution

[Bertsimas, Dunning and Lubin](https://optimization-online.org/2014/04/4336/)
found that the relative performance of reformulation and cutting planes
varies across problems with polyhedral uncertainty. They also ran the two
methods in parallel. [JuMPeR](https://jumper.readthedocs.io/en/latest/jumper.html#oracles)
already lets users assign oracles to individual constraints for initial
reformulation and subsequent cut generation.

The research question for Residopt is how to manage a robust formulation
over a sequence of solves. Certificates determine which rewrites are
admissible. The compiler can mix enforcement methods within one master,
retain cuts across updates and use observed violations to revise individual
rows. The experiments isolate how the cost of updating that master changes
the value of revision. Hybrid solving itself has clear precedents.

[The formulation as an online decision](../../AdaptiveFormulations.md)
asks when cheap revision reduces the value of foresight. It compares
the cost-aware rule under both HiGHS update modes and explains why
permanent promotion can remain expensive even after a row stops binding.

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

## Estimating the cost of rebuilding

The first cost rule asked whether the expected separation work avoided
over the remaining solves justified the expanded LP, the row rewrites
and **one shared rebuild** per batch. Final verification applies under
either strategy.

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
each backend mode. The table shows the change in end-to-end time from
continuing promotion, relative to freezing, by paired geometric mean.
Negative values mean continued promotion was faster.

| Product mix | Rebuild | Insert in place | Continued wins with insertion |
| --- | ---: | ---: | ---: |
| Crowded, widths 6 and 44 | +72.8% | +1.4% | 5/18 |
| Crowded, width 12 | +57.4% | −8.7% | 15/18 |
| Few bottlenecks, width 12 | −12.0% | −15.6% | 15/18 |
| **All** | **+33.8%** | **−7.9%** | **35/54** |

The median saving with insertion was **2.7%** across the 54
[pairs](incremental.csv). The clearest reversal occurred on crowded
uniform-width problems. With few bottlenecks, only six sequences had
later promotions. The other twelve measure timing variation. Each
policy ran once per input.

Holding the unlimited policy fixed isolates a different effect.
Replacing rebuilds with insertion and basis reuse or repair saved
**35.9%** by paired geometric mean and won all 54 comparisons. With
insertion, cost-aware and unlimited promotion were within 0.5% of each
other on these product mixes.

The [four-run follow-up](README.md#repeated-policy-comparisons) on the
same inputs found that cost-aware promotion saved 6.0% against freezing
with rebuilding and 8.5% with insertion. These compare entire policies.
Only unlimited and frozen share the first solve by design. The
[rotating bottleneck example](../../AdaptiveFormulations.md#what-if-bottlenecks-deliberately-rotate)
shows why the frequency of new adverse scenarios matters even with
identical changes in which resource binds.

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
the previous one and 0.33% more than unlimited promotion. The paired
95% bootstrap interval for the latter time ratio was 0.9994–1.0069.
Its largest gain over the previous rule was on blends with large price
changes.

| Policy | Master solves | Promotion batches | Sum of median sequence times |
| --- | ---: | ---: | ---: |
| Unlimited incremental | 27,510 | 4,890 | 14.62 s |
| Cost-aware with repeat estimates | 31,549 | 2,972 | 15.31 s |
| Cost-aware with avoided master estimates | 28,002 | 4,278 | 14.74 s |

Counts include all six repetitions per policy. The 192 sequences come
from 96 starting LPs, each with two update sizes. All 62,208 timed solves
and 3,456 reference solves passed the checks at tolerance 1e-6.

The replay isolated one proposed batch on each of 132 eligible sequences.
It saved future master solves in 73 and increased their number in six.
The model underestimated large savings in some blends and staffing
examples. Unlimited incremental promotion remains a useful baseline.
The [eight-policy comparison](enforcement.md) adds fixed strategies on
fresh inputs from these families and production.

### How much could better selection save?

Across the [initial sample](master_solves.csv) and
[replication](master_solves_replication.csv), the direct estimator was
more than 5% faster than unlimited promotion on **4** sequences, within
5% on **176**, and more than 5% slower on **12**. The 5% band describes
the observed differences. It was chosen after the experiment.

Even choosing the fastest of the three policies in hindsight for each
sequence would have saved **2.1%** against unlimited promotion by geometric
mean. This assumes free selection and includes timing noise. The bound
applies only to choosing among the three observed median times on each
sequence. Other policies, including fixed formulations, could do better.

## Adaptive and fixed enforcement

The [unified study](enforcement.md) times eight policies on the same
128 sequences, including a batched full LP. An independently assembled
LP supplies reference objectives outside the timer. All 73,728 timed
solves passed the original constraint and objective checks at 1e-6.

**Does continuing after solve one help?** With first-solve promotions
matched, unlimited promotion took 0.968× the time of freezing (95%
bootstrap interval 0.958–0.979). The strongest effect came from blending
with ±30% price changes, where it saved 17.0%. With ±2% changes in
production it cost 3.1% more. Later promotions occurred on 92 of 128
sequences.

**How good is the resulting plan?** Unlimited promotion was faster on
average than each fixed policy used across the whole sample, including
full compilation (0.962×) and screening (0.912×). Against the fastest
of four fixed policies chosen separately for each sequence in hindsight,
it took 1.024× as long (1.010–1.039). The family ratios were 0.965 for
production, 0.904 for blending, 1.228 for routing and 1.027 for staffing.
Choosing that baseline requires seeing the outcomes. The cost-aware
policy remained close to unlimited at 1.002× (0.997–1.006).

## Choosing before solve one

The [initial plan study](initial_plan.md) resized the four families and
added allocation and procurement at two uncertainty widths each. The
rule compiles up front if the number of auxiliary variables is at most
the larger of 192 and twice the decision count. Otherwise it uses
unlimited incremental promotion. The timed rule took 0.872× the time of
the existing LP selector, 0.947× unlimited and 1.010× full compilation
(95% interval 0.998–1.022). The rule remains experimental.

Full compilation beat unlimited on every resized routing sequence.
The previous blending advantage did not carry over to smaller blends.
With large price changes, continued promotion saved 27.7% over freezing
but took 10.8% longer than full compilation. Keeping a plan open to
revision can help even when a different initial plan would be better.

The faster method changed with the update size on 25 of 80 starting
LPs. Requiring a single choice for both continuations cost at least
1.3% overall on the measured medians, even with hindsight. This
[comparison](initial_plan.md#what-can-the-starting-lp-tell-us) includes
timing noise and applies only to full and unlimited.

## Revisiting the plan after solve three

The [checkpoint study](revisit.md) tested 72 fresh LPs in six families.
Each had four paths, crossing small and large early updates with small
and large later ones. After three verified solves with unlimited
promotion, the rule compiled all remaining rows if an observed change
exceeded 10%. Otherwise it continued with unlimited promotion.

The rule saved 1.7% against unlimited when the update range persisted
and cost 4.9% more when it switched. Across the equally weighted paths,
it took 1.5% longer than unlimited, 4.8% longer than full compilation and
6.2% longer than the initial size rule. The experiment gives both
futures equal weight for each history, so the early update range carries
no predictive information about the later range by design.

For [95 of 144 identical early histories](revisit.md#how-much-could-better-decisions-save),
the faster continuation changed with the future. Even selecting the
better continuation on each path in hindsight took 1.009× the time of
the size rule across this sample. That comparison includes timing noise
and covers only two continuations after three solves. In routing, even
this hindsight choice cost 28.5% more than full compilation.

## Next experiment

How persistent must large updates be for a decision based on recent
history to pay off? In procurement, finishing beat unlimited in all
24 cases with large later updates and only two with small later updates.
Use fresh paths with different durations of large changes and unknown
switch times. Keep the initial size rule as a control, retain its up-front
choice on inexpensive LPs, and charge for any later insertions. Compare
with continuing unlimited promotion on the same histories. A useful
test on planning data would estimate how often those patterns occur
and how long they last before proposing a default.

### Workload hypotheses to test

A row that binds frequently may keep returning the same worst-case scenario.
One retained cut can then suffice. A row that repeatedly needs new
scenarios is a stronger candidate for promotion, especially if compiling
it eliminates an entire separation round.

| Workload property | Candidate strategy |
| --- | --- |
| Few inexpensive rows | Full compilation |
| Many persistently slack rows | Screening or retained cuts |
| Stable bottlenecks and recurring scenarios | Retained cuts |
| Stable bottlenecks with changing scenarios | Early promotion |
| Shifting bottlenecks with repeated new violations | Continued promotion |
| Wide rows with occasional violations | Selective promotion |

Vary horizon, row width, uncertainty budget, fraction of binding rows,
persistence of bottlenecks and update size. Include gradual drift, abrupt
changes and returning operating regimes. Measure whether permanently
compiled rows grow costly after they stop binding before testing demotion.
Finally, validate on externally sourced planning problems with realistic
update sequences, such as production schedules or network allocations.

## Reproduce

From the repository root, recompute the exploratory comparisons from the
saved measurements. The [pairing routine](../../../benchmarks/master_solves.py)
checks the run order and verification fields and takes the median time per
policy and sequence.

```bash
uv run --locked python - <<'PY'
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import geometric_mean, median
from benchmarks.master_solves import paired

root = Path("docs/benchmark_validation/budget")
times = defaultdict(dict)
with (root / "incremental.csv").open(newline="") as stream:
    for row in DictReader(stream):
        if row["mode"] == "insert":
            times[row["case"], row["seed"]][row["arm"]] = float(row["total_seconds"])
ratios = [t["unlimited"] / t["frozen"] for t in times.values()]
print("Continued wins and median saving", sum(r < 1 for r in ratios), 1 - median(ratios))

runs = {}
for replication, name in [(False, "master_solves.csv"), (True, "master_solves_replication.csv")]:
    with (root / name).open(newline="") as stream:
        runs.update(paired(DictReader(stream), replication=replication))
ratios = [t["rounds"] / t["unlimited"] for t in runs.values()]
print(
    "Faster, within 5%, slower",
    sum(r < 0.95 for r in ratios),
    sum(0.95 <= r <= 1.05 for r in ratios),
    sum(r > 1.05 for r in ratios),
)
best = geometric_mean(min(t.values()) / t["unlimited"] for t in runs.values())
print("Hindsight saving", 1 - best)
PY
```

Run the [promotion audit](../../../benchmarks/promotion_audit.py) in a source checkout
with the locked development dependencies and fresh output paths. The trace
checks exact agreement with the saved non-timing fields, so changes in
solver versions or returned optima can cause a replay mismatch. The freeze
intervention depends on the compiler's internal promotion counters.

```bash
uv run --locked python benchmarks/promotion_audit.py trace --csv tmp/benchmarks/trace.csv
uv run --locked python benchmarks/promotion_audit.py compare --csv tmp/benchmarks/freeze.csv
```
