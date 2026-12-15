# The formulation as an online decision

> Can a compiler revise how it represents an optimization problem as it
> learns from solving it, while preserving what counts as a solution?

Imagine a production planner who updates prices and orders every week.
The uncertain resource limits stay the same, but a limit that looked
unimportant in January can become the bottleneck in March. Sometimes
one cut covers every new product mix. Sometimes each mix exposes a new
adverse scenario.

The planner specifies the robustness requirement. The compiler decides
how much of it to represent explicitly, when to expand the formulation
and what to retain for the next solve. **The opportunity is to defer a
costly commitment until the solver has evidence about its value.** The
price of acting on that evidence determines how useful it is to wait.

This note develops that hypothesis. The [robust LP assessment](benchmark_validation/budget/research.md)
records the experiments, their scope and the next comparison.

## What can a compiler learn from a solve?

The compiler can enforce a row by asking an oracle for a violated
scenario and adding its inequality as a cut. It can also **promote**
the row by replacing its cuts with an exact formulation that handles
all scenarios at once.

Consider two nonnegative production quantities with nominal resource
use $x+y$. At most one coefficient can increase by one unit. The robust
limit is

$$
x+y+\max(x,y) \le 12.
$$

An exact formulation can impose both $2x+y\le 12$ and $x+2y\le 12$
immediately. A solver starting with the nominal limit $x+y\le 12$ can
also discover those inequalities as needed. Suppose it retains all cuts
and never promotes.

| Objective | First candidate using the constraints retained so far | What the oracle finds |
| --- | --- | --- |
| Maximize $x$ | $(12,0)$ | Add $2x+y\le 12$. The new optimum is $(6,0)$. |
| Maximize $x$ again | $(6,0)$ | The row binds, but the retained cut suffices. |
| Maximize $y$ | $(0,12)$ | Add $x+2y\le 12$. The new optimum is $(0,6)$. |

After the second distinct cut the row is fully represented. Promoting
on the second violation would install the full counterpart instead of
adding that cut and save no future cuts. In a wider row, many more adverse
scenarios may still be undiscovered after two violations. The same count
can imply very different savings.

## What must remain invariant?

There are two decisions here. The planner chooses production quantities
under uncertainty. The compiler chooses how to compute those quantities
without knowing future workloads. Only the second decision is online in
this discussion. The mathematical model need not allow recourse.

For each parameter update $t$, let $F_t$ denote the robust feasible set
and $M_t$ the current master, including any auxiliary variables. With fixed
robust rows, decision-independent uncertainty, valid scenario cuts and
exact counterparts, the compiler maintains

$$
F_t \subseteq \operatorname{proj}_x M_t.
$$

The master can temporarily admit infeasible candidates. Every scenario
cut is necessary, and promotion replaces a subset of a row's cuts with
an exact description of that row. Thus no robust feasible point is lost.
If the master has the same objective on the original variables, a master
optimum that satisfies every original row is a robust optimum in exact
arithmetic. The [argument and assumptions](benchmark_validation/budget/research.md#what-the-guarantee-covers)
apply separately at each update.

The objective and deterministic constraints can change through parameters.
For example, the [routing trials](benchmark_validation/budget/families.md#workloads-and-comparison)
change the right-hand sides of demand balances while keeping uncertain
hub capacities fixed. The built-in robust rows themselves are immutable.

To see why that distinction matters, raise the robust limit in the
example from 12 to 14. The old cut $2x+y\le 12$ would exclude the newly
feasible point $(7,0)$. The scenario in which the first coefficient
doubles still applies. The [cut pool](../src/residopt/cut_pool.py)
already retains the scenario point alongside the installed cut. A future
update mechanism could [regenerate the inequality](../src/residopt/atoms.py)
from that point after a change in nominal coefficients or bounds. It
would also have to refresh affected counterparts, cached native rows
and verification data. Changes to uncertainty sets or coordinate
meanings require revalidating or discarding stored scenarios.

Three pieces of information play different roles.

| Information | What it establishes |
| --- | --- |
| Rewrite certificate | Which guarantee holds for a particular model and domain |
| Execution history | The cost of the strategies actually tried on observed workloads |
| Solve report | Whether the returned candidate passed the numerical checks at the requested tolerance |

The [residual compilation manuscript](ResidualCompilation.tex) uses
residuation to organize rewrite guarantees. The distinction between
exactness and a conservative upper envelope matters here. An envelope
can exclude feasible decisions, so checking the returned point for
feasibility alone cannot restore the optimality argument above.

In the budget LP experiments, the cost rule chooses among authorized
actions. It cannot waive the [compiler's checks](../src/residopt/compiler.py)
on the original rows. A poor choice can still waste time or exhaust an
iteration limit. Numerical optimality depends on the solver. These trials
do not measure the independent value of richer certificate labels.

## When is it worth predicting the future?

**The cost rule helped most when it prevented repeated, expensive
rebuilds.** The [HiGHS experiment](benchmark_validation/budget/README.md#incremental-highs-promotion)
used three product-mix workloads, each with 18 seeds and 18 solves per
seed. We repeated each policy four times on the same inputs. Separating
the workloads changes the interpretation of the original average.

All four policies start with cuts and keep adding them as needed.
**Simple** promotes eligible rows on their second violation without a
batch limit. **Freeze** follows simple through solve one, then disables
promotion. **One batch** allows only one promotion round over the entire
sequence. **Cost-aware** estimates whether avoiding future cuts justifies
expanding the LP.

For each seed we divide the first policy's median end-to-end time by
the second's, then take the geometric mean across seeds. Negative
percentages favor the first policy. Parentheses count its wins out of
18. The two crowded workloads differ in dimensions as well as row widths.

| Native LP update | Comparison | Few bottlenecks | Crowded, mixed widths | Crowded, uniform width |
| --- | --- | ---: | ---: | ---: |
| Rebuild | Simple vs freeze | −12.9% (13) | +72.7% (0) | +57.8% (0) |
| Rebuild | Cost-aware vs simple | +2.1% (8) | −43.2% (18) | −39.7% (18) |
| Rebuild | Cost-aware vs freeze | −11.0% (14) | −1.9% (12) | −4.8% (12) |
| Rebuild | One batch vs freeze | −0.2% (10) | −2.7% (14) | −1.2% (9) |
| Insert | Simple vs freeze | −14.1% (12) | +0.6% (8) | −9.4% (17) |
| Insert | Cost-aware vs simple | +0.4% (8) | −3.4% (14) | +0.7% (7) |
| Insert | Cost-aware vs freeze | −13.8% (11) | −2.8% (15) | −8.8% (16) |
| Insert | One batch vs freeze | +1.4% (5) | −0.2% (8) | +0.7% (8) |

**Does continuing after solve one pay?** Only simple vs freeze holds the
first-solve promotion decisions fixed by design. On crowded uniform rows,
insertion turned 18 losses into 17 wins. On mixed widths, simple still
lost 10 of 18 pairs with insertion. With few bottlenecks, only six seeds
had any later promotions. The other twelve pairs measure timing variation.

**How good is the complete cost-aware policy?** Against freezing, it saved
6.0% with rebuilding (38/54 wins) and 8.5% with insertion (42/54 wins)
by paired geometric mean. It can already act differently on solve one.
On mixed widths with rebuilding its 43.2% advantage over simple shrank to
1.9% against freezing. On those crowded problems, guarding against
excessive rebuilding explains much of the advantage over simple promotion.

The [timings and work counts](benchmark_validation/budget/README.md#work-per-18-solve-sequence)
show why fewer master solves can still cost more. On mixed widths with
insertion, simple promotion averaged 40.2 masters and 72.4 cuts in
424.8 ms. Freezing averaged 66.6 masters and 217.7 cuts in 421.9 ms.

The evidence suggests that **cheap revision can reduce the value of
foresight**. In the [original runs and the repeats](benchmark_validation/budget/README.md#repeated-policy-comparisons),
the overall advantage of cost-aware over simple fell from about 29% with
rebuilding to less than 1% with insertion. The cost rule sees
timings, so changing the backend can change its decisions too. These
experiments compare policies on one machine. Repeating the same inputs
helps assess timing variation without adding independent workload families
or isolating prediction accuracy.

Even selecting the fastest of three measured promotion policies for free
in hindsight would have saved only **2.1%** over simple promotion on the
later [blending, routing and staffing workloads](benchmark_validation/budget/research.md#how-much-could-better-selection-save).
That limit applies to those choices and inputs.

A [comparison on fresh inputs](benchmark_validation/budget/enforcement.md)
added four fixed plans. In blending, simple promotion beat the fastest
fixed plan in hindsight on 29 of 32 sequences. With small price changes,
freezing after solve one performed just as well as continuing. With large
changes, continuing saved 17% over freezing by paired geometric mean.
In routing, compiling all eight robust rows up front beat simple promotion
on every sequence. Choosing the initial plan can matter more than deciding
which rows to promote later.

In a [follow-up on new dimensions and generators](benchmark_validation/budget/initial_plan.md),
the same initial LP led to different timing winners under small and large
updates in 25 of 80 pairs. On smaller blends with large price changes,
continued promotion saved 27.7% against freezing but cost 10.8% more
than full compilation. The value of revising an existing plan and the
value of choosing that plan at the outset are separate questions.

## Why the value of a row depends on other rows

Take two independent copies of the opening example, A and B, and
maximize the sum of their first products. Starting from the nominal
limits, both rows add a cut in the same round. One more master solve
resolves both violations. Compiling only A up front saves zero solves
because B still needs its cut. Compiling only B also saves zero.
Compiling both saves one. Even a perfect forecast of each row's cut
count misses this interaction.

The effect can go the other way. A stronger master can send the next
candidate to a different part of the feasible region, exposing scenarios
in other rows. A [controlled replay](benchmark_validation/budget/master_solves.md#did-a-specific-batch-save-master-solves)
forced one proposed batch after the first solve, disabled further
promotions on both paths and counted extra masters on subsequent updates.
Of 132 eligible sequences, **73 saved solves, 53 tied and six needed
more**. The replay measures the net effect of a batch. It cannot say
which rows interacted or whether those interactions explain all six losses.

A [two-row construction and proof](benchmark_validation/budget/separation_gap.md)
shows that the increase can be arbitrarily large. With A deferred, the
first candidate reveals a scenario of B that blocks every competing
product at once. Compiling A rules out that candidate. The same oracle
then finds B's aggregate cut last. With $m$ possible cuts for B, the
update takes $m+1$ masters instead of two. Allowing B to be promoted
on its second violation brings that count down to three.

One direct test would replay the same history four ways, promoting
neither row, A alone, B alone or both. Compare the joint saving with
the sum of the two individual savings. Measure elapsed time as well as
master solves, since a larger master can cost more per solve.

## What online algorithms suggest

Database researchers have explored [revising query plans using execution
statistics](https://www.cs.cmu.edu/~natassa/courses/15-721/papers/reopt.pdf).
The analogous choice here is how to execute a declarative mathematical
specification. The compiler also carries state across successive solves,
including cuts, auxiliary columns and a simplex basis. Hybrid enforcement
itself has [precedents in robust optimization](PriorArtSweep.md#closest-precedents).

Paying for separation resembles renting, and compiling resembles buying.
[Combinatorial ski rental](https://proceedings.nips.cc/paper_files/paper/2025/hash/ae3e173398d6e43fea63cbcc16fbaa98-Abstract-Conference.html)
allows purchases covering multiple items. A compiled row, however, can
keep adding work long after it stops binding. If that cost is material,
[Meyerson's parking permit problem](https://doi.org/10.1109/SFCS.2005.72)
suggests an alternative. A permit expires after a chosen duration. A
compiler could similarly reconsider a row after a fixed number of updates,
charging for both removal and any later reinstallation. Today's promotions
are permanent.

[Metrical task systems](https://www.cs.toronto.edu/~bor/Papers/optimal-online-algorithm-for-metrical-task-systems.pdf)
distinguish the cost of serving a request in a state from the cost of
moving between states. Here the set of promoted rows is a starting point
for describing the state. Solving and checking an update incurs a service
cost. Installing or removing a batch incurs a switching cost. Retained
cuts and the simplex basis can change both costs even for the same set of
promoted rows. Promotion is currently one-way, and even with removal
there is no reason to assume symmetric switching costs.

The best fixed split in hindsight tests the value of adapting. Comparing
with a policy that knows future updates and pays the same switching costs
would help measure the value of advance knowledge. Neither analogy
supplies a competitive ratio or regret bound for the compiler.

## What if bottlenecks deliberately rotate?

In a [small controlled example](../benchmarks/incremental_highs.py), three
resources each serve six distinct products. Over 18 solves the profitable
product rotates through resources A, B and C six times. On each visit,
either the same product earns a positive margin or a different one does.
All other margins are negative. Each resource has unit capacity, nominal
use of one per product and a deviation of one with budget 2.5. The
profitable product can therefore supply exactly half a unit at optimum.

| Scenario on each return | Freeze after solve one | Simple promotion | Full compilation |
| --- | ---: | ---: | ---: |
| Same as before | 21 / 3 | 21 / 3 | 18 / 0 |
| New each time | 36 / 18 | 24 / 3 | 18 / 0 |

Entries give **master solves / cuts added**. On a first visit only one
coordinate has positive exposure. The oracle returns a cut for that
product. Revisiting the same product costs no additional solve. With
fresh products, freezing requires another cut on every visit. Simple
promotion compiles each row on its second visit, after which all visits
need just one master. The bottleneck schedule is identical in both
cases. What changes is the usefulness of the retained cuts.

These counts alone cannot establish which policy finishes fastest or
how much dormant rows cost. Run the example to check the counts and
objective values.

```bash
uv run --locked python benchmarks/incremental_highs.py --rotation
```

## What would make this matter in practice?

For the production planner, a meaningful result would be the ability to
include more uncertain resource limits within the same replanning window,
at the same verified tolerance. One test would increase the number and
width of uncertain rows on a fixed sequence of real orders and measure
how large a model each policy can handle before missing the deadline.
Report missed updates and verification failures alongside elapsed time
and peak memory. That practical benefit remains untested.

The [checkpoint experiment](benchmark_validation/budget/revisit.md)
gave the compiler two updates before a one-time decision to compile
all remaining rows. For 95 of 144 matched early histories, the faster
continuation depended on what happened next. Each history had an
equal chance of small and large later updates in this design. The
[next question](benchmark_validation/budget/research.md#next-experiment)
is how long a pattern must persist to make early observations useful.

To study removal, extend the rotation experiment to longer absences
and more resources.
Compare two continuations of the same history while a group stays slack,
keeping its counterparts in one and rebuilding without them in the other.
Account separately for the rebuild, the cost of carrying inactive rows
and the work needed when they bind again. Investigate demotion only if
the savings during inactivity can cover removal and later reinstallation.

The same question arises beyond LPs. For [quadratic ellipsoids](benchmark_validation/batching/README.md)
the compiler can choose among exact conic formulations and deferred
enforcement. Whether revising those choices during repeated solves pays
for itself needs a separate experiment. The transferable idea is to
identify the admissible representations first, then measure the cost of
changing between them over the life of a workload.
