# The formulation as an online decision

> Can a compiler revise how it represents an optimization problem as it
> learns from solving it, while preserving what counts as a solution?

Imagine a production planner who changes prices and orders every week.
The uncertain resource limits stay the same. A limit that looked
unimportant in January may become the bottleneck in March. Even then,
the same adverse scenario might explain every violation, or each new
product mix might expose a different one. Those cases call for different
amounts of work from the solver.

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

Even a correct forecast of new cuts can overstate their value. If two
rows would both add a cut in the same round, compiling one may leave the
other requiring exactly the same extra master solve. The useful quantity
is the **change in total work caused by a decision**, including what
other rows and the solver do next.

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
apply separately at each update. Changing the uncertainty data would
require establishing the validity of retained cuts and counterparts again.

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

The [HiGHS experiment](benchmark_validation/budget/README.md#incremental-highs-promotion)
allows two comparisons on the **same 54 product mixes**, each with 18
solves. The simple policy promotes any eligible row on its second
violation, with no limit on batches. The cost-aware policy estimates
whether repeat cuts would justify expanding the LP.

| Change in policy | Rebuild the native LP | Insert rows and columns in place |
| --- | ---: | ---: |
| Continued simple promotion relative to freezing after solve one | +33.8% | −7.9% |
| Cost-aware promotion relative to simple promotion from the start | −29.3% | −0.4% |

Negative values mean lower end-to-end time. The first comparison matches
first-solve promotion events and allows both policies to keep adding
cuts. The second compares complete policies, which can differ even on
solve one. With insertion the cost-aware rule won 27 of 54 pairs.

To reproduce the table from [incremental.csv](benchmark_validation/budget/incremental.csv),
pair rows by `case` and `seed` within each `mode` (`rebuild` or `insert`).
Use `total_seconds` to form the ratios `unlimited / frozen` for the
first row and `recurrence / unlimited` for the second. Subtract one
from each geometric mean and express the result as a percentage.

The same backend change that made continued promotion worthwhile on
average also left little measured advantage for the cost rule. This
suggests that **cheap revision can reduce the value of foresight**.
The rule observes timings, so the backend also changes its
decisions. These are exploratory policy comparisons on one machine with
one run per input and policy. They cannot isolate prediction accuracy or
establish that a 0.4% difference is reproducible.

There is a practical limit to what better selection among existing
policies could achieve on the later [blending, routing and staffing
workloads](benchmark_validation/budget/research.md#how-much-could-better-selection-save).
Even free selection of the fastest of three measured promotion policies
per sequence in hindsight would have saved 2.1% against simple promotion.
The experiment leaves open how well a fixed formulation would have done.

## Where the online analogy helps and where it breaks

Database researchers have explored [revising query plans using execution
statistics](https://www.cs.cmu.edu/~natassa/courses/15-721/papers/reopt.pdf).
The analogous choice here is how to execute a declarative mathematical
specification. The compiler also carries state across successive solves,
including cuts, auxiliary columns and a simplex basis. Hybrid enforcement
itself has [precedents in robust optimization](PriorArtSweep.md#closest-precedents).

For an isolated row, paying for each separation resembles renting, and
paying once to compile resembles buying. [Combinatorial ski
rental](https://proceedings.nips.cc/paper_files/paper/2025/hash/ae3e173398d6e43fea63cbcc16fbaa98-Abstract-Conference.html)
allows purchases covering multiple items. Two features of promotion
deserve particular care before importing any performance guarantee.

1. **A compiled row can keep costing time.** Consider extra work above
   a common baseline. Suppose each new cut costs one unit, keeping it
   costs nothing, and compilation costs $B$ plus $c>0$ per later update.
   Both policies generate $k>0$ cuts. One then promotes the row, which
   stays slack for the remaining $H$ updates. Its cost is $k+B+cH$,
   compared with $k$ for retaining cuts. The ratio grows without bound
   as $H$ grows with $k$ fixed. This example depends on the assumed
   carrying costs and says nothing about the ratio of total solve times.
2. **The choice changes future work.** Promoting one row can change the
   next candidate and the scenarios that other rows expose. In a
   [controlled replay](benchmark_validation/budget/master_solves.md#did-a-specific-batch-save-master-solves),
   forcing one proposed batch saved future master solves in 73 cases,
   left the count unchanged in 53 and increased it in six. The replay
   measured counts of solves. Their cost in seconds can vary.

A useful theoretical starting point is to specify which costs are shared,
what history the policy can observe and which actions a comparator may
take. Comparing against the best fixed split of rows in hindsight asks
whether revision helps. Comparing against a policy that knows the future
and pays the same switching costs asks how expensive missing information
is. No competitive ratio or regret bound has been established here.

## What would make this matter in practice?

For the production planner, a meaningful result would be the ability to
include more uncertain resource limits within the same replanning window,
at the same verified tolerance. One test would increase the number and
width of uncertain rows on a fixed sequence of real orders and measure
how large a model each policy can handle before missing the deadline.
Report missed updates and verification failures alongside elapsed time
and peak memory. That practical benefit remains untested.

The next step is the [common comparison against fixed strategies](benchmark_validation/budget/research.md#next-experiment).
If a good initial split captures most of the benefit, prioritize initial
selection and reuse. If later changes help when bottlenecks rotate,
measure how much previously promoted rows cost once they stop binding.
That would supply a reason to investigate undoing a promotion. Current
promotion is permanent.

The same question arises beyond LPs. For [quadratic ellipsoids](benchmark_validation/batching/README.md)
the compiler can choose among exact conic formulations and deferred
enforcement. Whether revising those choices during repeated solves pays
for itself needs a separate experiment. The transferable idea is to
identify the admissible representations first, then measure the cost of
changing between them over the life of a workload.
