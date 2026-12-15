# Budgeted linear programs

This guide uses the development version on `main`. Run the examples from
a source checkout. Start with a sparse resource limit, then
[reuse HiGHS](#reusing-highs-for-repeated-lps) as parameters change.
The [LP selector](#strategy-selector-for-robust-lps) chooses an initial
plan. [Adaptive promotion](promotion.md) can revise that plan later.

## Modeling uncertain resource limits

This example uses `BudgetedLinearAtom` to compile two independent
resource limits. To see how a change in product margins
can make a third limit binding, run `uv run python examples/budgeted_production.py`
from a source checkout.

```python
import cvxpy as cp
from scipy import sparse
from residopt import BudgetedLinearAtom, ResidualCompiler

x = cp.Variable(3, nonneg=True)
rows = [
    BudgetedLinearAtom("machine", nominal=[2, 1, 0],
                       deviations=sparse.csr_matrix([[1, 0.5, 0]]),
                       budget=1.5, rhs=6),
    BudgetedLinearAtom("labor", nominal=[0, 1, 2],
                       deviations=[0, 0.5, 1], budget=1, rhs=6),
]
model = ResidualCompiler().compile_problem(
    x=x, objective=[3, 2, 3] @ x, minimize=False, atoms=rows
)
value = model.solve(solver="HIGHS", robust_tolerance=1e-6)
print(value, model.budget_batches, model.solve_report.max_residual)
```

For each row, the nominal usage is `nominal @ x`. The worst case adds
the largest positive values of `deviations[j] * x[j]` up to that row's
budget. A budget of 1.5 allows one full deviation and half the next.
Deviations are signed, one-sided changes. A negative product consumes
no budget. Use `BudgetSupportAtom` for general affine exposures `S @ x + s0`.

Pass one-dimensional vectors or SciPy sparse rows of the decision width.
The atom copies and sums repeated sparse entries and drops zeros.
`row.deviations.indices` gives the decision columns for the compact
scenario returned by `row.worst_case_point(x.value)`. Ties favor lower
column indices. A row with no deviations has an empty scenario.
For `d` nonzero deviations the LP uses one threshold and `d` slacks,
with score `2*d + 2`. A zero budget or no deviations leaves just the
nominal inequality with score 1.

The compiler groups selected built-in budget rows across both atom types
and different widths. Each row keeps its own budget, certificate and
verification record. `model.budget_batches` lists the groups emitted.
In a batch, `model.variables["machine_beta"]` and `model.variables["machine_p"]`
are CVXPY expressions indexing packed variables. Read their `.value`
after a solve. Use `ResidualCompiler(batch_budget=False)` for separate
variables and individual verification.

For nominal screening, include the nominal limits in `base_constraints`.
The screen and every solve check compatible rows together, including
deferred rows. Verification groups share the atom type, exposure count
and integer part of the effective budget. Oracle statistics divide group
time equally across members. Changing a CVXPY margin parameter reuses
the model and installed cuts. To change the uncertainty data, replace
the atom and recompile.

The [product-mix benchmark](../benchmark_validation/budget/README.md)
compares these options with a vectorized CVXPY LP.

## Reusing HiGHS for repeated LPs

The development version offers `backend="persistent_highs"` on `solve()`
and `solve_master()` for continuous LP masters. Opt in on each call.
The default `backend="cvxpy"` still uses CVXPY's solver interface.
Use a CVXPY parameter for each quantity that will change. With the
resource limits and decision variable from the preceding example, try
changing the product margins.

```python
margin = cp.Parameter(3)
model = ResidualCompiler().compile_problem(
    x=x, objective=margin @ x, minimize=False, atoms=rows, solver="HIGHS"
)
for prices in ([3, 2, 3], [3, 5, 3], [3, 2, 4]):
    margin.value = prices
    value = model.solve(backend="persistent_highs", robust_tolerance=1e-6)
    stats = model.solve_report.highs
    print(value, stats.builds, stats.reuses, stats.costs_updated)
```

The first call builds a native LP. Subsequent calls update changed costs,
row limits and variable bounds in place. HiGHS can reuse a simplex basis.
CVXPY still maps parameters into LP data and restores the objective, primal
and dual values. Change parameters only between calls. A nominal screen
uses the ordinary CVXPY solver once, before the persistent master exists.

Built-in budget cuts on ordinary decision vectors are appended and pruned
directly in HiGHS. The public CVXPY problem includes those cuts too.
Custom cuts and cuts on variables with a CVXPY sparsity attribute go through
CVXPY and can require a rebuild. A change to the base coefficient matrix
or solver options rebuilds the native LP. Permanent rewrites also rebuild
it by default. [Incremental promotion](promotion.md#incremental-promotion) lets HiGHS
insert eligible budget LPs in place.
Use `warm_start=False` for a fresh native instance at entry. Switching back
to CVXPY releases the workspace. Both operations preserve installed cuts
subject to the [cut policy](solves.md#managing-cuts-across-repeated-solves).

Omit `solver` or pass `solver="HIGHS"`. Supply native HiGHS options as
keywords or in `highs_options`, for example
`highs_options={"solver": "simplex"}`. The time limit applies to each master
attempt. A non-LP or integer master, an unsuccessful solver run, or a
warning while loading rows raises `RobustSolveError` on a verified solve.
If HiGHS drops tiny coefficients, rescale the model. The same oracle
and master checks apply on every verified solve. The persistent path
also checks native variable bounds. `solve_master()` skips verification.

`solve_report.highs` is a `HighsStats` snapshot for the current call across
all rounds. It counts builds, reuses, updated cost and bound entries, and
native cut insertions and deletions. A rebuild can reinsert retained cuts,
so `cuts_appended` can exceed `solve_report.cuts_added`. With the default
backend, `solve_report.highs` is `None`.

The [persistent LP study](../benchmark_validation/budget/README.md#persistent-highs)
found the largest gains when changes in margins triggered many new cuts.
Fully compiled LPs showed smaller gains.

## Strategy selector for robust LPs

Use the development version's `LPStrategySelector` when you have a
continuous budget LP and are unsure how many rows to compile. It uses
the number of auxiliary variables the exact LP would add, nominal
activity and the expected number of solves. The two size limits are
configurable heuristics derived from synthetic product mixes.

```python
import cvxpy as cp
from residopt import BudgetedLinearAtom, LPStrategySelector, ResidualCompiler

x = cp.Variable(3, nonneg=True)
prices = [[1, 2, -1], [1, -1, 2], [1, 1, 1]]
margin = cp.Parameter(3, value=prices[0])
rows = [
    BudgetedLinearAtom("packing", [1, 0, 0], [1, 0, 0], 1, 4),
    BudgetedLinearAtom("machine", [0, 1, 1], [0, 1, 1], 1, 4),
]
compiler = ResidualCompiler(
    strategy_selector=LPStrategySelector(),
    expected_resolves=len(prices),
)
model = compiler.compile_problem(
    x=x, objective=margin @ x, minimize=False, atoms=rows,
    base_constraints=[x[0] <= 4, x[1] + x[2] <= 4],
    solver="HIGHS", robust_tolerance=1e-6,
)
print(model.lp_selection)
for price in prices:
    margin.value = price
    print(model.solve(backend="persistent_highs", robust_tolerance=1e-6))
```

The selector counts one threshold and one slack per uncertain coordinate
for each eligible row. The example needs just five auxiliaries, so the
default selector compiles both rows. Run `uv run python examples/lp_selector.py`
to see the same LP with smaller limits. Packing compiles immediately,
and the machine row moves from cuts to an exact LP after a margin change.

| Initial plan | How the selector chooses it |
| --- | --- |
| `full` | At most `full_limit=192` auxiliaries. Compile eligible rows without a nominal solve. |
| `screened` | For larger LPs, solve the nominal problem once. If the active rows need at most `active_limit=1024` auxiliaries, compile those rows. |
| `cuts` | Above the active limit for one solve, compile the narrowest active groups that fit and defer the rest. |
| `adaptive` | Above the active limit for repeated solves, start with the same split and enable [promotion](promotion.md). |
| `default` | Outside the supported scope, use the ordinary compiler rules. |

Groups contain all active eligible rows of the same width. Selection
stops before the first group that would exceed the limit. Inactive rows
remain deferred. Both limits are positive integers and govern the initial
plan only. Certificate restrictions and `max_cone_score` still apply.
An explicit `budget_promotion` policy governs deferred eligible rows,
including on a single solve. Otherwise only `adaptive` enables promotion,
with one promotion round on the second violation.

Use `solver="HIGHS"`, budget batching, a continuous LP with a decision vector
without a sparsity attribute, and only built-in `BudgetedLinearAtom` or
`BudgetSupportAtom` rows. The selector counts only eligible uncertain rows.
Set parameter values before planning and give the nominal problem bounds.
If parameters are unset, automatic planning skips the screen and compiles
eligible rows. An unbounded screen or a nominal problem that omits `x` also
leads to full compilation. `compile_screened_problem()` always requests
a screen, even for small LPs. Pass `solve_kwargs` and `active_tolerance`
to either compilation method to configure that screen. Choose the backend
and solver settings separately on each `solve()`.

`model.lp_selection` records the initial plan, reason, row counts and
auxiliary counts. Without the selector it is `None`. See `model.decisions`
for current per-row strategies and `model.solve_report` for verification.
Every solve checks every original row. The selector makes no wall-time
prediction.

In the [80-workload comparison](../benchmark_validation/budget/README.md#lp-strategy-selection),
the selector took 1.08× the fastest of four fixed plans on a geometric-mean
basis. The largest gains over screening came on wide, crowded repeated LPs.
Screening alone beat the selector on all ten single-solve cases. When you
already know that many wide rows will bind repeatedly, starting directly
with adaptive promotion can save the nominal solve.
The [initial plan experiment](../benchmark_validation/budget/initial_plan.md)
compares the selector with a rule that skips screening and chooses
between full compilation and unlimited incremental promotion.
The [robust LP research assessment](../benchmark_validation/budget/research.md)
examines when continuing to promote rows after the first solve pays off.
