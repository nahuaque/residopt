residopt
========

`residopt` is a research compiler for robust optimization in CVXPY. For
each uncertain constraint (an *atom*), it records **what a proposed rewrite
guarantees** and decides **how to enforce the constraint**. A certificate
identifies the model and the guarantee. A cost rule chooses between an
eligible conic rewrite and an oracle that adds cuts for violating scenarios.
Both methods can run in the same model.

`model.solve()` checks the resulting decision against every original atom
and the master constraints before returning an objective. This numerical
feasibility check is separate from the rewrite certificate.

[Archived paper (Zenodo PDF)](https://zenodo.org/records/21197063/files/ResidualCompilation.pdf?download=1)
· [Updated manuscript](https://github.com/nahuaque/residopt/blob/main/docs/ResidualCompilation.tex)
· [The formulation as an online decision](https://github.com/nahuaque/residopt/blob/main/docs/AdaptiveFormulations.md)
· [Source and examples](https://github.com/nahuaque/residopt)
· [Upgrading from 0.2.0](#upgrading-from-020)
· [Changelog](https://github.com/nahuaque/residopt/blob/main/CHANGELOG.md)

Installation and first solve
----------------------------

Use a virtual environment with Python 3.13 or 3.14, the versions tested
for this release. Newer Python versions may require building
[CVXPY](https://pypi.org/project/cvxpy/#files) from source.

```bash
python -m pip install "residopt>=0.3.0"
```

Choose the value of `x` closest to 2 subject to `b * x <= 1` for every
`b` in the interval `[-1, 1]`. The robust constraint is equivalent to
`abs(x) <= 1`, so the best feasible value is 1.

```python
import cvxpy as cp
from residopt import EllipsoidSupportAtom, ResidualCompiler

x = cp.Variable(1)
bound = EllipsoidSupportAtom(
    atom_id="limit", C=[[1.0]], rho=1.0, S=[[1.0]], s0=[0.0], g=[0.0], h=1.0
)
model = ResidualCompiler().compile_problem(
    objective=cp.sum_squares(x - 2), x=x, atoms=[bound]
)
value = model.solve(solver="CLARABEL")
print(x.value[0], model.solve_report.robust_feasible)  # approximately 1.0, True
```

The `uv run` commands below assume a source checkout. The wheel contains the
library. The source distribution also includes examples and benchmark scripts.
Install `residopt[benchmarks]` for the extra benchmark dependencies when using
pip. The default `uv` development environment already includes them.

Upgrading from 0.2.0
--------------------

**Review cone limits and strategy callbacks.** Quadratic ellipsoids can
now compile to small second-order cones. The same `max_cone_score` may
therefore compile atoms that previously used cuts. Pin `formulation="sdp"`
on each quadratic atom to reproduce the original SDP. Disabling batching
alone still permits spectral compilation.

| Quadratic template | Score for dimension `d` | At `d=8` | At `d=10` |
| --- | --- | ---: | ---: |
| Original SDP | `(d + 1)**3 + 1` | 730 | 1,332 |
| Spectral SOCP | `10*d + 2` | 82 | 102 |
| Unit-ball SDP | `(d + 1)**3 + d + 1` | 738 | 1,342 |

For example, Halm's hybrid benchmark used a cap of 730 to compile groups
through dimension eight. On its spectral groups, 82 restores that split.
If the intent is a dimension cutoff across formulations, use a callback.
This example assumes a model of quadratic ellipsoid atoms only.

```python
from residopt import ResidualCompiler, Strategy, StrategyDecision

def through_eight(description, context):
    d = description.certificate.metadata["uncertainty_dimension"]
    return StrategyDecision(
        Strategy.COMPILE if d <= 8 else Strategy.ORACLE,
        "compile quadratic groups through dimension eight",
        description.cost.cone_score,
        description.oracle_cost.score,
    )

compiler = ResidualCompiler(strategy_selector=through_eight)
```

The callback controls the initial plan. Certificate restrictions and hard
cone limits still apply. Recovery can compile eligible deferred atoms if
the master is unbounded. See [verified solves](#verified-solves) below.

Supported constraints and strategies
------------------------------------

- Ellipsoidal linear support constraints as exact SOCP certificates.
- Budget-uncertainty support constraints as exact LP certificates.
- [Sparse budgeted linear rows](#budgeted-linear-programs) with batched
  LP compilation and verification in the development version.
- Opt-in [adaptive promotion](#adaptive-promotion) of repeatedly violated
  budget rows to exact LP constraints in the development version, with
  an experimental [cost-aware policy](#cost-aware-promotion).
- A [strategy selector for robust LPs](#strategy-selector-for-robust-lps)
  that chooses which budget rows to compile, screen or enforce with cuts.
- Single quadratic payloads over ellipsoids as exact spectral SOCP or S-lemma
  SDP certificates.
- Certificate labels and propagation: exact, upper envelope, relaxation, oracle.
- A simple compile-or-oracle cost rule for partial compilation.
- An opt-in [calibrated selector](#calibrated-selector-for-repeated-solves)
  for repeated quadratic ellipsoid solves with CLARABEL.
- Optional screening that solves the nominal problem, considers near-active
  atoms for compilation, and defers the others to their oracles.
- A shared solve loop with independent final verification of every atom,
  including general quadratic ellipsoids and concave interior maxima.

Verified solves
---------------

`CompiledModel.solve()` returns an objective only after checking all original
robust atoms and the master constraints at `robust_tolerance` (default `1e-5`).
Deferred atoms supply violated scenario cuts until the solution is verified.
Feasibility requires finite, ordered oracle bounds with every upper bound at
or below the requested tolerance. The quadratic oracle computes a primal
scenario value and a dual upper bound. These are floating-point checks. If
rounding or disagreement between a scenario and its support prevents a
reliable check, the solver can report an oracle error even on a feasible model.

```python
value = model.solve(solver="CLARABEL", robust_tolerance=1e-5, max_rounds=100)
print(model.solve_report.robust_feasible)
print(model.solve_report.max_residual)
```

`model.problem.status` describes the CVXPY master. `model.solve_report` records
the robust solve's status, rounds, new cuts, promotions, recovery compilations
and each atom's residual bounds.
It is a snapshot of that solve, not a guarantee after changing parameters or
variable values. `RobustSolveError` carries the report on solver failure,
unverified feasibility, or exhaustion of `max_rounds`.

If a master is unbounded, `solve()` compiles eligible deferred exact atoms and
retries. This fallback preserves the original robust constraints and respects
the configured certificate policy and cone-size cap. It does not use upper
envelopes or modified-model certificates to recover. `solve_report.recovered_atoms`
lists only the atom IDs compiled for unbounded-master recovery. Their decisions
and certificates record the reason. These constraints remain in the model for
subsequent solves. Each attempt, including an unbounded one, counts toward `max_rounds`.
Set `recover_unbounded=False` to disable recovery. The requested solver must
support the emitted cones. If recovery is unavailable or the resulting master
is still unbounded, the call raises `RobustSolveError`; an incomplete master's
unboundedness is not a conclusion about the original robust problem.

When the nominal problem is unbounded or optimal but omits `x`, planning
continues without an activity estimate. In either case, `model.screening_status`
records the solver status, `screened_atoms` is empty,
and the strategy callback receives `screened_active_fraction=None`.
If the initial master would omit `x`, a redundant equality includes the
variable and its declared domain so a feasibility solve obtains a fresh value.

`solve_master()` explicitly solves only the current master and clears the
verification report. The standalone ellipsoid/quadratic benchmarks use this
method and time a separate feasibility check within each arm. The public benchmark
measures `solve()` with verification included.
An atom with `certificate.label == "exact"` has an exact rewrite available.
Check `certificate.strategy` to see whether the compiler emitted it.
`model.exact_certificates` is true only for an entirely compiled exact
formulation of the original model. It can be false even when
`model.solve_report.robust_feasible` is true.

### Managing cuts across repeated solves

By default, `solve()` keeps all installed scenario cuts. This works well when
similar targets reuse the same small master. If the pool keeps growing as you
update CVXPY parameters, try retaining the newest cut per atom.

```python
from residopt import CutPoolPolicy

policy = CutPoolPolicy(max_per_atom=1)
for value in targets:
    target.value = value
    model.solve(solver="CLARABEL", cut_pool=policy)
    report = model.solve_report
    print(report.rounds, report.cuts_retained, report.cuts_discarded,
          report.cuts_added, report.cut_pool_size)
```

Pass the policy on each call. The solver selects cuts newest first, subject to
both `max_per_atom` and the overall `max_retained`. Each defaults to unlimited.
Use `max_retained=0` to clear scenario cuts while reusing compiled constraints
and prepared oracles. Limits apply at the start of the call. New cuts can
take `cut_pool_size` above the carryover limit. Only adaptive promotion retires
cuts during a solve. The final pool size is
`cuts_retained + cuts_added - cuts_retired`. Pruning preserves base constraints
and compiled counterparts, including those installed by recovery or promotion.
Every successful solve still checks all original atoms and master constraints.
`solve_master()` leaves the pool alone.

Set `deduplicate=True` to remove repeated scenarios at entry and skip building
cuts for identical points of the same atom during the solve. Nearby points
remain distinct. Entry removals count toward `cuts_discarded`. The report
counts suppressed proposals in `duplicates_skipped`. If all violations repeat
installed scenarios, the solver raises `RobustSolveError`. A discarded
scenario can be installed again if it becomes relevant.

### Certificate policy

By default the compiler accepts only exact and upper-envelope certificates
for `certified_model="original"`. Other scopes require an explicit name in
`acceptable_models`, for example
`ResidualCompiler(acceptable_models=("original", "half-limit"))`. A relaxation
also requires `"relaxation"` in `acceptable_labels`. Both settings replace their
respective defaults. An ineligible rewrite stays behind its original oracle.
The strategy callback cannot override these restrictions or the cone-size cap.
`solve_report.compiled_models` lists the distinct scopes of emitted counterparts.
The solver still checks the original atoms, but a modified counterpart can
change the optimum. Recovery always requires original exact certificates.

`compose_labels` accepts certificate enums and their serialized values. It
rejects unknown labels. Use it only in contexts monotone in the scalar residual
and preserve any modified model names separately.

Run a mixed SOCP/LP/oracle example:

```bash
uv run python examples/robust_hybrid.py
```

To see recovery from an unbounded nominal problem and master:

```bash
uv run python examples/unbounded_recovery.py
```

Atom data must be finite, and `x` must be a real CVXPY variable with shape `(p,)`.
Column variables `(p, 1)` are rejected to prevent silent broadcasting.
Built-in atom data is immutable, including its NumPy arrays. Construction copies
caller-owned arrays. Use `dataclasses.replace(atom, h=new_bound)` to create a
validated replacement, then compile a model with that replacement. Changing an
atom via replacement does not change an already compiled CVXPY model.

Ellipsoid oracles lazily cache the factorization of `C / rho`. Each query
forms `S @ x + s0` before applying the transpose solve and uses compensated
summation for rows with substantial cancellation. Quadratic oracles also cache
the transformed Hessian and its eigendecomposition. Spectral and unit-ball
SDP compilation share this cache with the oracle. It is reused
across decision values, tolerance refinements, and repeated solves. Replacement,
copying, and deserialization create fresh caches. Every call still computes a
fresh scenario and residual bound. `OracleResult` copies scalar bounds and
stores a read-only scenario, so callers may reuse their input buffers.

Custom atoms implement the exported `RobustAtom` protocol, including `describe`,
`compile`, `validate_x`, `oracle`, and `scenario_cut`. Descriptions let the
compiler select a strategy before constructing conic expressions.

`ResidualCompiler(strategy_selector=callback, expected_resolves=50)` calls the
policy with an `AtomDescription` and a `StrategyContext`. The context includes
the atom count, nominal active fraction when available, expected number of
solves, decision dimension, solver and requested robust tolerance. It also
reports whether screening and spectral batching are enabled and the ordered
dimensions of eligible spectral atoms.
The callback returns a `StrategyDecision`. Certificate acceptance and the
configured cone-size cap still apply. The default remains the score heuristic.
The [LP selector](#strategy-selector-for-robust-lps) uses the same argument
to plan across rows before the compiler emits any robust constraints.

### Budgeted linear programs

The development version adds `BudgetedLinearAtom`. This example compiles
two independent resource limits. To see how a change in product margins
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

The [product-mix benchmark](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/README.md)
compares these options with a vectorized CVXPY LP.

### Reusing HiGHS for repeated LPs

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
it by default. [Incremental promotion](#incremental-promotion) lets HiGHS
insert eligible budget LPs in place.
Use `warm_start=False` for a fresh native instance at entry. Switching back
to CVXPY releases the workspace. Both operations preserve installed cuts
subject to the [cut policy](#managing-cuts-across-repeated-solves).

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

The [persistent LP study](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/README.md#persistent-highs)
found the largest gains when changes in margins triggered many new cuts.
Fully compiled LPs showed smaller gains.

### Adaptive promotion

When a few budget rows keep generating cuts, you can have Residopt replace
those cuts with each row's exact LP counterpart. Enable this once when
building the model. The default compiler leaves promotion off.

```python
from residopt import BudgetPromotionPolicy, ResidualCompiler

compiler = ResidualCompiler(
    budget_promotion=BudgetPromotionPolicy(after_violations=2, max_batches=1)
)
```

With `compile_problem()`, eligible budget rows start on cuts. Include
nominal limits or other bounds in `base_constraints` to keep the initial
master bounded. A strategy callback or `compile_screened_problem()` keeps
its initial choices. Only deferred rows can then move to the LP.
Eligible rows are built-in `BudgetedLinearAtom` and `BudgetSupportAtom`
instances with positive budget and nonempty uncertainty, and an exact LP
for the original model allowed by the certificate policy and cone limit.
For example, `max_cone_score=0` blocks promotion.

The first violation adds a cut. By default the second promotes the row.
The count includes earlier installed cuts even if pruned, plus the current
violation. Suppressed duplicates and nominal screening do not count.
The solver promotes all qualifying rows in that round together, removes
only their cuts and solves the revised master. Every original row still
undergoes verification. Counts and permanent LPs persist across `solve()`
calls on the same model.

The default policy allows one promotion round per model. Set `max_batches=None` to
allow later rounds too. `solve_report.promotions` records each atom ID,
round, violation count and number of retired cuts for this solve.
`solve_report.promoted_atoms` lists the IDs. The updated strategies appear
in `model.decisions` and `model.certificates`.

Run `uv run python examples/adaptive_budget.py` to see a cut replaced
after a margin change. In the [product-mix comparison](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/README.md#adaptive-promotion),
one promotion round beat cuts alone in 37 of 40 trials. Nominal screening
was faster in 38 of 40 comparisons with promotion. Try screening first
when the nominal solution predicts which limits will bind.

### Incremental promotion

When several promotion rounds are likely, try inserting the new rows and
auxiliary columns directly into the persistent LP.

```python
compiler = ResidualCompiler(
    budget_promotion=BudgetPromotionPolicy(max_batches=None, incremental_highs=True)
)
# Compile once, then use model.solve(backend="persistent_highs") on each update.
```

This option also works with `CostAwarePromotionPolicy`. It applies to
built-in budget rows on ordinary decision vectors when all current and
incoming cuts have native rows. Otherwise the backend rebuilds from the
public CVXPY master. The default CVXPY backend ignores the flag. The
public problem always includes the new constraints and variables, and
verification still checks each original row and the auxiliary bounds.

`solve_report.highs.promotion_updates` counts batches inserted in place.
These count as reuses. `promotion_columns` and `promotion_rows` count the
LP additions. `bases_preserved` counts updates that kept a valid simplex
basis. `bases_repaired` counts updates where HiGHS restored one after
retiring cuts. An update can proceed without a basis. A failed native
edit raises a solver error and discards the workspace. A retry rebuilds
from the revised public problem.

See the [paired insertion and basis experiment](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/README.md#incremental-highs-promotion)
for the effect on repeated promotion.

### Cost-aware promotion

On a sequence of LPs, a permanent rewrite might save several separation
rounds or trigger a costly rebuild just before the workload ends. Use
`CostAwarePromotionPolicy` to compare those costs on the current model.

```python
from residopt import CostAwarePromotionPolicy, ResidualCompiler

compiler = ResidualCompiler(
    expected_resolves=18,
    budget_promotion=CostAwarePromotionPolicy(),
)
```

Include the first solve in `expected_resolves`. Reuse the compiled model
and backend for the sequence. Each verified `solve()` consumes one slot.
Failed attempts and `solve_master()` consume none. At or beyond the last
expected solve, the policy keeps generating cuts. With the default
`expected_resolves=1` it never promotes.

From the second violation onward, the policy estimates how much separation
time each eligible row could save over the remaining solves. It charges
for extra LP variables and one shared master update. The
`rebuild_seconds` estimate uses the cold master time until the first
rewrite, then the time to update and solve the revised master. This
includes native insertion when enabled. An explicit `rebuild_seconds`
overrides the estimate. A rejected row receives a cut and can qualify
again. The policy allows multiple batches unless
you set `max_batches`. Certificate checks, unbounded-master recovery and
final verification apply as usual.

The first solve uses measured separation time. On later solves, the
policy also estimates the chance that each row will need another cut.
Multiple cuts in a single solve count as one observation. Quiet updates
lower the estimate, while repeated activity raises it. A wide row costs
more to compile because it needs more auxiliary variables. To use the
original elapsed-time rule, pass
`CostAwarePromotionPolicy(estimate_recurrence=False)`.

Inspect `model.solve_report.promotion_decisions` for the remaining horizon,
per-row costs, shared update estimate, selected IDs and reason. Each
estimate reports `cut_probability`, `repeat_solves` and `opportunities`.
The default rule reports `None` on the first solve or when disabled. Decisions
are proposals. `model.solve_report.promotions` records installed changes.

This policy is experimental. See the [mixed-width comparison](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/README.md#estimating-repeat-cuts).
On those sequences the new estimate reduced later rebuilds by 41%
and matched the one-batch `BudgetPromotionPolicy()` in geometric mean
time. Use that simpler rule as a baseline for your workload.

With incremental HiGHS, [tests on blending, routing and staffing](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/families.md)
found no consistent speedup from the cost estimate. For repeated solves,
compare it with `BudgetPromotionPolicy(max_batches=None, incremental_highs=True)`.

### Estimating avoided master solves

Several rows can add cuts in the same round. Promoting one of those rows
may leave the number of master solves unchanged. To estimate how many
future rounds a **batch** could avoid, enable the experimental option
when building a repeated workload.

```python
compiler = ResidualCompiler(
    expected_resolves=18,
    budget_promotion=CostAwarePromotionPolicy(
        incremental_highs=True, estimate_master_solves=True
    ),
)
```

Use the same model with `solve(backend="persistent_highs")` for each
update. The estimator uses the default `estimate_recurrence=True`.
It combines row activity and the number of cuts per active solve,
discounts rounds still needed by other rows and compares the predicted
time savings with the cost of expanding the LP. It leaves the original
verification and promotion eligibility checks in place.

Each entry in `solve_report.promotion_decisions` records
`predicted_master_solves` for future separation under the current plan,
`proposed_atoms` before the shared cost test, `avoided_master_solves`
for that proposal and `seconds_per_round`. The forecast excludes the
current solve and the first master required on every future update.
The [timing and replay study](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/master_solves.md)
found that the rule reduced extra rounds relative to the previous
cost estimate. Unlimited incremental promotion was slightly faster overall.

### Strategy selector for robust LPs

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
| `adaptive` | Above the active limit for repeated solves, start with the same split and enable [promotion](#adaptive-promotion). |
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

In the [80-workload comparison](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/README.md#lp-strategy-selection),
the selector took 1.08× the fastest of four fixed plans on a geometric-mean
basis. The largest gains over screening came on wide, crowded repeated LPs.
Screening alone beat the selector on all ten single-solve cases. When you
already know that many wide rows will bind repeatedly, starting directly
with adaptive promotion can save the nominal solve.
The [robust LP research assessment](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/research.md)
examines when continuing to promote rows after the first solve pays off.

### Quadratic ellipsoid formulations

`QuadraticEllipsoidAtom(..., formulation="auto")` proposes the spectral SOCP
from uncertainty dimension four for a single atom. When at least two
compatible quadratic atoms are present, `ResidualCompiler` considers
dimensions two and three for spectral compilation as well. The shape and
coefficients must pass a numerical scale check. Other automatic cases use
the SDP. This choice precedes screening and the compile-or-oracle decision.
Both rewrites allow indefinite Hessians and singular optimal margins.

```python
from dataclasses import replace

reference = replace(atom, formulation="sdp")
spectral = replace(atom, formulation="socp")
for candidate in (reference, spectral):
    plan = candidate.describe()
    print(plan.certificate.template, plan.cost.cone_score)
```

Explicit `"socp"` also works below dimension four and raises `ValueError`
if the scale check fails. The certificate records the proposed template
and `metadata["formulation_reason"]`. Check its `strategy` to see whether
the compiler emitted it. The original-atom verifier runs in either case.

By default the compiler stacks the selected spectral constraints in CVXPY,
even when their dimensions differ. Each atom keeps its own multiplier,
weights, cone score, certificate and residual check. Inspect
`model.certificates` for the actual plan and `model.spectral_batches` for
the atom IDs assembled together. A single survivor keeps its planned
formulation. Standalone `atom.describe()` and `atom.compile(x)` use the
single-atom rule. Set `ResidualCompiler(batch_spectral=False)` to use that
rule throughout and emit each constraint separately.

When the geometry fails the scale check, automatic selection uses the
`unit_ball_quadratic_ellipsoid_sdp` template. It avoids forming the
Gram matrix of the shape, which squares its condition number. The
original SDP remains the default for small isolated atoms and for large
coefficients when the geometry passes. The selector uses the score rule
for the unit-ball SDP because its linking equations change the cost.
Extreme scaling can still cause solver or verification failures.
See the [derivation and numerical checks](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/spectral/README.md).

### Calibrated selector for repeated solves

When solving a sequence of nearby objectives with the same quadratic
ellipsoid constraints, you can opt into a measured wall-time comparison.
Count the first solve in `expected_resolves` and use the same solver and
tolerance for planning and solving.

```python
from residopt import CalibratedSelector, ResidualCompiler

options = dict(solver="CLARABEL", robust_tolerance=1e-5)
compiler = ResidualCompiler(
    strategy_selector=CalibratedSelector(),
    expected_resolves=len(targets),
)
target.value = targets[0]
model = compiler.compile_screened_problem(
    objective=objective, x=x, atoms=atoms, **options
)
for decision in model.decisions:
    print(decision.strategy, decision.reason, decision.workload_estimate)
for value in targets:
    target.value = value
    model.solve(**options)
```

`compile_problem` also accepts these options as planning hints. Neither
compilation method sets solver options for subsequent calls to `solve`.
The selector compares first-solve and later costs for each plan. It defers a
quadratic atom when the predicted speedup exceeds `minimum_speedup` (default
`1.5`). It assumes the default cut pool. Estimates describe alternative
whole workloads and should never be summed across atoms.

The packaged profile covers CLARABEL at robust tolerance `1e-5` or `1e-6`,
2–50 solves, 1–16 atoms, 1–8 decision coordinates and uncertainty dimensions
4–24. When screened, at least 25% of atoms must be active. Unsupported inputs,
including an unspecified solver, use the score heuristic. Inactive atoms
stay deferred. Decisions without a calibrated estimate have
`workload_estimate=None`. Separate measurements drive the
[batched](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/batching/README.md),
[individual spectral SOCP](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/spectral/README.md)
and [SDP](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/selector/README.md)
estimates.

### Using timings from previous solves

For repeated, unscreened spectral workloads, measure both compilation and
retained cuts on earlier sequences with representative updates. The
[runnable example](https://github.com/nahuaque/residopt/blob/main/examples/repeated_spectral.py)
times and verifies paired trials, then uses their median costs to plan
another sequence. Run it with `uv run python examples/repeated_spectral.py`.

```python
from residopt import CalibratedSelector, ResidualCompiler, SpectralProfile

profile = SpectralProfile.from_trials(
    solver="CLARABEL", robust_tolerance=1e-6, decision_dimension=x.size,
    spectral_dimensions=tuple(a.uncertainty_dimension for a in atoms),
    trials=trials,  # WorkloadEstimate records, in seconds
)
compiler = ResidualCompiler(
    strategy_selector=CalibratedSelector(spectral_profile=profile),
    expected_resolves=len(targets),
)
model = compiler.compile_problem(
    x=x, objective=objective, atoms=atoms,
    solver=profile.solver, robust_tolerance=profile.robust_tolerance,
)
```

Each trial includes setup in the first interval and reports the mean
cost per later solve. The local profile applies to the whole model when
batching is enabled, all atoms are eligible for spectral compilation,
and the solver, tolerance, decision count and ordered uncertainty dimensions
match. Use equal-length trials and plan between two and that many solves.
Otherwise the selector falls back to the packaged estimates or score rule.
Choose a profile for your update pattern, solver options and hardware.
ResidOpt does not infer future parameter changes or run calibration implicitly.

### Benchmark results

Batching reduced the sum of median times from **0.701 s to 0.651 s** on
16 mixed workloads. On five held-out Halm networks the local profile
selected cuts for 30 small updates, taking **152 ms** against **409 ms**
for compilation. With larger updates it kept compilation and took 411 ms
against 391 ms for cuts. These measurements include setup and verification.
Local calibration costs are separate.

The [benchmark guide](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/README.md)
compares the current results with the earlier individual SOCP and 0.2.0
SDP studies. To reproduce the mixed comparison, run the following command
with a fresh output directory.

```bash
uv run python benchmarks/mixed_workloads.py --compare-batching --output tmp/benchmarks/batched-mixed
```

Examples and tests
------------------

Run the robust conic regression example from the paper.

```bash
uv run python examples/robust_regression.py
```

Run tests:

```bash
uv run pytest
```

Timing the public solver
------------------------

Compilation and each verified solve expose immutable timing snapshots:

```python
from dataclasses import asdict

value = model.solve(solver="CLARABEL")
print(asdict(model.compilation_timing))
print(asdict(model.solve_report.timing))
print(model.solve_report.oracle_stats)  # calls, iterations, seconds per atom
```

`master_solve_seconds`, `oracle_seconds`, `cut_build_seconds`, `promotion_seconds`,
`recovery_seconds` and `constraint_check_seconds` are disjoint wall-clock
phases. The remaining time is available as `timing.overhead_seconds`.
`solver_core_seconds` is a subset
of master time, or `None` when any solver call omits it.
`cut_build_seconds` includes pool selection, duplicate checks and CVXPY
master rebuilds for cuts. `promotion_seconds` covers cost comparisons,
installing exact LPs, retiring their cuts and installing other pending
cuts in the same round.
Native LP updates, rebuilds and cut synchronization are part of
`master_solve_seconds`.
`final_verification_seconds` is the terminal oracle pass plus the master
constraint check: it overlaps oracle/check time and must not be added again.
Compilation's nominal solve and screening oracle times are subsets of its total.
Counters reset on each solve and include attempted oracle calls on failure;
`RobustSolveError.report` carries the diagnostics recorded before failure.
Screening calls are timed separately in `compilation_timing`.

Run a reproducible comparison of full compilation, oracle cuts, and the default
screened hybrid using the public verified API:

```bash
uv run python benchmarks/hybrid_solver.py --suite all --repeat 3 --workload-size 3 --output tmp/benchmarks/hybrid.json
```

The benchmark includes cold preparation, screening, repeated parameter updates,
recovery, and final verification. It retains failed trials in JSON, records
source/package provenance, and reports objective and solution gaps against full
compilation. See [the public solver benchmark notes](https://github.com/nahuaque/residopt/blob/main/docs/HybridBenchmark.md)
for methodology and the measured cache comparison. Use
[`--compare-cut-pools`](https://github.com/nahuaque/residopt/blob/main/docs/HybridBenchmark.md#comparing-cut-retention)
to measure the cost of retaining all, one per atom, or zero cuts between solves.

Run the ellipsoid support benchmark:

```bash
uv run python benchmarks/ellipsoid_support.py
```

Both standalone scripts start each strategy with fresh atoms, separate from
the nominal screen. Wall time includes model construction, cut installation,
solver calls and final verification. `comp_solve` and `cut_solve` time CVXPY
solve calls. `comp_core` and `cut_core` are solver-reported times. `core_up`
compares solver time plus oracle time on each side. The amortization CSVs
separate the first cold solve from later warm solves. See the
[timing protocol and validation results](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/README.md).

To generate the controlled uplift-vs-active-fraction sweep:

```bash
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --repeat 5
```

The activity suite uses curved disk constraints in a shared subspace so the
target active fraction is reflected in the final robust solution. The default
cut policy adds all violated cuts per round, which is the stronger cutting-plane
baseline. To force a one-cut-at-a-time diagnostic:

```bash
uv run python benchmarks/ellipsoid_support.py --suite activity --baseline eager --cut-policy most_violated --repeat 5
```

Larger optional random cases are available with:

```bash
uv run python benchmarks/ellipsoid_support.py --suite scale --case m200_d50 --repeat 3
```

To test tolerance coupling in the oracle layer:

```bash
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --tolerance-sweep
```

The `req_inner` column reports the largest swept inner tolerance that passed the
final robust feasibility check for that case and baseline. Rows with status
`inner_verified_final_infeasible` are deliberately retained: they are cases where
the oracle loop reported convergence at its inner tolerance but failed the final
pessimization pass at the requested robust tolerance.

To sweep requested robust tolerances with a refined ratio grid and verify the
empirical coupling `inner = O(outer)`:

```bash
uv run python benchmarks/ellipsoid_support.py --case large --baseline eager --refined-tolerance-sweep --repeat 2 --csv tmp/benchmarks/ellipsoid_tolerance_refined.csv
```

To test repeated-solve amortization for exact SOCP atoms:

```bash
uv run python benchmarks/ellipsoid_support.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/ellipsoid_amortization.csv
```

Run the quadratic S-lemma SDP benchmark:

```bash
uv run python benchmarks/quadratic_ellipsoid.py
```

This compares exact SDP compilation for quadratic ellipsoidal payloads against a
cutting-plane baseline with a numerical trust-region pessimizer. The `oracle_it`
column reports trust-region secular iterations, so this suite is the first place
where inner-oracle work is not just a closed-form norm evaluation.

To generate the fixed-activity quadratic `m x d` crossover grid:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite grid --repeat 5 --baseline eager --csv tmp/benchmarks/quadratic_grid.csv
```

To test repeated-solve amortization for quadratic S-lemma SDP atoms:

```bash
uv run python benchmarks/quadratic_ellipsoid.py --suite amortization --workload-size 50 --baseline lazy --csv tmp/benchmarks/quadratic_amortization.csv
```

To validate the empirical decision rule on generated summary CSVs:

```bash
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target core --out tmp/benchmarks/decision_rule_core_apriori_loso.csv
uv run python benchmarks/decision_rule.py tmp/benchmarks/ellipsoid_smoke.csv tmp/benchmarks/ellipsoid_scale_m200.csv tmp/benchmarks/ellipsoid_activity.csv tmp/benchmarks/ellipsoid_amortization.csv tmp/benchmarks/quadratic_smoke.csv tmp/benchmarks/quadratic_scale.csv tmp/benchmarks/quadratic_activity_controlled.csv tmp/benchmarks/quadratic_grid.csv tmp/benchmarks/quadratic_amortization.csv --target wall --feature-set wall --out tmp/benchmarks/decision_rule_wall_features_loso.csv
```

The default `leave-one-suite-out` split measures transfer across files.
To test unseen numerical problems, use `leave-one-problem-out`. It keeps
all workload, policy and tolerance variants of a base problem in one fold.
The validator reports winner accuracy and excess time over the fastest
verified arm in each comparison. Run it on the saved December summaries with

```bash
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv --protocol leave-one-problem-out --target wall --feature-set wall
```

For repeated solves, `--feature-set workload` estimates cold and warm costs
separately. It ranks cached compilation against the available cut policies.
To test it on ten separate workloads and save one choice per workload, run

```bash
uv run python benchmarks/decision_rule.py docs/benchmark_validation/*.csv docs/benchmark_validation/workloads/calibration.csv --feature-set workload --holdout docs/benchmark_validation/workloads/holdout.csv --workload-out tmp/benchmarks/workload_choices.csv
```

The [wall-time predictor study](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/workloads/README.md)
compares excess time and accuracy with the original model and shows how to
choose a strategy using only pre-solve inputs. This experimental predictor
leaves the production compiler policy unchanged.

The default features are available before running a baseline. Use
`--feature-set wall` for modeling-overhead and cut-policy features.
Reserve `--feature-set leaky` for post-solve diagnostics.

Validation requires explicit final-feasibility rates for both strategies and
a measured nominal screening fraction. Legacy summaries without those fields
are excluded with a warning. Generate fresh summaries with the current scripts.
The frozen paper artifacts retain their original schema and results.

See [the December validation study](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/README.md)
for current results and [the historical analysis](https://github.com/nahuaque/residopt/blob/main/docs/BenchmarkAnalysis.md)
for the July measurements. The frozen CSV snapshot behind the paper's benchmark
table is in [the benchmark archive](https://github.com/nahuaque/residopt/tree/main/docs/benchmark_artifacts).

Research context
----------------

[JuMPeR](https://jumper.readthedocs.io/en/latest/jumper.html#oracles)
already lets constraint-specific oracles reformulate constraints and add
cuts in a shared master. [ROmodel](https://arxiv.org/abs/2105.08598)
provides solvers for both approaches.
[Bertsimas, Dunning and Lubin](https://optimization-online.org/2014/04/4336/)
studied how performance varies by instance and ran the two methods in
parallel. The contribution explored here is the combination of explicit
rewrite guarantees and cost-based decisions for individual atoms.
The [prior-art review](https://github.com/nahuaque/residopt/blob/main/docs/PriorArtSweep.md)
explains how the paper uses enriched residuation to organize and compose
those guarantees.

License
-------

Code and project support files are licensed under the MIT License. The
ResidualCompilation paper is licensed under Creative Commons Attribution 4.0
International (CC BY 4.0). See `LICENSE` for the artifact-specific terms.
