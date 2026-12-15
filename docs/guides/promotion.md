# Adaptive promotion

This guide uses the development version on `main`. Start with a
[budgeted linear program](linear-programs.md). Use the
[LP selector](linear-programs.md#strategy-selector-for-robust-lps) to plan
the initial split or configure promotion directly. Promotion is permanent
for the lifetime of the compiled model.

Benchmark against full compilation and nominal screening on your own
updates. In the [four-family comparison](../benchmark_validation/budget/enforcement.md),
continued promotion helped most on blends with large price changes.
Compiling all eight hub constraints up front won every routing comparison
against unlimited promotion. The [checkpoint study](../benchmark_validation/budget/revisit.md)
also found that waiting three solves to finish compiling routing rows
was costly, even when the best continuation was known in hindsight.

## Promoting on repeated violations

Residopt can replace a repeatedly violated row's scenario cuts with
its exact LP counterpart. Enable this once when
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
after a margin change. In the [product-mix comparison](../benchmark_validation/budget/README.md#adaptive-promotion),
one promotion round beat cuts alone in 37 of 40 trials. Nominal screening
was faster in 38 of 40 comparisons with promotion. Try screening first
when the nominal solution predicts which limits will bind.

## Incremental promotion

When several promotion rounds are likely, try inserting the new rows and
auxiliary columns directly into the [persistent LP](linear-programs.md#reusing-highs-for-repeated-lps).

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

See the [paired insertion and basis experiment](../benchmark_validation/budget/README.md#incremental-highs-promotion)
for the effect on repeated promotion.

## Cost-aware promotion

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

This policy is experimental. See the [mixed-width comparison](../benchmark_validation/budget/README.md#estimating-repeat-cuts).
On those sequences the new estimate reduced later rebuilds by 41%
and matched the one-batch `BudgetPromotionPolicy()` in geometric mean
time. Use that simpler rule as a baseline for your workload.

With incremental HiGHS, [tests on blending, routing and staffing](../benchmark_validation/budget/families.md)
found no consistent speedup from the cost estimate. For repeated solves,
compare it with `BudgetPromotionPolicy(max_batches=None, incremental_highs=True)`.

## Estimating avoided master solves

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
The [timing and replay study](../benchmark_validation/budget/master_solves.md)
found that the rule reduced extra rounds relative to the previous
cost estimate. Unlimited incremental promotion was slightly faster overall.

See the [repeated policy comparisons](../benchmark_validation/budget/README.md#repeated-policy-comparisons)
for results by workload and backend.
