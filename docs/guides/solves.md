# Verified solves

Start with the [first solve](../../README.md#installation-and-first-solve).
Use its compiled `model` to inspect the solve report. Run shell commands
from the repository root.

Each uncertain constraint is an *atom*. The compiler can emit a linear
program (LP) for budgeted uncertainty, a second-order cone program (SOCP)
for linear ellipsoidal support, or an SOCP or semidefinite program (SDP)
for a quadratic constraint over an ellipsoid. It can also defer a constraint
to its oracle. The master is the CVXPY problem with the current set of
compiled constraints and cuts.

## Reading the solve report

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
The report describes that solve only. Solve again after changing parameters or
variable values. `RobustSolveError` carries the report on solver failure,
unverified feasibility, or exhaustion of `max_rounds`.

`solve_master()` explicitly solves only the current master and clears the
verification report. The standalone ellipsoid/quadratic benchmarks use this
method and time a separate feasibility check within each arm. The public benchmark
measures `solve()` with verification included.
An atom with `certificate.label == "exact"` has an exact rewrite available.
Check `certificate.strategy` to see whether the compiler emitted it.
`model.exact_certificates` is true only for an entirely compiled exact
formulation of the original model. It can be false even when
`model.solve_report.robust_feasible` is true.

## Recovering an unbounded master

If a master is unbounded, `solve()` compiles eligible deferred exact atoms and
retries. This fallback preserves the original robust constraints and respects
the configured certificate policy and cone-size cap. It does not use upper
envelopes or modified-model certificates to recover. `solve_report.recovered_atoms`
lists only the atom IDs compiled for unbounded-master recovery. Their decisions
and certificates record the reason. These constraints remain in the model for
subsequent solves. Each attempt, including an unbounded one, counts toward `max_rounds`.
Set `recover_unbounded=False` to disable recovery. The requested solver must
support the emitted cones. If recovery is unavailable or the resulting master
is still unbounded, the call raises `RobustSolveError`. The original robust problem
may still be bounded even if the incomplete master is unbounded.

## Nominal screening

`compile_screened_problem()` solves the nominal problem first. It considers
near-active atoms for compilation and defers the others to their oracles.
See the [mixed example](../../examples/robust_hybrid.py) for a model that
combines SOCP, LP and oracle enforcement.

When the nominal problem is unbounded or optimal but omits `x`, planning
continues without an activity estimate. In either case, `model.screening_status`
records the solver status, `screened_atoms` is empty,
and the strategy callback receives `screened_active_fraction=None`.
If the initial master would omit `x`, a redundant equality includes the
variable and its declared domain so a feasibility solve obtains a fresh value.

## Managing cuts across repeated solves

By default, `solve()` keeps all installed scenario cuts. This works well when
similar targets reuse the same small master. If the pool keeps growing as you
update CVXPY parameters, try retaining the newest cut per atom. Reuse
`x` and `bound` from the first solve, but force cuts for this example.

```python
from residopt import CutPoolPolicy

target = cp.Parameter()
model = ResidualCompiler(max_cone_score=0).compile_problem(
    objective=cp.sum_squares(x - target), x=x, atoms=[bound]
)
targets = [2.0, 1.5, -2.0]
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

## Certificate policy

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

## Examples from a source checkout

Run a mixed SOCP/LP/oracle example.

```bash
uv run python examples/robust_hybrid.py
```

The recovery example starts with an unbounded nominal problem and master.

```bash
uv run python examples/unbounded_recovery.py
```

Run the robust conic regression example from the paper.

```bash
uv run python examples/robust_regression.py
```

## Atom data and oracle caches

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

## Custom atoms and strategy callbacks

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
The [LP selector](linear-programs.md#strategy-selector-for-robust-lps) uses the same argument
to plan across rows before the compiler emits any robust constraints.

For timing diagnostics, see [Timing the public solver](benchmarks.md#timing-the-public-solver).
