# Changelog

## Unreleased

- Add opt-in `CostAwarePromotionPolicy(estimate_master_solves=True)`.
  Estimate how many future separation rounds a batch could avoid and
  report the forecast in `solve_report.promotion_decisions`. See the
  [benchmark and replay study](docs/benchmark_validation/budget/master_solves.md).
- Add opt-in `incremental_highs=True` to both budget promotion policies.
  Persistent HiGHS can retire cuts, insert permanent LP rows and auxiliary
  columns, and reuse or repair the simplex basis. Inspect native edits and
  basis counts in `solve_report.highs`. See the [paired comparison](docs/benchmark_validation/budget/README.md#incremental-highs-promotion).
- Estimate repeat cuts per row across verified solves in the opt-in
  `CostAwarePromotionPolicy`. Set `estimate_recurrence=False` for the
  original elapsed-time rule. See the [mixed-width tests](docs/benchmark_validation/budget/README.md#estimating-repeat-cuts).
- Add experimental `CostAwarePromotionPolicy` for budget rows. Compare
  measured separation work over the remaining solves with LP expansion
  and a shared rebuild. Inspect proposals in `solve_report.promotion_decisions`.
  See the [benchmark](docs/benchmark_validation/budget/README.md#cost-aware-promotion).
- Add opt-in `LPStrategySelector` for batched budget LPs with HiGHS.
  Choose full compilation, nominal screening, retained cuts or adaptive
  promotion. Inspect the initial choice in `model.lp_selection`.
  With the selector, `compile_problem()` can run a nominal solve and accepts
  `active_tolerance` and `solve_kwargs` for it. See the [example](examples/lp_selector.py)
  and [benchmark](docs/benchmark_validation/budget/README.md#lp-strategy-selection).
- Add opt-in `BudgetPromotionPolicy` for repeated violations of built-in
  budget rows. The default policy promotes on the second violation and
  limits promotion to one round per model. Track permanent LP rewrites,
  retired cuts and time in `solve_report.promotions`, `cuts_retired` and
  `timing.promotion_seconds`. See the [example](examples/adaptive_budget.py)
  and [comparison](docs/benchmark_validation/budget/README.md#adaptive-promotion).
- Add opt-in `backend="persistent_highs"` for repeated continuous LP solves.
  Update costs, bounds and built-in budget cuts in place and report native
  work in `solve_report.highs`. CVXPY remains the default. Declare
  `highspy` directly at the minimum version already required by CVXPY.
  See the [paired comparison](docs/benchmark_validation/budget/README.md#persistent-highs).
- Add `BudgetedLinearAtom` for one-sided coefficient uncertainty with dense
  or sparse input vectors. Scenarios use nonzero deviation columns in sorted
  order. Rows with no deviations return an empty scenario.
- Batch compatible budget LPs and verification by default, including
  `BudgetSupportAtom`. Named auxiliary values in a batch are now indexed
  expressions. Use `ResidualCompiler(batch_budget=False)` for individual
  variables and checks. Inspect emitted groups in `model.budget_batches`.
- Add a [production example](examples/budgeted_production.py) and a
  [six-solve comparison](docs/benchmark_validation/budget/README.md).

## 0.3.0 (2026-12-13)

### Upgrading from 0.2.0

- Review `max_cone_score` and callbacks that inspect PSD blocks or template
  names. A limit of 730 admitted the original SDP through dimension eight.
  The new spectral score is `10*d + 2`, so even dimension 64 fits. For
  spectral atoms, 82 admits dimensions through eight. For a fixed dimension
  cutoff across formulations, see the [selector example](docs/guides/ellipsoids.md#upgrading-from-020).
- Pin `QuadraticEllipsoidAtom(..., formulation="sdp")` to reproduce the
  original SDP and its score. `ResidualCompiler(batch_spectral=False)`
  disables grouping and keeps the single-atom dimension rule. It still
  allows spectral compilation.

### Quadratic ellipsoids and repeated solves

- Quadratic ellipsoids now default to an exact spectral SOCP from uncertainty
  dimension four when the scale check passes. Use `formulation="socp"` to
  require this rewrite when compiled. It rejects unsafe scales.
- For poorly scaled ellipsoid geometry, automatic selection uses a unit-ball
  SDP with `d` linking equalities. Its score is `(d + 1)**3 + d + 1`.
  This fixes a solver failure on a rotated eight-dimensional ellipsoid.
  All formulations retain the original-atom verification step.
- The compiler batches compatible spectral constraints by default, including
  different dimensions. Automatic selection now considers dimensions two
  and three in groups. Inspect `model.spectral_batches` or pass
  `ResidualCompiler(batch_spectral=False)` for individual assembly.
- `CalibratedSelector` uses separate timing profiles for individual SOCPs,
  batched SOCPs and the original SDP. It applies the score heuristic to the
  unit-ball SDP. It also accepts a local
  `SpectralProfile` for repeated unscreened workloads. Measure paired
  sequences with representative updates as in `examples/repeated_spectral.py`.

## 0.2.0 (2026-12-13)

### Upgrading from 0.1.0

- `CompiledModel.solve()` now checks every original robust atom and the master
  constraints before returning an objective. It can add scenario cuts and
  retry an unbounded master with eligible exact counterparts. Catch
  `RobustSolveError` and inspect `exc.report` when verification fails. For the
  previous behavior, call `solve_master()`. This clears `solve_report`.
  If you construct `CompiledModel` directly, provide the original `atoms`
  and decision variable `x` for verification, or use `ResidualCompiler`.
- Use `model.solve_report.robust_feasible` to check a solution.
  `model.exact_certificates` describes the formulation and is false when
  any atom is deferred or certified for a modified model.
- The default compiler accepts exact and upper-envelope certificates for
  the original model. Relaxations must name a modified `certified_model`.
  Opt in to both its scope in `acceptable_models` and the relaxation label
  in `acceptable_labels` to allow that rewrite.
- Pass a real, one-dimensional CVXPY variable as `x` and use finite atom
  data. Built-in atoms copy and freeze their inputs. Use
  `dataclasses.replace` and recompile to change a bound. Custom atoms must
  implement the `RobustAtom` protocol, including an oracle returning
  `OracleResult` with finite residual bounds and a scenario.
- `residual_value()` returns the numerical upper bound. Use
  `atom.oracle(x_value).residual` for the value at the returned scenario.
- SciPy is now a direct dependency. Install `residopt[benchmarks]` if you
  need scikit-learn for the benchmark scripts. Python 3.13 remains the minimum.

### Other changes

- Quadratic ellipsoid oracles handle interior maxima and supply bounds for
  numerical verification. Repeated queries reuse matrix factorizations.
- `CutPoolPolicy` controls how many scenario cuts carry over between solves.
  The default keeps all cuts.
- `CalibratedSelector` can estimate the cost of first and subsequent solves
  for repeated quadratic ellipsoid workloads with CLARABEL. The original
  score heuristic remains the default.
- Compilation and solve reports include timings and oracle statistics.
  Benchmarks cover complete workloads and validation on held-out problems.
- A [mixed-workload benchmark](docs/benchmark_validation/mixed/README.md)
  compares six strategies on 16 problems with LP, SOCP and SDP rewrites.
