# Changelog

## Unreleased

- Quadratic ellipsoids now default to an exact spectral SOCP from uncertainty
  dimension four when the scale check passes. Set `formulation="sdp"` to
  reproduce the previous rewrite or `"socp"` to require spectral emission
  when compiled. Both use the original-atom verifier.
- Revisit `max_cone_score` and callbacks that depend on PSD blocks. Spectral
  atoms score `10*d + 2` and have their own certificate template. The opt-in
  calibrated selector uses separate SOCP and SDP timing profiles.
- The compiler batches compatible spectral constraints by default, including
  different dimensions. Automatic selection now considers dimensions two
  and three in groups. Inspect `model.spectral_batches` or pass
  `ResidualCompiler(batch_spectral=False)` for individual assembly.
- `CalibratedSelector` accounts for batching and accepts a local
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
