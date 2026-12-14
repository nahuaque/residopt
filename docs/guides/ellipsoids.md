# Quadratic ellipsoids

Use this guide to [choose a formulation](#quadratic-ellipsoid-formulations),
[plan repeated solves](#calibrated-selector-for-repeated-solves) or
[upgrade from 0.2.0](#upgrading-from-020). The
[mixed model](../../examples/robust_hybrid.py) shows how to construct a
quadratic atom. For a linear expression over an ellipsoid, see the
[first solve](../../README.md#installation-and-first-solve).

## Quadratic ellipsoid formulations

`QuadraticEllipsoidAtom(..., formulation="auto")` proposes the spectral SOCP
from uncertainty dimension four for a single atom. When at least two
compatible quadratic atoms are present, `ResidualCompiler` considers
dimensions two and three for spectral compilation as well. The shape and
coefficients must pass a numerical scale check. Other automatic cases use
the SDP. This choice precedes screening and the compile-or-oracle decision.
Both rewrites allow indefinite Hessians and singular optimal margins.

Compare the two templates for a four-dimensional unit ball.

```python
from dataclasses import replace

import cvxpy as cp
import numpy as np
from residopt import QuadraticEllipsoidAtom

atom = QuadraticEllipsoidAtom(
    atom_id="limit", C=np.eye(4), rho=1, H=np.eye(4),
    S=np.eye(4, 2), s0=np.zeros(4), r=np.zeros(2), r0=0,
    g=np.zeros(2), h=1.5,
)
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
See the [derivation and numerical checks](../benchmark_validation/spectral/README.md).

## Calibrated selector for repeated solves

When solving a sequence of nearby objectives with the same quadratic
ellipsoid constraints, you can opt into a measured wall-time comparison.
Count the first solve in `expected_resolves` and use the same solver and
tolerance for planning and solving. Here `target` is a CVXPY parameter
in `objective` and `targets` is the sequence of values to solve for.

```python
from residopt import CalibratedSelector, ResidualCompiler

x = cp.Variable(2)
target = cp.Parameter(2)
targets = [[2.0, 0.0], [2.0, 0.01], [2.0, 0.02]]
objective = cp.sum_squares(x - target)
atoms = [atom]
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
[batched](../benchmark_validation/batching/README.md),
[individual spectral SOCP](../benchmark_validation/spectral/README.md)
and [SDP](../benchmark_validation/selector/README.md)
estimates.

## Using timings from previous solves

For repeated, unscreened spectral workloads, measure both compilation and
retained cuts on earlier sequences with representative updates. The
[runnable example](../../examples/repeated_spectral.py)
times and verifies paired trials, then uses their median costs to plan
another sequence. Run it with `uv run python examples/repeated_spectral.py`.
The following snippet assumes you have collected `trials` for the same
model dimensions and solver settings.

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
Residopt does not infer future parameter changes or run calibration implicitly.

## Benchmark results

Batching reduced the sum of median times from **0.701 s to 0.651 s** on
16 mixed workloads. On five held-out Halm networks the local profile
selected cuts for 30 small updates, taking **152 ms** against **409 ms**
for compilation. With larger updates it kept compilation and took 411 ms
against 391 ms for cuts. These measurements include setup and verification.
Local calibration costs are separate.

The [benchmark guide](../benchmark_validation/README.md)
compares the current results with the earlier individual SOCP and 0.2.0
SDP studies. To reproduce the mixed comparison, run the following command
with a fresh output directory.

```bash
uv run python benchmarks/mixed_workloads.py --compare-batching --output tmp/benchmarks/batched-mixed
```

## Upgrading from 0.2.0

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
the master is unbounded. See [verified solves](solves.md#recovering-an-unbounded-master).
