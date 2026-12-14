# residopt

Residopt is a research compiler for robust optimization in CVXPY. You
specify a constraint that must hold for every scenario in an uncertainty
set. For each constraint, Residopt chooses whether to compile a solver-ready
formulation up front or ask an oracle to find violating scenarios and add
cuts as needed. A single model can use both approaches.

A **certificate** records what a proposed rewrite guarantees.
`model.solve()` checks the solution against every original constraint
at the requested numerical tolerance, including constraints enforced
through cuts.

## Installation and first solve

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

## Guides

| Task | Guide |
| --- | --- |
| Check feasibility, interpret certificates, or manage cuts across solves | [Verified solves](https://github.com/nahuaque/residopt/blob/main/docs/guides/solves.md) |
| Choose a conic formulation for quadratic uncertainty or calibrate repeated solves | [Quadratic ellipsoids](https://github.com/nahuaque/residopt/blob/main/docs/guides/ellipsoids.md) |
| Model sparse budgeted constraints and reuse HiGHS | [Robust linear programs](https://github.com/nahuaque/residopt/blob/main/docs/guides/linear-programs.md) |
| Replace cuts with exact LP constraints during repeated solves | [Adaptive promotion](https://github.com/nahuaque/residopt/blob/main/docs/guides/promotion.md) |
| Measure solver time and reproduce comparisons | [Running benchmarks](https://github.com/nahuaque/residopt/blob/main/docs/guides/benchmarks.md) · [Results](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/README.md) |

**Version 0.3.0** supports linear constraints with ellipsoidal or budgeted
uncertainty and quadratic constraints over ellipsoids. For sparse budget rows,
persistent HiGHS, LP strategy selection and promotion, use the development
version on `main`. See [upgrading from 0.2.0](https://github.com/nahuaque/residopt/blob/main/docs/guides/ellipsoids.md#upgrading-from-020)
and the [changelog](https://github.com/nahuaque/residopt/blob/main/CHANGELOG.md).

From a [source checkout](https://github.com/nahuaque/residopt), run a
[mixed model](https://github.com/nahuaque/residopt/blob/main/examples/robust_hybrid.py)
with `uv run python examples/robust_hybrid.py`. More
[examples](https://github.com/nahuaque/residopt/tree/main/examples) cover
regression, production planning and repeated solves. Run the tests with
`uv run pytest`.

## Research

[The formulation as an online decision](https://github.com/nahuaque/residopt/blob/main/docs/AdaptiveFormulations.md)
explores when it pays to change how a constraint is enforced as the solver
learns from earlier solutions. The [robust LP assessment](https://github.com/nahuaque/residopt/blob/main/docs/benchmark_validation/budget/research.md)
summarizes the evidence and open questions.

[Archived paper (PDF)](https://zenodo.org/records/21197063/files/ResidualCompilation.pdf?download=1)
· [Updated manuscript](https://github.com/nahuaque/residopt/blob/main/docs/ResidualCompilation.tex)
· [Related work](https://github.com/nahuaque/residopt/blob/main/docs/PriorArtSweep.md)

## License

The code and project support files use the MIT License. The paper and
its rendered versions use CC BY 4.0. See the [license notice](https://github.com/nahuaque/residopt/blob/main/LICENSE).
