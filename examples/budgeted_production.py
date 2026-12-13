"""Replan a product mix when margins change and a new resource becomes scarce."""

import cvxpy as cp
import numpy as np
from scipy import sparse

from residopt import BudgetedLinearAtom, ResidualCompiler


def main():
    # Rows are resources, columns are products. Up to one coefficient per
    # resource can take its full upward deviation, or several can share it.
    usage = sparse.csr_matrix([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    extra = sparse.csr_matrix([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
    capacity = np.array([6.0, 6.0, 4.0])
    rows = [
        BudgetedLinearAtom(name, usage[i], extra[i], budget=1, rhs=capacity[i])
        for i, name in enumerate(("machining", "assembly", "packing"))
    ]
    x = cp.Variable(3, nonneg=True)
    margin = cp.Parameter(3, value=[3.0, 3.0, -1.0])
    # Include nominal capacities in the screen to bound the nominal LP.
    model = ResidualCompiler().compile_screened_problem(
        x=x,
        objective=margin @ x,
        minimize=False,
        atoms=rows,
        base_constraints=[usage @ x <= capacity],
        solver="HIGHS",
    )
    assert model.budget_batches == (("machining", "assembly"),)
    for step, (price, expected) in enumerate([(-1.0, 9.0), (2.0, 13.0), (3.0, 15.0)]):
        margin.value = [3.0, 3.0, price]
        value = model.solve(backend="persistent_highs", robust_tolerance=1e-6)
        report = model.solve_report
        assert report.robust_feasible and len(report.checks) == 3
        assert np.isclose(value, expected, atol=1e-6, rtol=0)
        assert report.cuts_added == int(step == 1)
        assert report.cuts_retained == int(step == 2)
        assert report.highs.builds == int(step == 0)
        assert report.highs.reuses == report.rounds - report.highs.builds
        print(
            f"Margin {value:.2f}, quantities {x.value.tolist()}, new cuts {report.cuts_added}, "
            f"native LP reuses {report.highs.reuses}"
        )


if __name__ == "__main__":
    main()
