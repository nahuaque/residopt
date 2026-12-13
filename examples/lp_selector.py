"""Use the LP selector for short and wide rows in the same production model."""

import cvxpy as cp
import numpy as np

from residopt import BudgetedLinearAtom, LPStrategySelector, ResidualCompiler


def main():
    x = cp.Variable(3, nonneg=True)
    prices = [[1, 2, -1], [1, -1, 2], [1, 1, 1]]
    margin = cp.Parameter(3, value=prices[0])
    rows = [
        BudgetedLinearAtom("packing", [1, 0, 0], [1, 0, 0], budget=1, rhs=4),
        BudgetedLinearAtom("machine", [0, 1, 1], [0, 1, 1], budget=1, rhs=4),
    ]
    # Scale the limits down for this tiny LP. Packing needs two auxiliaries,
    # the machine needs three. Both are violated at the nominal optimum.
    compiler = ResidualCompiler(
        strategy_selector=LPStrategySelector(full_limit=2, active_limit=2),
        expected_resolves=len(prices),
    )
    model = compiler.compile_problem(
        x=x,
        objective=margin @ x,
        minimize=False,
        atoms=rows,
        base_constraints=[x[0] <= 4, x[1] + x[2] <= 4],
        solver="HIGHS",
        robust_tolerance=1e-6,
    )
    selection = model.lp_selection
    print(f"Plan {selection.plan}. {selection.reason}")
    assert selection.plan == "adaptive" and selection.active_auxiliary_variables == 5
    assert selection.compiled_auxiliary_variables == 2
    assert [a.atom_id for a in model.oracle_atoms] == ["machine"]
    for step, price in enumerate(prices):
        margin.value = price
        value = model.solve(backend="persistent_highs", robust_tolerance=1e-6)
        report = model.solve_report
        assert report.robust_feasible and len(report.checks) == 2
        assert np.isclose(value, (6, 6, 2 + 8 / 3)[step], atol=1e-6, rtol=0)
        assert report.promoted_atoms == (("machine",) if step == 1 else ())
        assert report.highs.builds == int(step < 2)
        print(
            f"Margin {value:.2f}, cuts {report.cut_pool_size}, promoted {report.promoted_atoms}"
        )
    assert model.exact_certificates and model.lp_selection is selection


if __name__ == "__main__":
    main()
