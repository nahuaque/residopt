"""Replan production as the worst-case machine load moves between products."""

import cvxpy as cp
import numpy as np

from residopt import BudgetedLinearAtom, BudgetPromotionPolicy, ResidualCompiler


def main():
    x = cp.Variable(2, nonneg=True)
    margin = cp.Parameter(2)
    # One product can double its machine time. The robust capacity is
    # x[0] + x[1] + max(x[0], x[1]) <= 4.
    machine = BudgetedLinearAtom("machine", [1, 1], [1, 1], budget=1, rhs=4)
    compiler = ResidualCompiler(budget_promotion=BudgetPromotionPolicy())
    model = compiler.compile_problem(
        x=x,
        objective=margin @ x,
        minimize=False,
        base_constraints=[cp.sum(x) <= 4],  # Bound the initial nominal master.
        atoms=[machine],
    )
    # First add a cut for product 0. When product 1 takes over, replace
    # that cut with the exact LP. The third solve reuses the expanded LP.
    for step, prices in enumerate(([2, -1], [-1, 2], [1, 1])):
        margin.value = prices
        value = model.solve(backend="persistent_highs", robust_tolerance=1e-6)
        report = model.solve_report
        assert report.robust_feasible and len(report.checks) == 1
        assert np.isclose(value, (4, 4, 8 / 3)[step], atol=1e-6, rtol=0)
        assert report.cuts_added == report.cut_pool_size == int(step == 0)
        assert report.promoted_atoms == (("machine",) if step == 1 else ())
        assert report.cuts_retired == int(step == 1)
        assert report.highs.builds == int(step < 2)
        assert model.exact_certificates == (step > 0)
        print(
            f"Margin {value:.2f}, cuts in master {report.cut_pool_size}, "
            f"promotions {report.promoted_atoms}, LP builds {report.highs.builds}"
        )


if __name__ == "__main__":
    main()
