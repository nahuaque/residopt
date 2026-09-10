"""Solve a screened hybrid with SOCP, LP, and quadratic oracle atoms."""

import cvxpy as cp

from residopt import (
    BudgetSupportAtom,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
)


def main() -> None:
    x = cp.Variable(2, name="x")
    atoms = [
        EllipsoidSupportAtom(
            "first", [[1.0]], 1.0, [[1.0, 0.0]], [0.0], [0.0, 0.0], 1.0
        ),
        BudgetSupportAtom("second", 1.0, [[0.0, 1.0]], [0.0], [0.0, 0.0], 0.5),
        QuadraticEllipsoidAtom(
            "joint",
            [[2.0]],
            1.0,
            [[2.0]],
            [[1.0, 1.0]],
            [0.0],
            [0.0, 0.0],
            0.0,
            [0.0, 0.0],
            0.85,
        ),
    ]
    model = ResidualCompiler(max_cone_score=5).compile_screened_problem(
        objective=cp.sum_squares(x - 2), x=x, atoms=atoms, solver="CLARABEL"
    )
    value = model.solve(solver="CLARABEL")
    print(f"objective: {value:.6f}")
    print(f"x: {x.value.round(6).tolist()}")
    print(f"robust status: {model.solve_report.status}")
    print(f"maximum residual upper bound: {model.solve_report.max_residual:.3g}")
    print(f"oracle cuts added: {model.solve_report.cuts_added}")
    for certificate in model.certificates:
        print(f"{certificate.atom_id}: {certificate.strategy.value}")


if __name__ == "__main__":
    main()
