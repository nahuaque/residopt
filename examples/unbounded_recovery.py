"""Recover an unbounded nominal problem and master using an exact counterpart."""

import cvxpy as cp

from residopt import QuadraticEllipsoidAtom, ResidualCompiler


def main() -> None:
    x = cp.Variable(1, name="x")
    # b**2 + x*b <= .75 for |2*b| <= 1 gives the robust bound |x| <= 1.
    atom = QuadraticEllipsoidAtom(
        "bound",
        [[2.0]],
        1.0,
        [[2.0]],
        [[1.0]],
        [0.0],
        [0.0],
        0.0,
        [0.0],
        0.75,
        oracle_calls_estimate=1,
    )
    # This cost estimate initially prefers an oracle. The nominal maximization
    # has no finite solution, so there is no nominal activity estimate.
    model = ResidualCompiler().compile_screened_problem(
        objective=x[0],
        x=x,
        atoms=[atom],
        minimize=False,
        solver="CLARABEL",
    )
    print(f"nominal status: {model.screening_status}")
    print(f"initial strategy: {model.decisions[0].strategy.value}")
    value = model.solve(solver="CLARABEL")
    print(f"objective: {value:.6f}")
    print(f"robust status: {model.solve_report.status}")
    print(f"recovered atoms: {model.solve_report.recovered_atoms}")
    print(f"solve attempts: {model.solve_report.rounds}")


if __name__ == "__main__":
    main()
