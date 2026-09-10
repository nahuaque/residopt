"""Run the robust conic regression trace from Section 7 of the paper."""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from residopt import EllipsoidSupportAtom, ResidualCompiler


def build_instance(
    seed: int = 7,
) -> tuple[cp.Variable, cp.Expression, list[object], list[object]]:
    rng = np.random.default_rng(seed)
    n = 10
    p = 3
    m = 4
    d = 3

    A = rng.normal(size=(n, p))
    truth = np.array([0.7, -0.25, 0.4])
    y = A @ truth + 0.05 * rng.normal(size=n)

    x = cp.Variable(p, name="x")
    tau = cp.Variable(nonneg=True, name="tau")
    radius = cp.Variable(nonneg=True, name="radius")
    eta = 0.08

    base_constraints = [
        cp.norm(A @ x - y, 2) <= tau,
        cp.norm(x, 2) <= radius,
    ]
    objective = tau + eta * radius

    atoms: list[object] = []
    for i in range(m):
        scales = 1.0 + rng.random(d)
        C = np.diag(scales)
        S = 0.18 * rng.normal(size=(d, p))
        s0 = 0.03 * rng.normal(size=d)
        g = 0.05 * rng.normal(size=p)
        h = 0.55 + 0.1 * rng.random()
        atoms.append(
            EllipsoidSupportAtom(
                atom_id=f"ellipsoid_{i}",
                C=C,
                rho=0.4,
                S=S,
                s0=s0,
                g=g,
                h=h,
            )
        )

    return x, objective, atoms, base_constraints


def main() -> None:
    x, objective, atoms, base_constraints = build_instance()
    compiler = ResidualCompiler()
    compiled = compiler.compile_problem(
        objective=objective,
        x=x,
        atoms=atoms,
        base_constraints=base_constraints,
    )
    solver = "CLARABEL" if "CLARABEL" in cp.installed_solvers() else None
    value = compiled.solve(solver=solver)

    print(f"status: {compiled.problem.status}")
    print(f"objective: {value:.6f}")
    print(f"x: {np.round(x.value, 6).tolist()}")
    print(f"fully_compiled: {compiled.is_fully_compiled}")
    for certificate in compiled.certificates:
        print(
            f"{certificate.atom_id}: {certificate.label.value} "
            f"{certificate.output} via {certificate.template}"
        )


if __name__ == "__main__":
    main()
