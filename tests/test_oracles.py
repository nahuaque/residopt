"""Independent analytical and conic checks for the numerical oracles."""

import cvxpy as cp
import numpy as np
import pytest

from residopt import BudgetSupportAtom, EllipsoidSupportAtom, QuadraticEllipsoidAtom


def quadratic(H, s, C=None):
    d = len(s)
    return QuadraticEllipsoidAtom(
        "q",
        np.eye(d) if C is None else C,
        1.0,
        np.asarray(H),
        np.zeros((d, 1)),
        np.asarray(s),
        np.zeros(1),
        0.0,
        np.ones(1),
        0.0,
    )


@pytest.mark.parametrize(
    "H,s,expected",
    [
        (-np.eye(2), [0.0, 0.0], 0.0),
        (-np.eye(2), [0.2, -0.1], 0.025),
        (np.diag([0.0, -2.0]), [0.0, 0.3], 0.0225),
        (np.diag([2.0, -2.0]), [0.0, 0.5], 1.03125),
        (np.diag([2.0, 2.0, -1.0]), [0.0, 0.0, 0.6], 1.06),
        (np.zeros((2, 2)), [3.0, 4.0], 5.0),
        (np.zeros((2, 2)), [0.0, 0.0], 0.0),
    ],
)
def test_quadratic_oracle_analytical_cases(H, s, expected):
    atom = quadratic(H, s)
    result = atom.oracle([0.0], tolerance=1e-8)
    assert result.residual == pytest.approx(expected, abs=1e-8)
    assert result.upper_bound >= expected - 1e-12
    assert result.upper_bound - result.residual <= 1e-8
    assert np.linalg.norm(result.point) <= 1 + 1e-12
    assert result.residual == pytest.approx(
        0.5 * result.point @ H @ result.point + np.asarray(s) @ result.point
    )


@pytest.mark.parametrize("seed", range(12))
def test_general_quadratic_oracle_matches_independent_sdp(seed):
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(3, 3)) + 3 * np.eye(3)
    raw = rng.normal(size=(3, 3))
    H = raw + raw.T
    s = rng.normal(size=3)
    atom = quadratic(H, s, C)
    result = atom.oracle([0.0], tolerance=1e-8)
    t = cp.Variable(1)
    problem = cp.Problem(cp.Minimize(t[0]), atom.compile(t).constraints)
    expected = problem.solve(
        solver="CLARABEL", tol_gap_abs=1e-9, tol_feas=1e-9, tol_gap_rel=1e-9
    )
    assert problem.status == cp.OPTIMAL
    assert result.residual == pytest.approx(expected, abs=2e-7)
    assert result.upper_bound >= expected - 2e-7
    assert np.linalg.norm(C @ result.point) <= 1 + 1e-12


def test_nonidentity_ellipsoid_and_affine_offsets():
    atom = QuadraticEllipsoidAtom(
        "q", [[2.0]], 1.0, [[1.0]], [[0.0]], [0.0], [2.0], 0.3, [1.0], 0.1
    )
    result = atom.oracle([0.4])
    assert result.residual == pytest.approx(0.125 + 0.4 + 0.3 - 0.1)
    assert abs(result.point[0]) == pytest.approx(0.5)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.5, 3.0, 5.0])
def test_budget_oracle_matches_primal_lp(gamma):
    slopes = np.array([2.0, 1.0, -3.0])
    atom = BudgetSupportAtom("b", gamma, np.zeros((3, 1)), slopes, [0.0], 0.0)
    result = atom.oracle([0.0])
    u = cp.Variable(3)
    problem = cp.Problem(cp.Maximize(slopes @ u), [u >= 0, u <= 1, cp.sum(u) <= gamma])
    expected = problem.solve(solver="CLARABEL")
    assert result.upper_bound == pytest.approx(expected, abs=1e-7)
    assert result.point.sum() <= gamma + 1e-12
    assert np.all((result.point >= 0) & (result.point <= 1))


def test_ellipsoid_oracle_point_attains_support():
    C = np.array([[2.0, 0.5], [0.0, 1.0]])
    atom = EllipsoidSupportAtom("e", C, 1.3, np.eye(2), [0.2, -0.4], [0.1, 0.3], 0.2)
    x = np.array([0.3, -0.7])
    result = atom.oracle(x)
    assert np.linalg.norm(C @ result.point) == pytest.approx(1.3)
    assert result.residual == pytest.approx(
        (atom.S @ x + atom.s0) @ result.point - atom.g @ x - atom.h
    )
