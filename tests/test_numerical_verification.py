from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    BudgetSupportAtom,
    EllipsoidSupportAtom,
    OracleResult,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    RobustSolveError,
)


def cancellation_case(quadratic):
    data = dict(
        atom_id="limit", C=[[3.0]], rho=1.0, S=[[1e16]], s0=[-9999999999999998.0], g=[0]
    )
    if quadratic:
        return QuadraticEllipsoidAtom(**data, H=[[-9]], r=[0], r0=0, h=0.215)
    return EllipsoidSupportAtom(**data, h=0.6)


def exact_residual(atom, x):
    # Evaluate the input floats as rationals, independently of BLAS rounding.
    slope = Fraction(10**16) * Fraction(float(x)) - (10**16 - 2)
    if isinstance(atom, QuadraticEllipsoidAtom):
        assert abs(slope) <= 3
        support = slope**2 / 18
    else:
        support = abs(slope) / 3
    return float(support - Fraction(atom.h))


@pytest.mark.parametrize("quadratic", [False, True])
@pytest.mark.parametrize("value", [1.0, np.nextafter(1.0, 0.0)])
def test_cancellation_preserves_scenario_and_upper_bound(quadratic, value):
    atom = cancellation_case(quadratic)
    expected = exact_residual(atom, value)
    result = atom.oracle([value])
    assert result.upper_bound >= expected - 1e-14
    assert result.residual == pytest.approx(expected, abs=1e-12)
    assert abs(3 * result.point[0]) <= 1 + 1e-14


@pytest.mark.parametrize("quadratic", [False, True])
def test_default_screen_cannot_certify_a_violating_decision(quadratic):
    atom = cancellation_case(quadratic)
    x = cp.Variable(1)
    model = ResidualCompiler().compile_screened_problem(
        objective=cp.sum_squares(x - 1), x=x, atoms=[atom], solver="CLARABEL"
    )
    assert model.screened_atoms[0].violated
    # The conic solver may return a different, feasible float or fail on
    # this ill-scaled model. Check the actual value if verification succeeds.
    try:
        model.solve(solver="CLARABEL")
    except RobustSolveError as exc:
        assert not exc.report.robust_feasible
    else:
        assert exact_residual(atom, x.value[0]) <= model.solve_report.robust_tolerance


def test_small_shape_cancellation_exceeds_default_tolerance():
    atom = EllipsoidSupportAtom(
        "a", [[1.1e-6]], 1, [[1e6]], [-999999.99999], [0], 9.09083
    )
    result = atom.oracle([1])
    assert result.upper_bound == pytest.approx((1e6 - 999999.99999) / 1.1e-6 - atom.h)
    assert result.residual > 1e-5


def test_cancellation_inside_dot_product_across_all_atom_families():
    data = dict(atom_id="a", S=[[1e16, 1, -1e16]], s0=[0], g=[0, 0, 0], h=0.5)
    for atom in (
        BudgetSupportAtom(**data, Gamma=1),
        EllipsoidSupportAtom(**data, C=[[1]], rho=1),
        QuadraticEllipsoidAtom(**data, C=[[1]], rho=1, H=[[0]], r=[0, 0, 0], r0=0),
    ):
        assert atom.oracle([1, 1, 1]).residual == pytest.approx(0.5)


@pytest.mark.parametrize("kind", ["ellipsoid", "budget"])
def test_large_limit_cannot_hide_a_unit_violation(kind):
    fields = dict(atom_id="a", S=[[1e16]], s0=[1], g=[0], h=1e16)
    if kind == "ellipsoid":
        atom = EllipsoidSupportAtom(**fields, C=[[1]], rho=1)
    else:
        atom = BudgetSupportAtom(**fields, Gamma=1)
    x = cp.Variable(1)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        x=x, objective=cp.sum_squares(x - 1), atoms=[atom]
    )
    with pytest.raises(RobustSolveError, match="rounding") as error:
        model.solve(solver="CLARABEL")
    assert not error.value.report.robust_feasible


def test_tiny_slope_and_large_radius_reject_impossible_constant_constraint():
    atom = EllipsoidSupportAtom("a", [[1]], 1e200, [[0]], [1e-200], [0], 0.5)
    result = atom.oracle([0])
    assert result.point[0] == pytest.approx(1e200)
    assert result.upper_bound == pytest.approx(0.5)
    x = cp.Variable(1)
    model = ResidualCompiler(max_cone_score=0).compile_screened_problem(
        objective=cp.sum_squares(x), x=x, atoms=[atom], solver="CLARABEL"
    )
    assert model.screened_atoms[0].violated
    with pytest.raises(RobustSolveError) as error:
        model.solve(solver="CLARABEL")
    assert not error.value.report.robust_feasible


@pytest.mark.parametrize("scale", [1e-200, 1, 1e200])
@pytest.mark.parametrize("quadratic", [False, True])
def test_scaling_shape_and_radius_preserves_oracle_and_conic_solution(scale, quadratic):
    data = dict(atom_id="a", C=[[2 * scale]], rho=scale, S=[[1]], s0=[0], g=[0])
    if quadratic:
        atom = QuadraticEllipsoidAtom(**data, H=[[2]], r=[0], r0=0, h=0.75)
    else:
        atom = EllipsoidSupportAtom(**data, h=0.5)
    assert atom.oracle([2]).residual == pytest.approx(0.5)
    x = cp.Variable(1)
    model = ResidualCompiler().compile_problem(
        x=x, objective=x[0], minimize=False, atoms=[atom]
    )
    assert model.solve(solver="CLARABEL") == pytest.approx(1.0, abs=1e-6)


def test_oracle_result_detaches_bounds_and_point_from_reused_buffers():
    residual, upper, point = np.array(1.0), np.array(2.0), np.array([3.0])
    result = OracleResult(residual, upper, point, np.int64(2))
    residual[...] = upper[...] = point[...] = np.nan
    assert result.residual == 1.0
    assert result.upper_bound == 2.0
    assert result.point[0] == 3.0
    with pytest.raises(ValueError):
        result.point.setflags(write=True)


def test_custom_oracle_reusing_a_buffer_cannot_change_a_past_report():
    atom = replace(cancellation_case(False), S=[[1]], s0=[0], h=1)
    x = cp.Variable(1)
    target = cp.Parameter(value=0.25)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        x=x, objective=cp.sum_squares(x - target), atoms=[atom]
    )
    scratch = np.array(0.0)

    def oracle(value, *, tolerance):
        scratch[...] = abs(value[0]) - 1
        return OracleResult(scratch, scratch, [1])

    with patch.object(atom, "oracle", side_effect=oracle):
        model.solve(solver="CLARABEL")
        first = model.solve_report
        target.value = 0.75
        model.solve(solver="CLARABEL")
    scratch[...] = np.nan
    assert first.max_residual == pytest.approx(-0.75)
    assert model.solve_report.max_residual == pytest.approx(-0.25)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf, -1.0])
def test_screen_and_solve_reject_corrupt_oracle_bounds(invalid):
    atom = replace(cancellation_case(False), S=[[1]], s0=[0])
    x = cp.Variable(1)
    args = dict(x=x, atoms=[atom], objective=cp.sum_squares(x))
    compiler = ResidualCompiler(max_cone_score=0)
    model = compiler.compile_problem(**args)
    result = OracleResult(0.0, 0.0, [0.0])
    # Simulate a custom implementation that bypasses dataclass validation.
    object.__setattr__(result, "upper_bound", invalid)
    with patch.object(atom, "oracle", return_value=result):
        with pytest.raises(ValueError, match="finite and ordered"):
            compiler.compile_screened_problem(**args, solver="CLARABEL")
        with pytest.raises(RobustSolveError) as error:
            model.solve(solver="CLARABEL")
        assert error.value.report.status == "oracle_error"
        assert not error.value.report.checks
