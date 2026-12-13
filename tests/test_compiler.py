import json
from dataclasses import asdict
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
    Strategy,
    StrategyDecision,
)


def bound(kind="ellipsoid"):
    if kind == "budget":
        return BudgetSupportAtom("bound", 1.0, [[1.0]], [0.0], [0.0], 1.0)
    if kind == "quadratic":
        return QuadraticEllipsoidAtom(
            "bound", [[2.0]], 1.0, [[2.0]], [[1.0]], [0.0], [0.0], 0.0, [0.0], 0.75
        )
    return EllipsoidSupportAtom("bound", [[1.0]], 1.0, [[1.0]], [0.0], [0.0], 1.0)


def model_for(atom, *, cap=0):
    x = cp.Variable(1, name="x")
    return ResidualCompiler(max_cone_score=cap).compile_problem(
        objective=cp.sum_squares(x - 2), x=x, atoms=[atom]
    )


@pytest.mark.parametrize("kind", ["ellipsoid", "budget", "quadratic"])
@pytest.mark.parametrize("cap", [None, 0])
def test_solve_verifies_all_atom_families(kind, cap):
    atom = bound(kind)
    model = model_for(atom, cap=cap)
    value = model.solve(solver="CLARABEL")
    assert value == pytest.approx(1.0, abs=3e-5)
    assert model.x.value[0] == pytest.approx(1.0, abs=2e-5)
    assert model.solve_report.robust_feasible
    assert model.solve_report.max_residual <= 1e-5
    assert model.exact_certificates == (cap is None)
    if cap == 0:
        assert model.solve_report.cuts_added >= 1


def test_explicit_master_solve_remains_unverified():
    model = model_for(bound())
    assert model.solve_master(solver="CLARABEL") == pytest.approx(0.0)
    assert model.x.value[0] == pytest.approx(2.0)
    assert model.solve_report is None
    assert not model.exact_certificates
    model.solve(solver="CLARABEL")
    assert model.solve_report.robust_feasible
    model.solve_master(solver="CLARABEL")
    assert model.solve_report is None


def test_screened_inactive_atom_is_rechecked_after_active_atom_moves_solution():
    x = cp.Variable(2)
    active = EllipsoidSupportAtom(
        "active", [[1.0]], 1.0, [[0.0, 0.0]], [2.0], [1.0, 1.0], 0.0
    )
    inactive = BudgetSupportAtom("inactive", 1.0, [[1.0, 0.0]], [0.0], [0.0, 0.0], 0.25)
    model = ResidualCompiler().compile_screened_problem(
        objective=cp.sum_squares(x), x=x, atoms=[active, inactive], solver="CLARABEL"
    )
    assert model.screened_active_count == 1
    assert len(model.oracle_atoms) == 1
    model.solve(solver="CLARABEL")
    np.testing.assert_allclose(x.value, [0.25, 1.75], atol=2e-5)
    assert model.solve_report.robust_feasible
    assert model.solve_report.cuts_added >= 1


def test_quadratic_atoms_can_be_screened():
    atom = bound("quadratic")
    x = cp.Variable(1)
    model = ResidualCompiler().compile_screened_problem(
        objective=cp.sum_squares(x - 2), x=x, atoms=[atom], solver="CLARABEL"
    )
    assert model.screened_violated_count == 1
    model.solve(solver="CLARABEL")
    assert model.solve_report.robust_feasible


def test_iteration_limit_never_returns_an_unverified_optimum():
    model = model_for(bound())
    with pytest.raises(RobustSolveError, match="max_rounds") as error:
        model.solve(solver="CLARABEL", max_rounds=1)
    assert error.value.report.status == "iteration_limit"
    assert not model.solve_report.robust_feasible
    assert model.problem.status == cp.OPTIMAL


@pytest.mark.parametrize("failure", ["unbounded", "infeasible"])
def test_bad_master_status_is_not_robust_success(failure):
    x = cp.Variable(1)
    base = [] if failure == "unbounded" else [x >= 1, x <= 0]
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        objective=-x[0], x=x, atoms=[bound()], base_constraints=base
    )
    with pytest.raises(RobustSolveError):
        model.solve(solver="CLARABEL")
    assert model.solve_report.status == "master_" + failure
    assert not model.solve_report.robust_feasible


def test_upper_bound_is_required_for_verification():
    atom = bound()
    model = model_for(atom)
    with patch.object(atom, "oracle", return_value=OracleResult(0.0, 1.0, np.zeros(1))):
        with pytest.raises(RobustSolveError, match="could not be verified"):
            model.solve(solver="CLARABEL")
    assert not model.solve_report.robust_feasible


def test_compiled_atoms_are_independently_verified():
    atom = bound()
    model = model_for(atom, cap=None)
    with patch.object(atom, "oracle", return_value=OracleResult(1.0, 1.0, np.zeros(1))):
        with pytest.raises(RobustSolveError):
            model.solve(solver="CLARABEL")
    assert model.exact_certificates
    assert not model.solve_report.robust_feasible


def test_repeated_parameter_solves_recheck_feasibility():
    x = cp.Variable(1)
    target = cp.Parameter(value=2.0)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        objective=cp.sum_squares(x - target), x=x, atoms=[bound()]
    )
    model.solve(solver="CLARABEL")
    first = model.solve_report
    target.value = -2.0
    model.solve(solver="CLARABEL")
    assert x.value[0] == pytest.approx(-1.0, abs=1e-5)
    assert model.solve_report.robust_feasible
    assert model.solve_report is not first
    assert model.solve_report.cuts_added > 0


def test_planning_does_not_compile_oracle_atoms():
    atom = bound()
    with patch.object(
        atom,
        "compile",
        side_effect=AssertionError("must not construct conic constraints"),
    ):
        model = model_for(atom)
        model.solve(solver="CLARABEL")
    assert model.solve_report.robust_feasible


def test_custom_policy_receives_screening_and_workload_context():
    contexts = []

    def selector(description, context):
        contexts.append(context)
        return StrategyDecision(
            Strategy.ORACLE,
            "custom policy",
            description.cost.cone_score,
            description.oracle_cost.score,
        )

    x = cp.Variable(1)
    model = ResidualCompiler(
        strategy_selector=selector, expected_resolves=20
    ).compile_screened_problem(
        objective=cp.sum_squares(x - 2), x=x, atoms=[bound()], solver="CLARABEL"
    )
    assert contexts[0].atom_count == 1
    assert contexts[0].screened_active_fraction == 1.0
    assert contexts[0].expected_resolves == 20
    assert model.decisions[0].reason == "custom policy"
    model.solve(solver="CLARABEL")
    assert model.solve_report.robust_feasible


def test_solver_error_clears_previous_verification():
    model = model_for(bound())
    model.solve(solver="CLARABEL")
    with pytest.raises(RobustSolveError):
        model.solve(solver="NOT_A_SOLVER")
    assert model.solve_report.status == "solver_error"
    assert model.solve_report.master_status is None
    assert not model.solve_report.robust_feasible


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf, None])
def test_invalid_objective_preserves_json_failure_report(invalid):
    model = model_for(bound())
    model.solve(solver="CLARABEL")
    with patch.object(model.problem, "solve", return_value=invalid):
        with pytest.raises(RobustSolveError) as error:
            model.solve(solver="CLARABEL")
    assert error.value.report.status == "invalid_solution"
    assert error.value.report.objective is None
    json.dumps(asdict(error.value.report), allow_nan=False)


@pytest.mark.parametrize("screened", [True, False])
@pytest.mark.parametrize("preset", [None, 2.0])
def test_feasibility_only_master_gets_a_fresh_decision_and_adds_cuts(screened, preset):
    x = cp.Variable(1)
    if preset is not None:
        x.value = np.array([preset])
    # |x - 2| <= 1 excludes the solver's unconstrained starting point.
    atom = EllipsoidSupportAtom("interval", [[1]], 1, [[1]], [-2], [0], 1)
    compiler = ResidualCompiler(max_cone_score=0)
    if screened:
        model = compiler.compile_screened_problem(
            objective=0, x=x, atoms=[atom], solver="CLARABEL"
        )
        assert model.screened_atoms == []
        assert model.compilation_timing.screening_oracle_seconds == 0
    else:
        model = compiler.compile_problem(objective=0, x=x, atoms=[atom])
    assert model.solve(solver="CLARABEL") == 0
    assert model.solve_report.cuts_added > 0
    assert 1 - 1e-5 <= x.value[0] <= 3 + 1e-5


def test_master_omitting_decision_preserves_domain_and_unrelated_objective():
    x = cp.Variable(1, bounds=[2, 4])
    y = cp.Variable()
    model = ResidualCompiler(max_cone_score=0).compile_screened_problem(
        x=x, objective=y, base_constraints=[y >= 7], atoms=[], solver="CLARABEL"
    )
    assert model.solve(solver="CLARABEL") == pytest.approx(7)
    assert 2 <= x.value[0] <= 4


def test_inaccurate_base_constraint_violation_cannot_be_verified():
    x = cp.Variable(1)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        objective=cp.sum_squares(x), x=x, atoms=[bound()], base_constraints=[x >= 0]
    )
    model.solve_master(solver="CLARABEL")
    x.value = np.array([-0.5])
    with patch.object(model.problem, "solve", return_value=0.25):
        with pytest.raises(RobustSolveError, match="master constraint violation"):
            model.solve(solver="CLARABEL")
    assert not model.solve_report.robust_feasible


def test_untyped_nan_oracle_results_are_rejected():
    from types import SimpleNamespace

    atom = bound()
    model = model_for(atom)
    invalid = SimpleNamespace(residual=np.nan, upper_bound=np.nan, point=np.zeros(1))
    with patch.object(atom, "oracle", return_value=invalid):
        with pytest.raises(RobustSolveError, match="OracleResult"):
            model.solve(solver="CLARABEL")
    assert model.solve_report.status == "oracle_error"
