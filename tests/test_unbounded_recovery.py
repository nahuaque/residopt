"""Unbounded relaxations are recoverable without inventing decision bounds."""

from dataclasses import replace
from unittest.mock import patch

import cvxpy as cp
import pytest

from residopt import (
    BudgetSupportAtom,
    CertificateLabel,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)


def defer(description, context):
    return StrategyDecision(
        Strategy.ORACLE,
        "test cost policy",
        description.cost.cone_score,
        description.oracle_cost.score,
    )


def bound(kind="ellipsoid", atom_id="bound"):
    if kind == "budget":
        return BudgetSupportAtom(atom_id, 1.0, [[1.0]], [0.0], [0.0], 1.0)
    if kind == "quadratic":
        # b**2 + x*b <= .75 for |2*b| <= 1 is equivalent to |x| <= 1.
        return QuadraticEllipsoidAtom(
            atom_id, [[2.0]], 1.0, [[2.0]], [[1.0]], [0.0], [0.0], 0.0, [0.0], 0.75
        )
    return EllipsoidSupportAtom(atom_id, [[1.0]], 1.0, [[1.0]], [0.0], [0.0], 1.0)


def linear_model(atoms, *, minimize=False, cap=None, labels=None):
    x = cp.Variable(1, name="x")
    return ResidualCompiler(
        strategy_selector=defer,
        max_cone_score=cap,
        acceptable_labels=labels,
    ).compile_problem(
        objective=-x[0] if minimize else x[0],
        x=x,
        atoms=atoms,
        minimize=minimize,
    )


@pytest.mark.parametrize("kind", ["ellipsoid", "budget", "quadratic"])
@pytest.mark.parametrize("minimize", [False, True])
def test_unbounded_relaxation_recovers_for_every_family_and_objective_sense(
    kind, minimize
):
    atom = bound(kind)
    model = linear_model([atom], minimize=minimize)
    assert not model.is_fully_compiled
    with patch.object(atom, "oracle", wraps=atom.oracle) as oracle:
        value = model.solve(solver="CLARABEL", max_rounds=2)
    assert value == pytest.approx(-1.0 if minimize else 1.0, abs=1e-6)
    assert model.x.value[0] == pytest.approx(1.0, abs=1e-6)
    assert model.solve_report.robust_feasible
    assert model.solve_report.recovered_atoms == ("bound",)
    assert model.solve_report.rounds == 2
    assert model.solve_report.cuts_added == 0
    assert oracle.call_count == 1  # Recovery still ends with an independent check.
    assert model.is_fully_compiled and model.exact_certificates
    assert model.certificates[0].strategy is Strategy.COMPILE
    assert model.decisions[0].strategy is Strategy.COMPILE
    assert "unbounded master" in model.decisions[0].reason
    assert "test cost policy" in model.decisions[0].reason
    assert "test cost policy" in model.certificates[0].diagnostics


def test_real_unboundedness_is_reported_after_exact_recovery():
    x = cp.Variable(1)
    model = ResidualCompiler(strategy_selector=defer).compile_problem(
        objective=x[0],
        x=x,
        atoms=[bound("budget")],
    )  # x <= 1 does not bound minimization of x.
    with pytest.raises(RobustSolveError) as error:
        model.solve(solver="CLARABEL")
    assert error.value.report.status == "master_unbounded"
    assert error.value.report.recovered_atoms == ("bound",)
    assert error.value.report.rounds == 2
    assert not error.value.report.robust_feasible
    assert model.is_fully_compiled


def test_recovery_can_reveal_robust_infeasibility():
    lower = EllipsoidSupportAtom("lower", [[1.0]], 1.0, [[0.0]], [1.0], [1.0], -1.0)
    model = linear_model([bound(atom_id="upper"), lower])  # |x| <= 1 and x >= 2.
    with pytest.raises(RobustSolveError) as error:
        model.solve(solver="CLARABEL")
    assert error.value.report.status == "master_infeasible"
    assert error.value.report.recovered_atoms == ("upper", "lower")
    assert not error.value.report.robust_feasible


@pytest.mark.parametrize("setting", ["disabled", "cap", "labels"])
def test_explicit_restrictions_are_preserved(setting):
    atom = bound()
    model = linear_model(
        [atom],
        cap=0 if setting == "cap" else None,
        labels=[] if setting == "labels" else None,
    )
    with patch.object(
        atom, "compile", side_effect=AssertionError("compilation is prohibited")
    ):
        with pytest.raises(RobustSolveError) as error:
            model.solve(solver="CLARABEL", recover_unbounded=setting != "disabled")
    assert error.value.report.status == "master_unbounded"
    assert error.value.report.recovered_atoms == ()
    assert not model.is_fully_compiled


def test_recovery_never_compiles_an_upper_envelope():
    exact = bound(atom_id="exact")
    upper = EllipsoidSupportAtom("upper", [[1.0]], 1.0, [[0.0]], [0.0], [0.0], 10.0)
    description = upper.describe()
    description = replace(
        description,
        certificate=replace(
            description.certificate, label=CertificateLabel.UPPER_ENVELOPE
        ),
    )
    with (
        patch.object(upper, "describe", return_value=description),
        patch.object(
            upper,
            "compile",
            side_effect=AssertionError("must not recover with an envelope"),
        ),
    ):
        model = linear_model([exact, upper])
        model.solve(solver="CLARABEL")
    assert model.solve_report.recovered_atoms == ("exact",)
    assert model.solve_report.robust_feasible
    assert [atom.atom_id for atom in model.oracle_atoms] == ["upper"]


def test_recovery_never_compiles_an_exact_certificate_for_a_modified_model():
    atom = bound()
    description = atom.describe()
    description = replace(
        description,
        certificate=replace(description.certificate, certified_model="modified"),
    )
    with (
        patch.object(atom, "describe", return_value=description),
        patch.object(
            atom,
            "compile",
            side_effect=AssertionError("wrong model"),
        ),
    ):
        model = linear_model([atom])
        with pytest.raises(RobustSolveError):
            model.solve(solver="CLARABEL")
    assert model.solve_report.recovered_atoms == ()


def test_round_budget_prevents_unusable_recovery_and_allows_a_later_retry():
    atom = bound()
    model = linear_model([atom])
    with patch.object(atom, "compile", wraps=atom.compile) as compile_atom:
        with pytest.raises(RobustSolveError, match="no solve attempt") as error:
            model.solve(solver="CLARABEL", max_rounds=1)
        assert not compile_atom.called
    assert error.value.report.status == "iteration_limit"
    assert not model.is_fully_compiled
    model.solve(solver="CLARABEL", max_rounds=2)
    assert model.solve_report.robust_feasible


def test_recovery_is_atomic_if_a_later_atom_fails_to_compile():
    first, second = bound(atom_id="first"), bound(atom_id="second")
    model = linear_model([first, second])
    original_problem = model.problem
    with patch.object(second, "compile", side_effect=ValueError("failed counterpart")):
        with pytest.raises(RobustSolveError, match="failed counterpart") as error:
            model.solve(solver="CLARABEL")
    assert error.value.report.status == "recovery_error"
    assert model.problem is original_problem
    assert model.constraints == []
    assert list(model.variables) == ["x"]
    assert all(decision.strategy is Strategy.ORACLE for decision in model.decisions)
    assert [atom.atom_id for atom in model.oracle_atoms] == ["first", "second"]
    model.solve(solver="CLARABEL")
    assert model.solve_report.recovered_atoms == ("first", "second")


def test_recovery_rejects_a_changed_compilation_description():
    atom = bound()
    model = linear_model([atom])
    original_compile = atom.compile

    def changed(x):
        result = original_compile(x)
        result.cost = replace(result.cost, linear_equalities=99)
        return result

    with patch.object(atom, "compile", side_effect=changed):
        with pytest.raises(RobustSolveError, match="original description"):
            model.solve(solver="CLARABEL")
    assert not model.is_fully_compiled


def test_recovered_model_is_reused_without_recompilation():
    atom = bound()
    x = cp.Variable(1)
    direction = cp.Parameter(value=1.0)
    model = ResidualCompiler(strategy_selector=defer).compile_problem(
        objective=direction * x[0],
        x=x,
        atoms=[atom],
        minimize=False,
    )
    with patch.object(atom, "compile", wraps=atom.compile) as compile_atom:
        model.solve(solver="CLARABEL")
        first_report = model.solve_report
        direction.value = -1.0
        model.solve(solver="CLARABEL")
        assert compile_atom.call_count == 1
    assert first_report.recovered_atoms == ("bound",)
    assert model.solve_report.recovered_atoms == ()
    assert model.solve_report.rounds == 1
    assert x.value[0] == pytest.approx(-1.0, abs=1e-6)
    assert model.solve_report.robust_feasible


@pytest.mark.parametrize("use_policy", [False, True])
def test_unbounded_nominal_screen_plans_without_inventing_activity(use_policy):
    contexts = []

    def selector(description, context):
        contexts.append(context)
        return defer(description, context)

    x = cp.Variable(1)
    compiler = ResidualCompiler(strategy_selector=selector if use_policy else None)
    model = compiler.compile_screened_problem(
        objective=-x[0],
        x=x,
        atoms=[bound()],
        solver="CLARABEL",
    )
    assert model.screening_status == cp.UNBOUNDED
    assert model.screened_atoms == []
    if use_policy:
        assert contexts[0].screened_active_fraction is None
    assert "no activity estimate" in model.decisions[0].reason
    value = model.solve(solver="CLARABEL")
    assert value == pytest.approx(-1.0, abs=1e-6)
    assert model.solve_report.robust_feasible
    assert model.solve_report.recovered_atoms == (("bound",) if use_policy else ())


def test_infeasible_nominal_screen_still_fails():
    x = cp.Variable(1)
    with pytest.raises(RuntimeError, match="infeasible"):
        ResidualCompiler().compile_screened_problem(
            objective=x[0],
            x=x,
            atoms=[bound()],
            base_constraints=[x >= 1, x <= 0],
            solver="CLARABEL",
        )


def test_default_cost_policy_can_recover_without_a_custom_selector():
    x = cp.Variable(1)
    atom = replace(bound("quadratic"), oracle_calls_estimate=1)
    model = ResidualCompiler().compile_screened_problem(
        objective=x[0],
        x=x,
        atoms=[atom],
        minimize=False,
        solver="CLARABEL",
    )
    assert model.decisions[0].strategy is Strategy.ORACLE
    assert model.screening_status == cp.UNBOUNDED
    assert model.solve(solver="CLARABEL") == pytest.approx(1.0, abs=1e-6)
    assert model.solve_report.recovered_atoms == ("bound",)
    assert model.solve_report.robust_feasible


def test_solver_failure_after_recovery_keeps_the_audit_trail():
    model = linear_model([bound()])
    original_solve = cp.Problem.solve

    def unsupported_cone(problem, **kwargs):
        if problem.constraints:
            raise cp.error.SolverError("requested solver cannot handle the new cones")
        return original_solve(problem, **kwargs)

    with patch.object(cp.Problem, "solve", unsupported_cone):
        with pytest.raises(RobustSolveError, match="new cones") as error:
            model.solve(solver="CLARABEL")
    assert error.value.report.status == "solver_error"
    assert error.value.report.recovered_atoms == ("bound",)
    assert not error.value.report.robust_feasible
    # The valid exact counterpart can be reused with a supported solver.
    assert model.solve(solver="CLARABEL") == pytest.approx(1.0, abs=1e-6)
