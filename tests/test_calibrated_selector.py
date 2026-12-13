"""The calibrated callback only changes planning for supported workloads."""

from dataclasses import asdict, replace
import json
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    CalibratedSelector,
    CertificateLabel,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyContext,
    WorkloadEstimate,
)


def quadratic(d=12):
    # The quadratic atom represents |x| <= 1 independently of d.
    return QuadraticEllipsoidAtom(
        "q",
        np.eye(d),
        1.0,
        np.zeros((d, d)),
        np.eye(d, 1),
        np.zeros(d),
        [0],
        0,
        [0],
        1,
        formulation="sdp",
    )


CONTEXT = StrategyContext(
    12, None, 3, solver="CLARABEL", robust_tolerance=1e-5, decision_dimension=6
)


def test_estimated_costs_include_first_call_once_and_preserve_score_diagnostics():
    selector = CalibratedSelector()
    desc = quadratic().describe()
    decision = selector(desc, CONTEXT)
    estimate = decision.workload_estimate
    assert isinstance(estimate, WorkloadEstimate)
    assert (
        estimate.compiled_seconds
        == estimate.compiled_first + 2 * estimate.compiled_later
    )
    assert estimate.oracle_seconds == estimate.oracle_first + 2 * estimate.oracle_later
    assert 0 < 1.5 * estimate.oracle_seconds < estimate.compiled_seconds
    assert decision.strategy is Strategy.ORACLE
    assert decision.cone_score == desc.cost.cone_score
    assert decision.oracle_score == desc.oracle_cost.score
    assert "CLARABEL" in decision.reason and "3 solves" in decision.reason
    json.dumps(asdict(decision), allow_nan=False)
    # The policy uses the requested solve tolerance, independent of the
    # diagnostic score's assumed tolerance and call count.
    changed = replace(
        desc, oracle_cost=replace(desc.oracle_cost, tolerance=1e-10, calls_estimate=1)
    )
    assert selector(changed, CONTEXT).workload_estimate == estimate


def test_horizon_tolerance_and_activity_change_the_plan():
    selector = CalibratedSelector()
    desc = quadratic().describe()
    assert selector(desc, CONTEXT).strategy is Strategy.ORACLE
    for changes in (
        dict(expected_resolves=50),
        dict(robust_tolerance=1e-6),
        dict(screened_active_fraction=0.5),
    ):
        decision = selector(desc, replace(CONTEXT, **changes))
        assert decision.workload_estimate is not None
        assert decision.strategy is Strategy.COMPILE
    assert (
        CalibratedSelector(minimum_speedup=2)(desc, CONTEXT).strategy
        is Strategy.COMPILE
    )


@pytest.mark.parametrize("threshold", [0.99, -1, True, np.nan, np.inf])
def test_speedup_requires_a_finite_factor_at_least_one(threshold):
    with pytest.raises(ValueError, match="minimum_speedup"):
        CalibratedSelector(minimum_speedup=threshold)


@pytest.mark.parametrize(
    "changes",
    [
        dict(solver=None),
        dict(solver="SCS"),
        dict(robust_tolerance=1e-7),
        dict(expected_resolves=1),
        dict(expected_resolves=51),
        dict(atom_count=17),
        dict(decision_dimension=None),
        dict(decision_dimension=9),
        dict(screened_active_fraction=0.1),
    ],
)
def test_unmeasured_context_uses_original_scores(changes):
    desc = quadratic().describe()
    decision = CalibratedSelector()(desc, replace(CONTEXT, **changes))
    assert decision.workload_estimate is None
    assert decision.strategy is Strategy.COMPILE
    assert "outside calibration" in decision.reason
    # The fallback can itself prefer an oracle.
    cheap = replace(
        desc, oracle_cost=replace(desc.oracle_cost, calls_estimate=1, exponent=1)
    )
    assert (
        CalibratedSelector()(cheap, replace(CONTEXT, **changes)).strategy
        is Strategy.ORACLE
    )


def test_unknown_or_modified_templates_do_not_borrow_quadratic_measurements():
    desc = quadratic().describe()
    spectral = replace(quadratic(), formulation="auto").describe()
    assert CalibratedSelector().estimate(spectral, CONTEXT) is not None
    assert CalibratedSelector().estimate(
        spectral, CONTEXT
    ) != CalibratedSelector().estimate(desc, CONTEXT)
    for other in (
        replace(desc, cost=spectral.cost),
        replace(spectral, cost=desc.cost),
        replace(spectral, cost=replace(spectral.cost, linear_equalities=0)),
        quadratic(25).describe(),
        quadratic(3).describe(),
        EllipsoidSupportAtom("s", [[1]], 1, [[1]], [0], [0], 1).describe(),
        replace(desc, oracle_cost=None),
        replace(desc, certificate=replace(desc.certificate, template="custom")),
        replace(
            desc, certificate=replace(desc.certificate, certified_model="modified")
        ),
        replace(
            desc,
            certificate=replace(
                desc.certificate, label=CertificateLabel.UPPER_ENVELOPE
            ),
        ),
    ):
        assert CalibratedSelector()(other, CONTEXT).workload_estimate is None


@pytest.mark.parametrize("screened", [False, True])
def test_opt_in_changes_emission_and_still_verifies_each_solve(screened):
    x = cp.Variable(1)
    target = cp.Parameter(value=2.0)
    atom = quadratic(24)
    args = dict(
        objective=cp.sum_squares(x - target),
        x=x,
        atoms=[atom],
        solver="CLARABEL",
        robust_tolerance=1e-6,
    )
    method = "compile_screened_problem" if screened else "compile_problem"
    default = getattr(ResidualCompiler(expected_resolves=3), method)(**args)
    assert default.is_fully_compiled
    compiler = ResidualCompiler(
        strategy_selector=CalibratedSelector(), expected_resolves=3
    )
    with patch.object(
        atom, "compile", side_effect=AssertionError("unexpected emission")
    ):
        model = getattr(compiler, method)(**args)
    assert not model.is_fully_compiled and model.oracle_atoms == [atom]
    decision = model.decisions[0]
    assert decision.workload_estimate == CalibratedSelector().estimate(
        atom.describe(),
        StrategyContext(1, 1.0 if screened else None, 3, "CLARABEL", 1e-6, 1),
    )
    assert decision.reason in model.certificates[0].diagnostics
    for value in (2, -2, 2):
        target.value = value
        assert model.solve(solver="CLARABEL", robust_tolerance=1e-6) == pytest.approx(
            1, abs=1e-5
        )
        assert model.solve_report.robust_feasible
        assert model.solve_report.max_residual <= 1e-6
    with patch.object(atom, "oracle", side_effect=ValueError("verification failed")):
        with pytest.raises(RobustSolveError):
            model.solve(solver="CLARABEL")
    assert not model.solve_report.robust_feasible


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_cone_score=1),
        dict(acceptable_labels=()),
        dict(acceptable_models=("modified",)),
    ],
)
def test_hard_restrictions_take_precedence_over_the_selector(kwargs):
    x = cp.Variable(1)
    model = ResidualCompiler(
        strategy_selector=CalibratedSelector(), expected_resolves=4, **kwargs
    ).compile_problem(x=x, objective=-x[0], atoms=[quadratic(8)], solver="CLARABEL")
    assert model.decisions[0].workload_estimate is None
    with pytest.raises(RobustSolveError) as err:
        model.solve(solver="CLARABEL")
    assert err.value.report.status == "master_unbounded"
    assert err.value.report.recovered_atoms == ()


def test_calibrated_deferral_can_recover_an_unbounded_master():
    x = cp.Variable(1)
    model = ResidualCompiler(
        strategy_selector=CalibratedSelector(), expected_resolves=4
    ).compile_screened_problem(
        x=x, objective=-x[0], atoms=[quadratic(12)], solver="CLARABEL"
    )
    assert model.screening_status == cp.UNBOUNDED
    assert model.decisions[0].strategy is Strategy.ORACLE
    initial = model.decisions[0].workload_estimate
    assert initial is not None
    assert model.solve(solver="CLARABEL") == pytest.approx(-1, abs=1e-5)
    assert model.solve_report.recovered_atoms == ("q",)
    assert model.exact_certificates and model.solve_report.robust_feasible
    assert model.decisions[0].workload_estimate == initial
