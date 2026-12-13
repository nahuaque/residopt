"""Carryover limits must preserve the permanent master and verification."""

from dataclasses import asdict
import json
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    CutPoolPolicy,
    EllipsoidSupportAtom,
    OracleResult,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)


def bound(name="bound", row=(1.0,), limit=1.0):
    return EllipsoidSupportAtom(name, [[1.0]], 1, [row], [0], np.zeros(len(row)), limit)


def projection():
    x = cp.Variable(1)
    target = cp.Parameter(value=2.0)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        objective=cp.sum_squares(x - target), x=x, atoms=[bound()]
    )
    return model, target


@pytest.mark.parametrize("name", ["max_retained", "max_per_atom"])
@pytest.mark.parametrize("bad", [True, np.bool_(False), -1, 0.5, "1"])
def test_invalid_limits(name, bad):
    with pytest.raises(ValueError, match=name):
        CutPoolPolicy(**{name: bad})


def test_invalid_options_do_not_change_master():
    with pytest.raises(ValueError, match="deduplicate"):
        CutPoolPolicy(deduplicate=1)
    model, _ = projection()
    model.solve(solver="CLARABEL")
    master = model.problem
    with pytest.raises(TypeError, match="cut_pool"):
        model.solve(cut_pool={"max_retained": 0})
    assert model.problem is master
    assert model.solve_report is None


def test_default_preserves_all_cuts_and_reuses_an_unchanged_master():
    model, target = projection()
    model.solve(solver="CLARABEL")
    first = model.solve_report
    target.value = -2
    model.solve(solver="CLARABEL")
    second = model.solve_report
    assert first.cuts_retained == first.cuts_discarded == 0
    assert first.cut_pool_size == second.cuts_retained == 1
    assert second.cuts_added == 1
    assert second.cut_pool_size == 2

    target.value = 2
    master = model.problem
    for policy in [
        CutPoolPolicy(),
        CutPoolPolicy(max_retained=np.int64(2), deduplicate=True),
    ]:
        model.solve(solver="CLARABEL", cut_pool=policy)
        report = model.solve_report
        assert model.problem is master
        assert report.rounds == 1
        assert report.cuts_retained == 2
        assert report.cuts_discarded == report.cuts_added == 0
        assert report.max_residual <= report.robust_tolerance


def test_limits_keep_newest_per_atom_then_newest_overall():
    x = cp.Variable(2)
    target = cp.Parameter(2, value=[2, 0])
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        objective=cp.sum_squares(x - target),
        x=x,
        atoms=[bound("a", (1, 0)), bound("b", (0, 1))],
    )
    # Oldest to newest: +a, +b, -b. Global truncation first would lose +a.
    for value in ([2, 0], [2, 2], [2, -2]):
        target.value = value
        model.solve(solver="CLARABEL")
    assert model.solve_report.cut_pool_size == 3
    for limit, retained, added in [(2, 2, 0), (1, 1, 1)]:
        model.solve(
            solver="CLARABEL",
            cut_pool=CutPoolPolicy(
                max_retained=limit, max_per_atom=1, deduplicate=True
            ),
        )
        report = model.solve_report
        assert report.cuts_retained == retained
        assert report.cuts_discarded == 1
        assert report.cuts_added == added
        assert report.cut_pool_size == len(model.constraints) == 2
        np.testing.assert_allclose(x.value, [1, -1], atol=1e-5)


def test_pruned_scenarios_can_return_and_failed_solve_counts_only_installed_cuts():
    model, target = projection()
    policy = CutPoolPolicy(max_per_atom=1, deduplicate=True)
    for value in (2, -2, 2, -2):
        target.value = value
        model.solve(solver="CLARABEL", cut_pool=policy)
        assert model.solve_report.duplicates_skipped == 0
        assert model.solve_report.cuts_added == 1
        assert model.x.value[0] == pytest.approx(np.sign(value), abs=1e-5)
    assert model.solve_report.cut_pool_size == 2
    with (
        patch.object(model.atoms[0], "scenario_cut") as build,
        pytest.raises(RobustSolveError) as error,
    ):
        model.solve(
            solver="CLARABEL", cut_pool=CutPoolPolicy(max_retained=0), max_rounds=1
        )
    build.assert_not_called()
    report = error.value.report
    assert report.status == "iteration_limit"
    assert report.cuts_discarded == 2
    assert report.cut_pool_size == report.cuts_added == report.cuts_retained == 0
    assert model.constraints == []
    json.dumps(asdict(report), allow_nan=False)
    model.solve(solver="CLARABEL", cut_pool=policy)
    assert model.solve_report.cut_pool_size == 1


def test_duplicate_violations_cannot_certify_and_can_be_removed_on_retry():
    model, _ = projection()
    policy = CutPoolPolicy(deduplicate=True)
    atom = model.atoms[0]
    with (
        patch.object(atom, "oracle", return_value=OracleResult(1, 1, [1])),
        patch.object(atom, "scenario_cut", wraps=atom.scenario_cut) as build,
    ):
        with pytest.raises(RobustSolveError, match="already have cuts") as error:
            model.solve(solver="CLARABEL", cut_pool=policy)
        report = error.value.report
        assert report.status == "verification_failed"
        assert report.rounds == 2
        assert report.cuts_added == report.duplicates_skipped == build.call_count == 1
        with pytest.raises(RobustSolveError) as error:
            model.solve(solver="CLARABEL", cut_pool=policy)
        assert error.value.report.rounds == 1
        assert error.value.report.duplicates_skipped == 1
        assert build.call_count == 1
        # The default still permits duplicate installations.
        with pytest.raises(RobustSolveError) as error:
            model.solve(solver="CLARABEL", max_rounds=2)
        assert error.value.report.cut_pool_size == 2
    model.solve(solver="CLARABEL", cut_pool=policy)
    assert model.solve_report.cuts_discarded == 1
    assert model.solve_report.cuts_retained == 1
    assert model.solve_report.duplicates_skipped == 0
    assert model.solve_report.robust_feasible


def test_close_points_are_distinct_and_a_duplicate_does_not_block_other_cuts():
    x = cp.Variable(1)
    a, b = bound("a"), bound("b")
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        objective=cp.sum_squares(x - 2), x=x, atoms=[a, b]
    )
    violation = OracleResult(1, 1, [1])
    nearby = OracleResult(1, 1, [np.nextafter(1.0, 0.0)])
    ok = OracleResult(0, 0, [1])
    with (
        patch.object(a, "oracle", side_effect=[violation, violation, ok]),
        patch.object(b, "oracle", side_effect=[violation, nearby, ok]),
    ):
        model.solve(
            solver="CLARABEL", cut_pool=CutPoolPolicy(max_retained=0, deduplicate=True)
        )
    report = model.solve_report
    assert report.robust_feasible
    assert report.rounds == 3
    assert report.cuts_added == report.cut_pool_size == len(model.constraints) == 3
    assert report.duplicates_skipped == 1
    assert [s.calls for s in report.oracle_stats] == [3, 3]


def test_pruning_preserves_base_compiled_and_recovered_constraints_and_checks_all_atoms():
    x = cp.Variable(1)
    direction = cp.Parameter(value=1.0)
    base = x <= 2

    def choose(description, context):
        strategy = (
            Strategy.COMPILE
            if description.certificate.atom_id == "exact"
            else Strategy.ORACLE
        )
        return StrategyDecision(
            strategy,
            "test policy",
            description.cost.cone_score,
            description.oracle_cost.score,
        )

    # The exact atom is constant, so only recovery bounds the negative direction.
    model = ResidualCompiler(strategy_selector=choose).compile_problem(
        objective=direction * x[0],
        x=x,
        minimize=False,
        base_constraints=[base],
        atoms=[bound("exact", (0,)), bound("deferred")],
    )
    permanent = list(model.constraints)
    model.solve(solver="CLARABEL")
    assert model.solve_report.cut_pool_size == 1
    direction.value = -1
    model.solve(solver="CLARABEL")
    assert model.solve_report.recovered_atoms == ("deferred",)
    permanent.extend(model.constraints[len(permanent) + 1 :])
    assert model.exact_certificates
    direction.value = 1
    model.solve_master(solver="CLARABEL")
    assert len(model.constraints) == len(permanent) + 1
    model.solve(solver="CLARABEL", cut_pool=CutPoolPolicy(max_retained=0))
    report = model.solve_report
    assert report.robust_feasible and model.exact_certificates
    assert report.cuts_discarded == 1 and report.cut_pool_size == 0
    assert report.recovered_atoms == ()
    assert [c.atom_id for c in report.checks] == ["exact", "deferred"]
    assert x.value[0] == pytest.approx(1, abs=1e-5)
    assert all(
        c is p for c, p in zip(model.problem.constraints, permanent, strict=True)
    )
    assert model.constraints[0] is base


def test_rejected_cut_batch_preserves_previous_master_and_retry_can_install():
    model, target = projection()
    policy = CutPoolPolicy(deduplicate=True)
    model.solve(solver="CLARABEL", cut_pool=policy)
    original = model.problem
    target.value = -2
    with (
        patch.object(model.atoms[0], "scenario_cut", return_value=object()),
        pytest.raises(RobustSolveError) as error,
    ):
        model.solve(solver="CLARABEL", cut_pool=policy)
    report = error.value.report
    assert report.status == "cut_error"
    assert report.cuts_retained == report.cut_pool_size == 1
    assert report.cuts_added == 0
    assert model.problem is original and len(model.constraints) == 1
    model.solve(solver="CLARABEL", cut_pool=policy)
    assert model.solve_report.cut_pool_size == 2


def test_pruning_is_counted_even_if_first_solver_attempt_fails():
    model, _ = projection()
    model.solve(solver="CLARABEL")
    with pytest.raises(RobustSolveError) as error:
        model.solve(solver="MISSING", cut_pool=CutPoolPolicy(max_retained=0))
    report = error.value.report
    assert report.status == "solver_error" and report.master_status is None
    assert report.cuts_discarded == 1
    assert report.cut_pool_size == report.cuts_retained == 0
    assert report.timing.cut_build_seconds > 0
    assert report.checks == ()
    assert model.constraints == []
