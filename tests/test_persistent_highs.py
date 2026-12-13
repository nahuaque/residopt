"""Persistent masters keep the same verified-solve and cut-pool contracts."""

from dataclasses import asdict, replace
import json
from unittest.mock import patch

import cvxpy as cp
import highspy as hp
import numpy as np
import pytest

from residopt import (
    BudgetedLinearAtom,
    BudgetSupportAtom,
    CutPoolPolicy,
    HighsStats,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)

NATIVE = dict(backend="persistent_highs", robust_tolerance=1e-6)


def row(name="usage"):
    return BudgetedLinearAtom(name, [0, 0], [1, 1], 1, 1)


def lazy_model():
    x = cp.Variable(2, nonneg=True)
    margin = cp.Parameter(2, value=[1, -1])
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        x=x,
        objective=margin @ x,
        minimize=False,
        atoms=[row()],
        base_constraints=[x <= 2],
    )
    return model, margin


def test_repeated_costs_bounds_equalities_and_constant_offset_use_one_solver():
    upper = cp.Parameter(value=4.0)
    x = cp.Variable(2, nonneg=True)
    y = cp.Variable(bounds=[0, upper])
    demand = cp.Parameter(value=5.0)
    cap = cp.Parameter(value=4.5)
    c = cp.Parameter(2, value=[2, 1])
    offset = cp.Parameter(value=-1.5)
    model = ResidualCompiler().compile_problem(
        x=x,
        objective=c @ x + offset,
        minimize=False,
        atoms=[replace(row("a"), rhs=10), replace(row("b"), rhs=20)],
        base_constraints=[cp.sum(x) == demand, x[1] <= cap, x[0] == y],
    )
    with patch("residopt._highs.hp.Highs", wraps=hp.Highs) as native:
        assert model.solve(**NATIVE) == pytest.approx(7.5)
        first = model.solve_report
        assert first.highs == HighsStats(builds=1)
        np.testing.assert_allclose(x.value, [4, 1])
        c.value, upper.value, demand.value, cap.value, offset.value = (
            [1, 3],
            3.5,
            4,
            3,
            5,
        )
        assert model.solve(solver="HIGHS", **NATIVE) == pytest.approx(15)
        assert native.call_count == 1
        np.testing.assert_allclose(x.value, [1, 3])
        assert model.problem.status == cp.OPTIMAL
        assert (
            model.problem.value == model.problem.solution.opt_val == pytest.approx(15)
        )
        assert model.constraints[1].dual_value == pytest.approx(2)
        assert model.variables["a_p"].value is not None
        assert model.problem.solver_stats.solver_name == "HIGHS"
        report = model.solve_report
        assert report.highs == HighsStats(
            reuses=1, costs_updated=2, row_bounds_updated=2, column_bounds_updated=1
        )
        assert first.highs == HighsStats(builds=1)
        assert (
            report.timing.solver_core_seconds == model.problem.solver_stats.solve_time
        )
        assert len(report.checks) == 2 and report.robust_feasible
        json.dumps(asdict(report), allow_nan=False)
        offset.value = -2
        assert model.solve(**NATIVE) == pytest.approx(8)
        assert model.solve_report.highs == HighsStats(reuses=1)


def test_add_delete_and_readd_cuts_without_rebuilding_or_recanonicalizing():
    model, margin = lazy_model()
    base = model.problem
    with patch.object(base, "get_problem_data", wraps=base.get_problem_data) as data:
        assert model.solve(**NATIVE) == pytest.approx(1)
        assert model.solve_report.highs == HighsStats(
            builds=1, reuses=1, cuts_appended=1
        )
        cut = model.constraints[-1]
        assert cut.dual_value == pytest.approx(1)
        assert model.problem.solution.dual_vars[cut.id] == pytest.approx(1)
        assert all(stat.calls == 2 for stat in model.solve_report.oracle_stats)
        margin.value = [-1, 1]
        assert model.solve(**NATIVE) == pytest.approx(1)
        assert model.solve_report.highs == HighsStats(
            reuses=2, costs_updated=2, cuts_appended=1
        )
        assert cut.dual_value == pytest.approx(0)
        margin.value = [1, -1]
        policy = CutPoolPolicy(max_per_atom=1, deduplicate=True)
        assert model.solve(**NATIVE, cut_pool=policy) == pytest.approx(1)
        report = model.solve_report
        assert report.highs == HighsStats(
            reuses=2, costs_updated=2, cuts_appended=1, cuts_deleted=1
        )
        assert report.cuts_discarded == report.cuts_retained == report.cuts_added == 1
        assert report.cut_pool_size == 2
        assert model.solve(
            **NATIVE, cut_pool=CutPoolPolicy(max_retained=0)
        ) == pytest.approx(1)
        assert model.solve_report.highs == HighsStats(
            reuses=2, cuts_appended=1, cuts_deleted=2
        )
        assert data.call_count == 4 and model._highs._base is base
    assert model.solve_master(backend="persistent_highs") == pytest.approx(1)
    assert model.solve_report is None
    assert model.solve(solver="HIGHS") == pytest.approx(1)
    assert model.solve_report.highs is None
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model.solve_report.highs == HighsStats(builds=1, cuts_appended=1)


def test_general_affine_budget_cut_maps_to_correct_columns_and_survives_matrix_change():
    x = cp.Variable(2, nonneg=True)
    z = cp.Variable()
    scale = cp.Parameter(value=0.0)
    # First exposure is 2x0 + 1 and the right side is 4 - x0.
    atom = BudgetSupportAtom("a", 1, [[2, 0], [0, 1]], [1, 0], [-1, 0], 4)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        x=x,
        objective=-z - x[0],
        atoms=[atom],
        base_constraints=[z <= 2, x <= 3, x[1] == 0, scale * x[0] <= 1],
    )
    for factor, expected, builds in [(0, 1, 1), (2, 0.5, 1), (2, 0.5, 0), (0, 1, 1)]:
        scale.value = factor
        assert model.solve(**NATIVE) == pytest.approx(-2 - expected)
        assert x.value[0] == pytest.approx(expected)
        assert model.solve_report.highs.builds == builds
        assert model.solve_report.cut_pool_size == 1
        assert model.constraints[-1].dual_value == pytest.approx(
            1 / 3 if factor == 0 else 0
        )


def test_unbounded_recovery_with_older_cut_then_pruning_preserves_permanent_rows():
    def defer(desc, context):
        return StrategyDecision(Strategy.ORACLE, "defer", desc.cost.cone_score, None)

    x = cp.Variable(2, nonneg=True)
    c = cp.Parameter(2, value=[1, -1])
    model = ResidualCompiler(strategy_selector=defer).compile_problem(
        x=x,
        objective=c @ x,
        minimize=False,
        atoms=[row()],
        base_constraints=[x[0] <= 2],
    )
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model.solve_report.cuts_added == 1
    c.value = [-1, 1]
    assert model.solve(**NATIVE) == pytest.approx(1)
    report = model.solve_report
    assert report.recovered_atoms == ("usage",)
    assert report.highs == HighsStats(
        builds=1, reuses=1, costs_updated=2, cuts_appended=1
    )
    assert model.exact_certificates and report.cuts_retained == 1
    c.value = [1, 1]
    assert model.solve(
        **NATIVE, cut_pool=CutPoolPolicy(max_retained=0)
    ) == pytest.approx(2)
    assert model.solve_report.highs == HighsStats(
        reuses=1, costs_updated=1, cuts_deleted=1
    )
    assert model.solve_report.cut_pool_size == 0


def test_custom_scenario_cut_uses_cvxpy_map_and_ordinary_cuts_can_be_pruned():
    model, margin = lazy_model()
    atom = model.atoms[0]
    with patch.object(atom, "scenario_cut", wraps=atom.scenario_cut) as build:
        assert model.solve(**NATIVE) == pytest.approx(1)
        build.assert_called_once()
        assert model.solve_report.highs == HighsStats(builds=2)
    margin.value = [-1, 1]
    assert model.solve(solver="HIGHS") == pytest.approx(1)
    assert model.solve_report.cuts_retained == model.solve_report.cuts_added == 1
    assert model.solve(
        **NATIVE, cut_pool=CutPoolPolicy(max_retained=0)
    ) == pytest.approx(1)
    assert model.solve_report.cuts_discarded == 2
    assert model.solve_report.highs.cuts_appended == 1


@pytest.mark.parametrize("plan", ["budget", "lazy", "screened"])
@pytest.mark.parametrize("seed", range(4))
def test_signed_repeated_lp_matches_full_rewrite_and_sorted_residuals(plan, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(8, 6))
    delta = rng.normal(size=a.shape)
    delta[rng.random(size=a.shape) < 0.45] = 0
    limits = rng.uniform(0.5, 2, size=len(a))
    atoms = [
        BudgetedLinearAtom(str(i), a[i], delta[i], 1.5, limits[i])
        for i in range(len(a))
    ]
    c = cp.Parameter(6, value=rng.normal(size=6))
    x = cp.Variable(6)
    ref = cp.Variable(6)
    full = ResidualCompiler(batch_budget=False).compile_problem(
        x=ref, objective=c @ ref, atoms=atoms, base_constraints=[ref >= -1, ref <= 1]
    )
    compiler = ResidualCompiler(max_cone_score=0 if plan == "lazy" else None)
    compile_model = (
        compiler.compile_screened_problem
        if plan == "screened"
        else compiler.compile_problem
    )
    model = compile_model(
        x=x,
        objective=c @ x,
        atoms=atoms,
        base_constraints=[x >= -1, x <= 1],
        solver="HIGHS",
    )
    for step in range(5):
        if step:
            c.value = rng.normal(size=6)
        value = model.solve(
            **NATIVE, cut_pool=CutPoolPolicy(max_per_atom=2, deduplicate=True)
        )
        assert value == pytest.approx(full.solve(solver="HIGHS"), abs=1e-6)
        assert value == pytest.approx(c.value @ x.value, abs=1e-6)
        slopes = np.sort(np.maximum(delta * x.value, 0), axis=1)
        residual = a @ x.value + slopes[:, -1] + 0.5 * slopes[:, -2] - limits
        assert max(residual.max(), np.abs(x.value).max() - 1) <= 1e-6
        report = model.solve_report
        assert report.highs.builds == int(step == 0)
        assert report.highs.reuses + report.highs.builds == report.rounds
        assert report.highs.cuts_deleted == report.cuts_discarded
        assert report.highs.cuts_appended == report.cuts_added
        np.testing.assert_allclose(
            [r.residual for r in report.checks], residual, atol=1e-12
        )


def test_master_only_solve_leaves_separation_to_next_verified_solve():
    model, _ = lazy_model()
    assert model.solve_master(backend="persistent_highs") == pytest.approx(2)
    assert model.solve_report is None
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model.solve_report.highs == HighsStats(reuses=2, cuts_appended=1)
    assert model.solve_report.robust_feasible


def test_changed_options_cold_start_and_solver_switch_do_not_drop_cuts():
    model, _ = lazy_model()
    opts = {"presolve": "off"}
    assert model.solve(**NATIVE, highs_options=opts) == pytest.approx(1)
    assert model.solve(**NATIVE, presolve="off") == pytest.approx(1)
    assert model.solve_report.highs == HighsStats(reuses=1)
    opts["presolve"] = "on"
    for kw in [dict(highs_options=opts), dict(), dict(warm_start=False)]:
        assert model.solve(**NATIVE, **kw) == pytest.approx(1)
        assert model.solve_report.highs == HighsStats(builds=1, cuts_appended=1)
        assert model.solve_report.cuts_retained == 1
    assert model.solve(solver="CLARABEL") == pytest.approx(1)
    assert model.solve_report.highs is None


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(backend="bad"),
        dict(backend="persistent_highs", solver="SCS"),
        dict(**NATIVE, highs_options=dict(presolve="on"), presolve="off"),
        dict(**NATIVE, warm_start=1),
        dict(**NATIVE, primal_feasibility_tolerance=np.nan),
        dict(**NATIVE, highs_options=[]),
    ],
)
def test_bad_backend_arguments_do_not_prune(kwargs):
    model, _ = lazy_model()
    model.solve(**NATIVE)
    last = model.problem
    with pytest.raises(ValueError):
        model.solve(**kwargs, cut_pool=CutPoolPolicy(max_retained=0))
    assert model.problem is last and model.solve_report is None


@pytest.mark.parametrize("kind", ["integer", "quadratic", "soc"])
def test_non_lp_masters_cannot_be_relaxed(kind):
    x = cp.Variable(2, integer=kind == "integer")
    objective = cp.sum_squares(x) if kind == "quadratic" else -cp.sum(x)
    constraints = [cp.norm(x) <= 1] if kind == "soc" else [x <= 1.5]
    model = ResidualCompiler().compile_problem(
        x=x, objective=objective, base_constraints=constraints, atoms=[]
    )
    with pytest.raises(RobustSolveError) as err:
        model.solve(**NATIVE)
    assert err.value.report.status == "solver_error"
    assert err.value.report.highs.builds == 0


def test_infeasible_after_native_cut_is_not_verified_and_can_be_retried():
    x = cp.Variable(2)
    level = cp.Parameter(value=1.5)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        x=x, objective=cp.sum(x), atoms=[row()], base_constraints=[x >= level]
    )
    with pytest.raises(RobustSolveError) as err:
        model.solve(**NATIVE)
    assert err.value.report.status == "master_infeasible"
    assert model.problem.status == cp.INFEASIBLE and x.value is None
    assert err.value.report.cuts_added == 1
    level.value = 0.25
    assert model.solve(**NATIVE) == pytest.approx(0.5)
    assert model.solve_report.highs == HighsStats(reuses=1, row_bounds_updated=2)


def test_iteration_limit_cannot_publish_new_cuts_or_return_previous_solution():
    model, margin = lazy_model()
    model.solve(**NATIVE)
    margin.value = [-1, 1]
    with pytest.raises(RobustSolveError) as err:
        model.solve(**NATIVE, max_rounds=1)
    assert err.value.report.status == "iteration_limit"
    assert err.value.report.highs.cuts_appended == 0
    assert err.value.report.cut_pool_size == 1
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model.solve_report.highs == HighsStats(reuses=2, cuts_appended=1)


@pytest.mark.parametrize(
    "bad, match",
    [
        (dict(no_such_option=True), "no_such_option"),
        (
            dict(
                presolve="off",
                solver="HIGHS",
                highs_options={"solver": "simplex", "simplex_iteration_limit": 0},
            ),
            "kIterationLimit",
        ),
    ],
)
def test_solver_failure_never_certifies_an_incumbent(bad, match):
    x = cp.Variable(2, nonneg=True)
    model = ResidualCompiler().compile_problem(
        x=x, objective=-cp.sum(x), atoms=[replace(row(), nominal=[1, 1])]
    )
    with pytest.raises(RobustSolveError, match=match) as err:
        model.solve(**NATIVE, **bad)
    assert err.value.report.status == "solver_error"
    assert err.value.report.timing.solver_core_seconds is None
    assert model.solve(**NATIVE) == pytest.approx(-2 / 3)
    assert model.solve_report.highs == HighsStats(builds=1)


def test_partial_native_edit_is_invalidated_and_retry_keeps_public_cuts():
    model, margin = lazy_model()
    model.solve(**NATIVE)
    margin.value = [-1, 1]
    with patch.object(hp.Highs, "addRows", return_value=hp.HighsStatus.kError):
        with pytest.raises(RobustSolveError, match="addRows") as err:
            model.solve(**NATIVE)
    assert err.value.report.status == "solver_error"
    assert err.value.report.cut_pool_size == 2
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model.solve_report.highs == HighsStats(builds=1, cuts_appended=2)
    assert model.solve_report.cuts_retained == 2


def test_incomplete_or_nonfinite_parameter_update_cannot_reuse_stale_costs():
    model, margin = lazy_model()
    model.solve(**NATIVE)
    margin.value = None
    with pytest.raises(cp.error.ParameterError):
        model.solve(**NATIVE)
    assert model.solve_report is None
    margin.value = [1e21, 0]
    with pytest.raises(RobustSolveError, match="finite HiGHS range"):
        model.solve(**NATIVE)
    margin.value = [-1, 1]
    assert model.solve(**NATIVE) == pytest.approx(1)
    np.testing.assert_allclose(model.x.value, [0, 1])


@pytest.mark.parametrize("coeff,rhs", [(1.0, 1e21), (1.0e-14, 1.0)])
def test_unsafe_native_scaling_fails_closed(coeff, rhs):
    x = cp.Variable(1)
    model = ResidualCompiler().compile_problem(
        x=x, objective=-x[0], atoms=[], base_constraints=[coeff * x <= rhs, x <= 1]
    )
    with pytest.raises(RobustSolveError, match="HiGHS") as err:
        model.solve(**NATIVE)
    assert err.value.report.status == "solver_error"


def test_inaccurate_native_bound_or_master_never_certifies():
    x = cp.Variable(1, nonneg=True)
    model = ResidualCompiler().compile_problem(x=x, objective=x[0], atoms=[])
    original = hp.Highs.getSolution

    def invalid(self):
        sol = original(self)
        sol.col_value = [-1.0]
        return sol

    with patch.object(hp.Highs, "getSolution", invalid):
        with pytest.raises(RobustSolveError, match="master constraint") as err:
            model.solve(**NATIVE)
    assert err.value.report.status == "verification_failed"
    assert model.solve(**NATIVE) == pytest.approx(0)


def test_time_limit_and_core_time_apply_to_each_run():
    model, _ = lazy_model()
    # Deterministic cumulative clock for the initial relaxation, its first
    # cut, and a repeated solve. The actual solver is given ample time.
    original = hp.Highs.setOptionValue
    limits = []

    def record(self, name, value):
        if name == "time_limit":
            limits.append(value)
        return original(self, name, value)

    with (
        patch.object(hp.Highs, "setOptionValue", record),
        patch.object(hp.Highs, "getRunTime", side_effect=[0, 2, 2, 3, 3, 7]),
    ):
        model.solve(**NATIVE, time_limit=10.0)
        assert model.solve_report.timing.solver_core_seconds == 3
        model.solve(**NATIVE, time_limit=10.0)
        assert model.solve_report.timing.solver_core_seconds == 4
    assert limits == [10, 12, 13]
