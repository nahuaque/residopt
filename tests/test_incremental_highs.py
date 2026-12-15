"""Incremental budget counterparts must match a fresh solve of the public LP."""

import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cvxpy as cp
import highspy as hp
import numpy as np
import pytest

from residopt import (
    BudgetedLinearAtom,
    BudgetPromotionPolicy,
    BudgetSupportAtom,
    CostAwarePromotionPolicy,
    CutPoolPolicy,
    ResidualCompiler,
    RobustSolveError,
)

NATIVE = dict(backend="persistent_highs", robust_tolerance=1e-6)
INSERT = BudgetPromotionPolicy(incremental_highs=True, max_batches=None)


def build(*, policy=INSERT, n=2, atoms=None, batch=True):
    x = cp.Variable(n, nonneg=True)
    margin = cp.Parameter(n, value=np.ones(n))
    if atoms is None:
        atoms = [BudgetedLinearAtom("a", np.zeros(n), np.ones(n), 1, 1)]
    model = ResidualCompiler(
        budget_promotion=policy, batch_budget=batch
    ).compile_problem(
        x=x,
        objective=margin @ x,
        minimize=False,
        atoms=atoms,
        base_constraints=[x <= 2],
    )
    return model, margin


@pytest.mark.parametrize("bad", [None, 1, "yes", np.bool_(True)])
def test_incremental_policy_flag(bad):
    with pytest.raises(ValueError, match="incremental_highs"):
        BudgetPromotionPolicy(incremental_highs=bad)
    assert not BudgetPromotionPolicy().incremental_highs
    assert not CostAwarePromotionPolicy().incremental_highs


def test_between_solve_completion_preserves_authorization_and_diagnostics():
    model, margin = build()
    margin.value = [-1, -1]
    assert model.solve(**NATIVE) == pytest.approx(0)
    workspace = model._highs._highs
    initial = model.decisions[0].reason
    assert model._install_exact(promote={"a"}, promotion_reason="checkpoint") == ("a",)
    reason = model.decisions[0].reason
    assert "checkpoint" in reason and initial in reason and "violations" not in reason
    assert model.certificates[0].diagnostics[-1] == reason
    margin.value = [1, 1]
    assert model.solve(**NATIVE) == pytest.approx(2)
    assert model._highs._highs is workspace
    assert model.solve_report.highs.promotion_updates == 1
    assert model.solve_report.robust_feasible and not model.solve_report.promotions

    frozen, _ = build()
    frozen._violation_counts.clear()
    with pytest.raises(ValueError, match="authorized"):
        frozen._install_exact(promote={"a"}, promotion_reason="checkpoint")
    assert len(frozen.oracle_atoms) == 1


@pytest.mark.parametrize("batch", [False, True])
def test_mixed_templates_extend_without_recanonicalization_and_restore_duals(batch):
    # An unrelated variable precedes x. Verify signs, offsets, row shapes,
    # named packed variable views and bounds as well as the objective.
    atoms = [
        BudgetedLinearAtom("a", [0.25, 0, 0, 0], [1, 1, 0, 0], 1, 1.25),
        BudgetSupportAtom(
            "b", 1, [[0, 0, 2, 0], [0, 0, 0, 1]], [1, 0], [0, 0, 0, -0.5], 2.5
        ),
    ]
    x = cp.Variable(4, nonneg=True)
    z = cp.Variable()
    c = cp.Parameter(4, value=[1, -1, 1, -1])
    limit = cp.Parameter(value=3.0)
    model = ResidualCompiler(
        budget_promotion=INSERT, batch_budget=batch
    ).compile_problem(
        x=x,
        objective=z + c @ x + 7,
        minimize=False,
        atoms=atoms,
        base_constraints=[z == limit, x <= 3],
    )
    base = model.problem
    assert model.solve(**NATIVE) == pytest.approx(11.75)
    workspace = model._highs._highs
    assert model._highs._lp.x_start > 0
    assert workspace.getBasis().valid
    c.value = [-1, 1, -1, 1]
    solves = []
    original = cp.Problem.get_problem_data

    def track(problem, *args, **kwargs):
        solves.append(problem)
        return original(problem, *args, **kwargs)

    with patch.object(cp.Problem, "get_problem_data", track):
        expected = 10 + 1.25 + 2.5 / 1.5
        assert model.solve(**NATIVE) == pytest.approx(expected)
        assert solves == [base]
    assert model._highs._highs is workspace
    report = model.solve_report
    stats = report.highs
    assert report.robust_feasible and model.exact_certificates
    assert report.promoted_atoms == ("a", "b")
    assert stats.builds == 0 and stats.reuses == 2
    assert stats.promotion_updates == 1
    assert stats.promotion_columns == stats.promotion_rows == 6
    assert stats.cuts_deleted == report.cuts_retired == 2
    assert stats.bases_preserved + stats.bases_repaired == 1
    assert workspace.getNumCol() == 11 and workspace.getNumRow() == 11
    assert model.problem.solution.opt_val == pytest.approx(expected)
    assert model.constraints[0].dual_value == pytest.approx(1)
    assert model.variables["a_beta"].value is not None
    assert model.variables["b_p"].value.shape == (2,)
    assert model.problem.solver_stats.solver_name == "HIGHS"
    for constraint in model.constraints:
        np.testing.assert_allclose(
            constraint.dual_value, model.problem.solution.dual_vars[constraint.id]
        )
        assert np.shape(constraint.dual_value) == constraint.shape
    for var in model.problem.variables():
        np.testing.assert_allclose(
            var.value, model.problem.solution.primal_vars[var.id]
        )
    if batch:
        np.testing.assert_allclose(model.constraints[-1].dual_value, [1, 2 / 3])
    else:
        assert model.constraints[-3].dual_value == pytest.approx(1)
        assert model.constraints[-1].dual_value == pytest.approx(2 / 3)
    json.dumps(asdict(report), allow_nan=False)
    limit.value = 4
    assert model.solve_master(backend="persistent_highs") == pytest.approx(expected + 1)
    assert model._highs._highs is workspace
    assert model.solve(solver="HIGHS") == pytest.approx(expected + 1)
    assert model.solve(**NATIVE) == pytest.approx(expected + 1)
    assert model.solve_report.highs.builds == 1


def test_binding_cut_basis_repaired_and_pruned_cut_basis_preserved():
    for prune in [False, True]:
        model, margin = build()
        margin.value = [1, -1]
        assert model.solve(**NATIVE) == pytest.approx(1)
        native = model._highs._highs
        margin.value = [1, 1] if not prune else [-1, 1]
        valid = []
        run = hp.Highs.run

        def observe(highs):
            if highs.getNumCol() > 2:
                valid.append(highs.getBasis().valid)
            return run(highs)

        with patch.object(hp.Highs, "run", observe):
            assert model.solve(
                **NATIVE, cut_pool=CutPoolPolicy(max_retained=0 if prune else None)
            ) == pytest.approx(1 if prune else 2)
        assert valid == [True] and model._highs._highs is native
        stats = model.solve_report.highs
        assert stats.bases_preserved == int(prune)
        assert stats.bases_repaired == int(not prune)
        assert stats.cuts_deleted == 1 and stats.builds == 0


def test_interleaved_cuts_and_promotions_reindex_on_pruning():
    atoms = [
        BudgetedLinearAtom(name, np.zeros(6), np.repeat(np.eye(3)[i], 2), 1, 1)
        for i, name in enumerate("abc")
    ]
    model, margin = build(n=6, atoms=atoms)
    margin.value = [1, -1, 1, -1, -1, -1]
    assert model.solve(**NATIVE) == pytest.approx(2)
    native = model._highs._highs
    # Retain b, add c, retire a, then extend. The cut pool no longer
    # describes a suffix of the native master.
    margin.value = [-1, 2, 3, -1, 4, -1]
    assert model.solve(**NATIVE) == pytest.approx(9)
    assert model.solve_report.promoted_atoms == ("a",)
    assert (
        model.solve_report.highs.cuts_deleted
        == model.solve_report.highs.cuts_appended
        == 1
    )
    margin.value = [2, -1, -1, 3, 4, -1]
    assert model.solve(**NATIVE) == pytest.approx(9)
    assert model.solve_report.promoted_atoms == ("b",)
    assert model._highs._highs is native
    assert native.getNumRow() == 13
    assert model.constraints[next(iter(model._cuts))].dual_value == pytest.approx(4)
    for i, price in [(2, 2), (5, 3)]:
        assert model.constraints[i].dual_value == pytest.approx(price)
    assert model.solve(
        **NATIVE, cut_pool=CutPoolPolicy(max_retained=0)
    ) == pytest.approx(9)
    assert model.solve_report.promoted_atoms == ("c",)
    assert model.solve_report.highs.cuts_deleted == 1
    assert model._highs._highs is native
    assert native.getNumRow() == native.getNumCol() == 15
    assert model.exact_certificates and model.solve_report.cut_pool_size == 0
    for i, price in [(0, 2), (1, 3), (2, 4)]:
        assert model.constraints[2 + 2 * i].dual_value == pytest.approx(price)
    assert model.problem.solve(solver="HIGHS") == pytest.approx(9)


@pytest.mark.parametrize("method", ["addCols", "addRows", "deleteRows", "setBasis"])
def test_failed_native_promotion_invalidates_workspace_and_retries_full_master(method):
    model, margin = build()
    margin.value = [1, -1]
    assert model.solve(**NATIVE) == pytest.approx(1)
    margin.value = [1, 1]
    with patch.object(hp.Highs, method, return_value=hp.HighsStatus.kError):
        with pytest.raises(RobustSolveError) as err:
            model.solve(**NATIVE)
    report = err.value.report
    assert report.status == "solver_error" and not report.robust_feasible
    assert report.promoted_atoms == ("a",) and model.exact_certificates
    assert model._highs._highs is None
    assert model.solve(**NATIVE) == pytest.approx(2)
    assert model.solve_report.highs.builds == 1
    assert model.solve_report.highs.promotion_updates == 0
    assert model.variables["a_beta"].value is not None


def test_changed_rhs_infeasible_after_extension_and_matrix_change_rebuilds_everything():
    x = cp.Variable(2, nonneg=True)
    lower = cp.Parameter(value=0.0)
    scale = cp.Parameter(value=1.0)
    model = ResidualCompiler(budget_promotion=INSERT).compile_problem(
        x=x,
        objective=cp.sum(x),
        minimize=False,
        atoms=[BudgetedLinearAtom("a", [0, 0], [1, 1], 1, 1)],
        base_constraints=[scale * x <= 2, x >= lower],
    )
    assert model.solve(**NATIVE) == pytest.approx(2)
    native = model._highs._highs
    lower.value = 1.1
    with pytest.raises(RobustSolveError) as err:
        model.solve(**NATIVE)
    assert err.value.report.status == "master_infeasible"
    assert model._highs._highs is native
    assert set(model.problem.solution.dual_vars) == {c.id for c in model.constraints}
    lower.value = 0.0
    scale.value = 4
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model._highs._highs is not native and model.solve_report.highs.builds == 1
    assert model.variables["a_p"].value.shape == (2,)
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model.solve_report.highs.builds == 0


@pytest.mark.parametrize("opts", [dict(warm_start=False), dict(presolve="off")])
def test_cold_restart_reinstalls_promoted_lp(opts):
    model, _ = build()
    assert model.solve(**NATIVE) == pytest.approx(2)
    assert model.solve_report.highs.promotion_updates == 1
    assert model.solve(**NATIVE, **opts) == pytest.approx(2)
    assert model.solve_report.highs.builds == 1
    assert model._highs._highs.getNumRow() == model._highs._highs.getNumCol() == 5
    assert model.variables["a_beta"].value is not None


def test_insertion_without_simplex_basis():
    model, _ = build()
    opts = dict(solver="ipm", run_crossover="off")
    assert model.solve(**NATIVE, highs_options=opts) == pytest.approx(2)
    stats = model.solve_report.highs
    assert stats.builds == stats.promotion_updates == 1
    assert stats.bases_preserved == stats.bases_repaired == 0


def test_new_nonnegative_columns_checked_even_when_all_rows_hold():
    model, _ = build()
    get_solution = hp.Highs.getSolution

    def corrupt(highs):
        solution = get_solution(highs)
        if highs.getNumCol() == 5:
            # x, beta and p satisfy both LP inequalities, but p[0] < 0.
            solution.col_value = [0.5, 1, 1, -0.1, 0]
        return solution

    with patch.object(hp.Highs, "getSolution", corrupt):
        with pytest.raises(RobustSolveError) as err:
            model.solve(**NATIVE)
    assert err.value.report.status == "verification_failed"
    assert model._highs.bound_violation == pytest.approx(0.1)
    assert all(np.max(c.violation()) == 0 for c in model.constraints)


def test_tiny_coefficient_in_new_block_is_rejected():
    # The first scenario cut only sees the large deviation. After pruning
    # a repeat violation triggers the full LP, including the tiny deviation.
    model, margin = build(atoms=[BudgetedLinearAtom("a", [0, 0], [1, 1e-12], 1, 1)])
    margin.value = [1, -1]
    assert model.solve(**NATIVE) == pytest.approx(1)
    with pytest.raises(RobustSolveError, match="small coefficients"):
        model.solve(**NATIVE, cut_pool=CutPoolPolicy(max_retained=0))
    assert model._highs._highs is None


def test_non_native_cut_requires_rebuild_on_promotion():
    model, margin = build()
    margin.value = [1, -1]
    assert model.solve(solver="HIGHS") == pytest.approx(1)
    assert next(iter(model._cuts.values())).row is None
    margin.value = [-1, 1]
    assert model.solve(**NATIVE) == pytest.approx(1)
    assert model.solve_report.promoted_atoms == ("a",)
    assert model.solve_report.highs.builds == 2
    assert model.solve_report.highs.promotion_updates == 0
    assert model.problem.solve(solver="HIGHS") == pytest.approx(1)


def test_cost_aware_insertion_and_ordinary_cvxpy_path():
    policy = CostAwarePromotionPolicy(
        incremental_highs=True,
        rebuild_seconds=0,
        setup_seconds_per_auxiliary=0,
        solve_seconds_per_auxiliary=0,
    )
    for backend in ("persistent_highs", "cvxpy"):
        x = cp.Variable(2, nonneg=True)
        model = ResidualCompiler(
            budget_promotion=policy, expected_resolves=4
        ).compile_problem(
            x=x,
            objective=cp.sum(x),
            minimize=False,
            atoms=[BudgetedLinearAtom("a", [0, 0], [1, 1], 1, 1)],
            base_constraints=[x <= 2],
        )
        assert model.solve(backend=backend, solver="HIGHS") == pytest.approx(2)
        assert model.solve_report.promoted_atoms == ("a",)
        (decision,) = model.solve_report.promotion_decisions
        if backend == "persistent_highs":
            assert model.solve_report.highs.promotion_updates == 1
            assert "shared master update" in decision.reason
        else:
            assert model.solve_report.highs is None
            assert "shared rebuild" in decision.reason


def test_benchmark_controls_agree_and_reset_discards_basis(monkeypatch):
    from benchmarks import budgeted_linear as b, incremental_highs as study

    monkeypatch.delitem(b.SOLVER, "threads", raising=False)
    data = b.instance(9800, True, m=16, n=12, widths=(4, 8), spread=0.35, solves=4)
    baseline, stats = study.run("unlimited", "rebuild", data)
    assert stats["builds"] == stats["promotion_batches"] + 1 > 1
    for mode in ("insert", "reset"):
        values, stats = study.run("unlimited", mode, data)
        assert stats["builds"] == 1
        assert stats["promotion_updates"] == stats["promotion_batches"] > 0
        warm = stats["bases_preserved"] + stats["bases_repaired"]
        assert warm == (stats["promotion_updates"] if mode == "insert" else 0)
        np.testing.assert_allclose(values, baseline, atol=b.TOLERANCE, rtol=0)
        if mode == "insert":
            frozen, control = study.run("frozen", mode, data)
            assert control["first_promotions"] == stats["first_promotions"]
            assert control["later_promoted"] == 0
            np.testing.assert_allclose(frozen, baseline, atol=b.TOLERANCE, rtol=0)


def test_rotating_bottlenecks_separate_repeat_from_new_scenarios(monkeypatch):
    from benchmarks import budgeted_linear as b, incremental_highs as study

    monkeypatch.delitem(b.SOLVER, "threads", raising=False)
    for new in (False, True):
        nominal, _, _, prices = study.rotating_bottlenecks(new_scenarios=new)
        products = prices.argmax(axis=1)
        np.testing.assert_array_equal(
            nominal[:, products].argmax(axis=0), np.arange(18) % 3
        )
        assert len(set(products)) == (18 if new else 3)
    work = {
        (scenario, r["arm"]): (r["rounds"], r["cuts"], r["later_promoted"])
        for scenario, r in study.rotation_audit()
    }
    assert work["same", "frozen"] == work["same", "unlimited"] == (21, 3, 0)
    assert work["new", "frozen"] == (36, 18, 0)
    assert work["new", "unlimited"] == (24, 3, 3)
    assert work["same", "batched"] == work["new", "batched"] == (18, 0, 0)


@pytest.mark.parametrize("repeated", [False, True])
def test_saved_incremental_comparisons(repeated):
    from benchmarks import incremental_highs as study

    root = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/budget"
    name = "incremental_repeated.csv" if repeated else "incremental.csv"
    with (root / name).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = study.paired(rows)
    assert len(pairs) == 54
    for key, plans in pairs.items():
        assert set(plans) == set(study.POLICIES)
        subset = [
            r
            for r in rows
            if (r["case"], int(r["seed"])) == key
            and r["arm"] == "recurrence"
            and r["mode"] == "insert"
        ]
        assert len(subset) == (4 if repeated else 1)
        if repeated:
            assert sum(int(r["position"]) for r in subset) == 14
        for field in ("total_seconds", "cuts", "rounds"):
            assert plans["recurrence", "insert"][field] == median(
                float(r[field]) for r in subset
            )
    for broken in (
        rows[1:],
        rows + rows[:1],
        [dict(rows[0], position=42), *rows[1:]],
        [dict(rows[0], total_seconds="nan"), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            study.paired(broken)
    next(r for r in rows if r["arm"] == "frozen")["first_promotions"] = "mismatch"
    with pytest.raises(ValueError, match="freeze"):
        study.paired(rows)
