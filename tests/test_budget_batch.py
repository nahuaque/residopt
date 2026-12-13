"""Cross-check budget assembly, nominal screening and verified separation."""

from dataclasses import replace
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    BudgetedLinearAtom,
    BudgetSupportAtom,
    CutPoolPolicy,
    OracleResult,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)
from residopt._budget_batch import BudgetVerification


def row(name, **changes):
    return replace(BudgetedLinearAtom(name, [0, 0], [1, 1], 1.5, 1), **changes)


def test_separate_lp_limits_and_named_views_with_mixed_widths_and_types():
    x = cp.Variable(4)
    atoms = [
        BudgetedLinearAtom("a", [1, 0, 0, 0], [2, 0, 0, 0], 0.5, 6),
        BudgetedLinearAtom("b", [0, 1, 0, 0], [0, 9, 0, 0], 0, 4),
        BudgetSupportAtom("c", 1.25, np.zeros((3, 4)), [4, 2, 1], [0, 0, -1, 0], 10),
        BudgetedLinearAtom("d", [0, 0, 0, 1], [1, 0, 0, 2], 10, 8),
    ]
    model = ResidualCompiler().compile_problem(x=x, objective=-cp.sum(x), atoms=atoms)
    assert model.budget_batches == (("a", "b", "c", "d"),)
    assert model.exact_certificates and not model.spectral_batches
    assert len(model.constraints) == 2
    assert len(model.problem.variables()) == 3
    assert [d.cone_score for d in model.decisions] == [4, 1, 8, 6]
    assert [c.output for c in model.certificates] == ["LP"] * 4
    assert model.solve(solver="HIGHS") == pytest.approx(
        -(3 + 4 + 5.5 + 5 / 3), abs=1e-7
    )
    np.testing.assert_allclose(x.value, [3, 4, 5.5, 5 / 3], atol=1e-7)
    assert model.variables["a_beta"].shape == ()
    assert model.variables["a_p"].shape == (1,)
    assert model.variables["c_p"].shape == (3,)
    assert model.variables["d_p"].shape == (2,)
    assert "b_p" not in model.variables
    assert model.variables["a_beta"].value == pytest.approx(6)
    assert [c.atom_id for c in model.solve_report.checks] == list("abcd")
    single = ResidualCompiler(batch_budget=False).compile_problem(
        x=x, objective=-cp.sum(x), atoms=atoms
    )
    assert not single.budget_batches and not single._budget_groups
    assert single.certificates == model.certificates
    assert single.solve(solver="HIGHS") == pytest.approx(model.problem.value)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cap", [None, 0, 8])
def test_random_sparse_lp_against_dense_individual_counterparts(seed, cap):
    rng = np.random.default_rng(seed)
    n = 8
    atoms = []
    ref = []
    for i in range(10):
        a = rng.uniform(-1, 1, n)
        delta = rng.uniform(-1, 1, n)
        delta[i % 4 + 2 :] = 0
        budget = [1.25, 0.25, 2.1, 1.5, 1.75][i % 5]
        atoms.append(BudgetedLinearAtom(str(i), a, delta, budget, 1.0))
        ref.append(
            BudgetSupportAtom(str(i), budget, np.diag(delta), np.zeros(n), -a, 1.0)
        )
    x = cp.Variable(n)
    kw = dict(x=x, objective=rng.normal(size=n) @ x, base_constraints=[x >= -1, x <= 1])
    dense = ResidualCompiler(batch_budget=False).compile_problem(atoms=ref, **kw)
    expected = dense.solve(solver="HIGHS", robust_tolerance=1e-6)
    model = ResidualCompiler(max_cone_score=cap).compile_problem(atoms=atoms, **kw)
    assert model.solve(solver="HIGHS", robust_tolerance=1e-6) == pytest.approx(
        expected, abs=1e-6
    )
    for check, a in zip(model.solve_report.checks, ref, strict=True):
        assert check.atom_id == a.atom_id
        assert check.upper_bound == pytest.approx(a.residual_value(x.value), abs=1e-12)


def test_screen_reuses_groups_and_checks_deferred_rows_on_later_solve():
    x = cp.Variable(2)
    c = cp.Parameter(2, value=[1, -1])
    atoms = [
        row("a", deviations=[2, 1], rhs=2),
        row("b", budget=1.25, rhs=1.5),
        row("c", deviations=[1, 4], rhs=2.5),
    ]
    # At (2,0), only the third row has slack. Reversing the objective
    # requires a cut from it, even with both other rows already compiled.
    with patch.object(
        BudgetVerification,
        "evaluate",
        autospec=True,
        side_effect=BudgetVerification.evaluate,
    ) as evaluate:
        model = ResidualCompiler().compile_screened_problem(
            x=x,
            objective=-c @ x,
            atoms=atoms,
            base_constraints=[x >= 0, x <= 2],
            solver="HIGHS",
        )
        assert evaluate.call_count == 1
        assert model.budget_batches == (("a", "b"),)
        assert [a.atom_id for a in model.oracle_atoms] == ["c"]
        assert model.solve(solver="HIGHS") == pytest.approx(-1)
        assert not model.solve_report.cuts_added
        c.value = [-1, 1]
        assert model.solve(solver="HIGHS") == pytest.approx(-0.625)
        report = model.solve_report
        assert report.cuts_added == 1
        assert [s.calls for s in report.oracle_stats] == [report.rounds] * 3
        assert sum(s.seconds for s in report.oracle_stats) == pytest.approx(
            report.timing.oracle_seconds
        )
        assert evaluate.call_count == 2 + report.rounds
        assert all(
            c.args[0] is model._budget_groups[0] for c in evaluate.call_args_list
        )
        model.solve(solver="HIGHS", cut_pool=CutPoolPolicy(deduplicate=True))
        assert (
            model.solve_report.cuts_retained == 1 and not model.solve_report.cuts_added
        )


def test_recovery_keeps_capped_atoms_deferred_and_batch_failure_is_atomic():
    def defer(desc, context):
        return StrategyDecision(Strategy.ORACLE, "defer", desc.cost.cone_score, None)

    x = cp.Variable(2)
    atoms = [row("a", deviations=[1, 0]), row("b", deviations=[0, 1]), row("c", rhs=2)]
    model = ResidualCompiler(strategy_selector=defer, max_cone_score=4).compile_problem(
        x=x, objective=-cp.sum(x), atoms=atoms
    )
    before = model.problem
    with patch(
        "residopt.compiler.budget_batch", side_effect=ValueError("broken batch")
    ):
        with pytest.raises(RobustSolveError, match="broken batch"):
            model.solve(solver="HIGHS")
    assert (
        model.problem is before
        and not model.budget_batches
        and len(model.variables) == 1
    )
    assert model.solve(solver="HIGHS") == pytest.approx(-2)
    assert model.budget_batches == (("a", "b"),)
    assert model.solve_report.recovered_atoms == ("a", "b")
    assert model.oracle_atoms == [atoms[-1]]
    assert len(model.solve_report.checks) == 3


def test_custom_overrides_and_collisions_are_respected():
    class Custom(BudgetedLinearAtom):
        pass

    custom = Custom(**row("custom").__getstate__())
    a, b, c = row("a"), row("b"), row("c")
    x = cp.Variable(2)
    with (
        patch.object(custom, "compile", wraps=custom.compile) as compile_custom,
        patch.object(c, "compile", wraps=c.compile) as compile_c,
    ):
        model = ResidualCompiler().compile_problem(
            x=x, objective=cp.sum_squares(x), atoms=[a, b, c, custom]
        )
        assert model.budget_batches == (("a", "b"),)
        compile_custom.assert_called_once_with(x)
        compile_c.assert_called_once_with(x)
    with patch.object(b, "oracle", return_value=OracleResult(1, 1, [1, 0])) as oracle:
        with pytest.raises(RobustSolveError, match="could not be verified"):
            model.solve(solver="CLARABEL")
        oracle.assert_called_once()
    with pytest.raises(ValueError, match="unique"):
        y = cp.Variable(2, name="a_beta")
        ResidualCompiler().compile_problem(x=y, objective=y[0], atoms=[a, b])
    with pytest.raises(ValueError, match="batch_budget"):
        ResidualCompiler(batch_budget=1)


def test_verification_preserves_compensated_sums_and_cancellation_guards():
    x = cp.Variable(3)
    a = BudgetedLinearAtom("a", [1e16, 1, -1e16], [1, 1, 1], 1, 1.5)
    b = BudgetSupportAtom("b", 1, [[1e16, 1, -1e16]], [0], [0, 0, 0], 0.5)
    model = ResidualCompiler(max_cone_score=0).compile_screened_problem(
        x=x,
        objective=0,
        base_constraints=[x == 1],
        atoms=[a, b, replace(a, atom_id="c"), replace(b, atom_id="d")],
        solver="HIGHS",
    )
    for item in model.screened_atoms:
        assert item.residual == pytest.approx(0.5)
    with pytest.raises(RobustSolveError, match="max_rounds"):
        model.solve(solver="HIGHS", max_rounds=1)
    assert all(c.residual == pytest.approx(0.5) for c in model.solve_report.checks)
    large = BudgetedLinearAtom("unsafe", [0, 0, 0], [1e16, 1, 0], 2, 1e16)
    model = ResidualCompiler(max_cone_score=0).compile_problem(
        x=x,
        objective=0,
        base_constraints=[x == 1],
        atoms=[large, replace(large, atom_id="large")],
    )
    with pytest.raises(RobustSolveError, match="unsafe.*rounding") as err:
        model.solve(solver="HIGHS")
    assert err.value.report.status == "oracle_error"
    assert all(s.calls == 1 for s in err.value.report.oracle_stats)
