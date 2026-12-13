"""Cost estimates can change enforcement, never the required verification."""

from dataclasses import FrozenInstanceError, asdict, replace
import json
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    BudgetedLinearAtom,
    BudgetPromotion,
    BudgetPromotionPolicy,
    BudgetSupportAtom,
    CostAwarePromotionPolicy,
    CutPoolPolicy,
    LPStrategySelector,
    PromotionEstimate,
    ResidualCompiler,
    RobustSolveError,
)
from residopt._promotion import PromotionHistory


FREE = CostAwarePromotionPolicy(
    rebuild_seconds=0, setup_seconds_per_auxiliary=0, solve_seconds_per_auxiliary=0
)


def build(policy=FREE, solves=4, atoms=None, **options):
    if atoms is None:
        atoms = [BudgetedLinearAtom("a", [0, 0], [1, 1], 1, 1)]
    n = atoms[0].nominal.size
    x = cp.Variable(n, nonneg=True)
    margin = cp.Parameter(n, value=np.ones(n))
    model = ResidualCompiler(
        expected_resolves=solves, budget_promotion=policy, **options
    ).compile_problem(
        x=x,
        objective=margin @ x,
        minimize=False,
        atoms=atoms,
        base_constraints=[x <= 2],
        solver="HIGHS",
    )
    return model, margin


@pytest.mark.parametrize(
    "name",
    [
        "rebuild_seconds",
        "setup_seconds_per_auxiliary",
        "solve_seconds_per_auxiliary",
    ],
)
@pytest.mark.parametrize("bad", [True, np.bool_(False), -1, np.inf, np.nan, "0.1", [0]])
def test_invalid_rates(name, bad):
    with pytest.raises(ValueError, match=name):
        replace(FREE, **{name: bad})


def test_policy_inherits_limits_and_normalizes_rates():
    with pytest.raises(ValueError, match="after_violations"):
        replace(FREE, after_violations=1)
    with pytest.raises(ValueError, match="max_batches"):
        replace(FREE, max_batches=0)
    assert CostAwarePromotionPolicy().max_batches is None
    assert BudgetPromotionPolicy().max_batches == 1
    assert isinstance(replace(FREE, rebuild_seconds=np.int64(1)).rebuild_seconds, float)
    with pytest.raises(FrozenInstanceError):
        FREE.max_batches = 5


def test_charge_each_round_and_rebuild_once_and_keep_ties_on_cuts():
    # $12 of past separation shared by two candidates and a third row.
    # After one verified solve we are on solve 2 with 2 future solves.
    policy = CostAwarePromotionPolicy(
        setup_seconds_per_auxiliary=0.25, solve_seconds_per_auxiliary=0.25
    )
    history = PromotionHistory(policy, 4, verified_solves=1)
    history.observe_master("persistent_highs", 2, rebuilt=False)
    history.observe_round(["a", "b", "other"], 12)
    sizes = {"a": 3, "b": 3, "other": 5}
    tie = history.decide(1, sizes)
    assert tie.remaining_solves == tie.solve_number == 2
    assert tie.estimates == (
        PromotionEstimate("a", 3, 4, 3),
        PromotionEstimate("b", 3, 4, 3),
        PromotionEstimate("other", 5, 4, 5),
    )
    assert tie.rebuild_seconds == 2 and tie.selected_atoms == ()
    assert "rebuild" in tie.reason
    history.observe_master("persistent_highs", 1.5, rebuilt=True)
    history.observe_master("persistent_highs", 0.01, rebuilt=False)
    assert history.decide(2, {"a": 3}).selected_atoms == ()
    assert history.decide(2, sizes).selected_atoms == ("a", "b")
    history.observe_master("cvxpy", 0.5, rebuilt=False)
    other = history.decide(3, sizes)
    assert not other.selected_atoms and other.rebuild_seconds == 0.5
    assert other.solve_number == 2 and all(
        e.avoided_seconds == 0 for e in other.estimates
    )


@pytest.mark.parametrize("backend", ["persistent_highs", "cvxpy"])
@pytest.mark.parametrize(
    "policy",
    [
        replace(FREE, rebuild_seconds=1e6),
        replace(FREE, solve_seconds_per_auxiliary=1e6),
    ],
)
def test_expensive_rewrites_install_every_cut_and_reconsider(backend, policy):
    model, margin = build(policy)
    opts = dict(backend=backend, solver="HIGHS")
    assert model.solve(**opts) == pytest.approx(2)
    first = model.solve_report
    (decision,) = first.promotion_decisions
    (estimate,) = decision.estimates
    assert decision.round_number == 2 and decision.remaining_solves == 3
    assert estimate.avoided_seconds > 0
    assert not decision.selected_atoms and not first.promotions
    assert first.robust_feasible and first.cut_pool_size == first.cuts_added == 2
    assert first.rounds == 3 and first.timing.promotion_seconds > 0
    if first.highs:
        assert first.highs.builds == 1
    margin.value = [1, -1]
    assert model.solve(**opts, cut_pool=CutPoolPolicy(max_retained=0)) == pytest.approx(
        1
    )
    (second,) = model.solve_report.promotion_decisions
    assert second.round_number == 1 and second.remaining_solves == 2
    assert second.estimates[0].avoided_seconds > estimate.avoided_seconds / 3
    assert model.solve_report.cuts_discarded == 2 and not model.exact_certificates
    assert first.promotion_decisions == (decision,)
    json.dumps(asdict(first), allow_nan=False)


@pytest.mark.parametrize("backend", ["persistent_highs", "cvxpy"])
def test_horizon_counts_only_verified_calls_and_allows_later_promotion(backend):
    model, c = build(solves=3)
    opts = dict(backend=backend, solver="HIGHS")
    c.value = [1, -1]
    assert model.solve(**opts) == pytest.approx(1)
    assert not model.solve_report.promotion_decisions
    c.value = [-1, 1]
    assert model.solve_master(**opts) == pytest.approx(2)
    with pytest.raises(RobustSolveError) as err:
        model.solve(**opts, max_rounds=1)
    assert not err.value.report.promotion_decisions
    with patch.object(model, "_install_exact", side_effect=ValueError("injected")):
        with pytest.raises(RobustSolveError) as err:
            model.solve(**opts)
    failed = err.value.report
    assert failed.status == "promotion_error" and not failed.promotions
    assert failed.promotion_decisions[0].selected_atoms == ("a",)
    assert failed.cut_pool_size == 1 and not model.exact_certificates
    assert model.solve(**opts) == pytest.approx(1)
    report = model.solve_report
    assert report.promotion_decisions == failed.promotion_decisions
    (decision,) = report.promotion_decisions
    assert decision.solve_number == 2 and decision.remaining_solves == 1
    assert report.promotions == (BudgetPromotion("a", 1, 2, 1),)
    assert report.robust_feasible and model.exact_certificates
    assert report.cut_pool_size == 0 and len(report.checks) == 1
    assert model.solve(**opts) == pytest.approx(1)
    assert not model.solve_report.promotion_decisions


def test_last_and_extra_solves_stay_on_cuts_even_with_free_rebuild():
    model, _ = build(solves=1)
    for i in (1, 2):
        assert model.solve(
            backend="persistent_highs", cut_pool=CutPoolPolicy(max_retained=0)
        ) == pytest.approx(2)
        report = model.solve_report
        assert report.robust_feasible and not report.promotions
        assert report.cuts_added == 2 and report.highs.builds == int(i == 1)
        assert len(report.promotion_decisions) == i
        for d in report.promotion_decisions:
            assert d.solve_number == i and d.remaining_solves == 0
            assert d.reason == "no remaining solves" and not d.selected_atoms


def test_policy_respects_selector_and_compiler_restrictions():
    selector = LPStrategySelector(full_limit=1, active_limit=1)
    model, _ = build(strategy_selector=selector)
    assert model.lp_selection.plan == "adaptive"
    assert model.solve(backend="persistent_highs") == pytest.approx(2)
    assert model.solve_report.promotion_decisions[0].selected_atoms == ("a",)
    for options in (dict(max_cone_score=0), dict(acceptable_labels=())):
        restricted, _ = build(**options)
        assert restricted.solve(backend="persistent_highs") == pytest.approx(2)
        assert restricted.solve_report.cuts_added == 2
        assert not restricted.solve_report.promotion_decisions


def test_row_cost_separates_mixed_batch_and_retains_the_other_cuts(monkeypatch):
    # A clock with one second per measured phase makes the comparison
    # deterministic. Only the smaller counterpart pays for itself.
    atoms = [
        BudgetedLinearAtom("small", np.zeros(5), [1, 1, 0, 0, 0], 1, 1),
        BudgetSupportAtom("large", 1, np.eye(5)[2:], np.zeros(3), np.zeros(5), 1),
    ]
    model, _ = build(
        replace(FREE, setup_seconds_per_auxiliary=0.75, max_batches=1),
        solves=2,
        atoms=atoms,
    )
    ticks = iter(range(10000))
    monkeypatch.setattr("residopt.compiler.perf_counter", lambda: next(ticks))
    assert model.solve(backend="persistent_highs") == pytest.approx(5)
    report = model.solve_report
    (decision,) = report.promotion_decisions
    assert decision.selected_atoms == report.promoted_atoms == ("small",)
    assert report.cuts_retired == 1 and report.cut_pool_size == 3
    assert all(cut.atom_id == "large" for cut in model._cuts.values())
    assert len(report.checks) == 2 and report.robust_feasible
    assert report.highs.builds == 2


def test_horizon_changes_choice_on_the_same_history():
    history = PromotionHistory(replace(FREE, rebuild_seconds=1), 4)
    history.observe_round(["a"], 0.5)
    assert history.decide(2, {"a": 3}).selected_atoms == ("a",)
    history.verified_solves += 1
    assert history.decide(1, {"a": 3}).selected_atoms == ()
    history.observe_round(["a"], 1)
    assert history.decide(2, {"a": 3}).selected_atoms == ("a",)


@pytest.mark.parametrize("backend", ["persistent_highs", "cvxpy"])
def test_signed_fractional_budgets_agree_with_exact_lp(backend):
    # The optimum can move between negative and positive exposures.
    atoms = [
        BudgetedLinearAtom("a", [0.2, 0.1, 0.2], [1, -2, 0.5], 1.5, 1),
        BudgetedLinearAtom("b", [0, 0.1, 0.2], [0, 1.2, 1.1], 0.75, 1),
    ]
    baseline, target = build(None, atoms=atoms)
    assert baseline.exact_certificates
    model, margin = build(atoms=atoms)
    promoted = set()
    for prices in ([2, -1, 0.1], [-1, 2, 0.1], [1, 2, 3], [3, 2, 1]):
        target.value = margin.value = prices
        expected = baseline.solve(solver="HIGHS", robust_tolerance=1e-6)
        assert model.solve(
            backend=backend, solver="HIGHS", robust_tolerance=1e-6
        ) == pytest.approx(expected, abs=1e-6)
        report = model.solve_report
        assert report.robust_feasible and report.max_residual <= 1e-6
        assert len(report.checks) == 2
        promoted.update(report.promoted_atoms)
    assert promoted
