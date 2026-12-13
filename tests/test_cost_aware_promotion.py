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
        setup_seconds_per_auxiliary=0.25,
        solve_seconds_per_auxiliary=0.25,
        estimate_recurrence=False,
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
    assert estimate.cut_probability is None
    # Both cuts on solve one form one observation of active-solve time.
    # No completed post-activation updates yet, so use the initial rate.
    assert second.estimates[0].cut_probability == pytest.approx(1 / 6)
    assert second.estimates[0].avoided_seconds > estimate.avoided_seconds / 9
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
    history = PromotionHistory(
        replace(FREE, rebuild_seconds=1, estimate_recurrence=False), 4
    )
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


@pytest.mark.parametrize("bad", [None, "true", 1, np.bool_(False)])
def test_recurrence_flag_requires_boolean(bad):
    with pytest.raises(ValueError, match="estimate_recurrence"):
        replace(FREE, estimate_recurrence=bad)


def test_same_cost_per_active_solve_different_recurrence_changes_promotion():
    # Three cuts each. Only one row keeps needing cuts across updates.
    sizes = {"burst": 5, "repeat": 5}
    history = PromotionHistory(replace(FREE, setup_seconds_per_auxiliary=0.5), 8)
    for _ in range(3):
        history.observe_round(["burst"], 1)
    history.observe_round(["repeat"], 3)
    history.finish_solve(set(sizes))
    for _ in range(2):
        history.observe_round(["repeat"], 3)
        history.finish_solve({"repeat"})
    # Smoothed rates are 1/8 and 3/8. The elapsed-time rule
    # would promote both at costs of 2.5 each and savings of 3 and 9.
    decision = history.decide(1, sizes)
    burst, repeat = decision.estimates
    assert (burst.repeat_solves, burst.opportunities) == (0, 2)
    assert (repeat.repeat_solves, repeat.opportunities) == (2, 2)
    assert burst.cut_probability == pytest.approx(1 / 8)
    assert repeat.cut_probability == pytest.approx(3 / 8)
    assert burst.avoided_seconds == pytest.approx(1.5)
    assert repeat.avoided_seconds == pytest.approx(3 * (3 / 8) * 4)
    assert decision.selected_atoms == ("repeat",)
    assert history.decide(2, sizes) == replace(decision, round_number=2)


def test_recurrence_is_local_to_row_and_model_and_charges_width():
    sizes = {"a": 5, "b": 5, "wide": 45, "late": 5}
    history = PromotionHistory(replace(FREE, setup_seconds_per_auxiliary=0.1), 10)
    history.observe_round(["a", "b", "wide"], 3)
    history.finish_solve({"a", "b", "wide"})
    history.observe_round(["a", "wide"], 2)
    history.finish_solve({"a", "wide"})
    decision = history.decide(1, sizes)
    a, b, wide, late = decision.estimates
    assert a.cut_probability == wide.cut_probability == pytest.approx(2 / 7)
    assert a.avoided_seconds == wide.avoided_seconds == pytest.approx(2)
    assert a.expansion_seconds < wide.expansion_seconds
    assert b.cut_probability == pytest.approx(1 / 7)
    assert late.opportunities == 0 and late.cut_probability == pytest.approx(1 / 6)
    assert decision.selected_atoms == ("a", "b")
    other = PromotionHistory(FREE, 10)
    other.finish_solve(set())
    assert other.decide(1, sizes).estimates[0].cut_probability == pytest.approx(1 / 6)


def test_failed_attempt_does_not_add_observations_or_timing():
    history = PromotionHistory(FREE, 10)
    history.observe_master("persistent_highs", 1, rebuilt=False)
    history.observe_round(["a"], 3)
    history.finish_solve({"a"})
    expected = history.decide(1, {"a": 3})
    history.observe_round(["a"], 20)
    history.begin_solve()  # retry after failing to verify
    assert history.decide(1, {"a": 3}) == expected
    history.finish_solve(set())
    quiet = history.decide(1, {"a": 3}).estimates[0]
    assert quiet.opportunities == 1 and not quiet.repeat_solves
    assert quiet.cut_probability < expected.estimates[0].cut_probability
    history.observe_master("cvxpy", 5, rebuilt=False)
    after = history.decide(1, {"a": 3}).estimates[0]
    assert after.cut_probability == quiet.cut_probability
    assert after.avoided_seconds == 0


def test_recurrence_can_only_discount_avoided_work():
    history = PromotionHistory(FREE, 30)
    for _ in range(15):
        history.finish_solve(set())
    history.observe_round(["a"], 3)
    history.finish_solve({"a"})
    e = history.decide(1, {"a": 3}).estimates[0]
    assert e.avoided_seconds == pytest.approx(3 * 13 / 17)
    assert e.avoided_seconds < e.cut_probability * 13 * 3


@pytest.mark.parametrize("backend", ["persistent_highs", "cvxpy"])
def test_pruning_and_multiple_cuts_count_once_per_verified_solve(backend):
    model, margin = build(policy=replace(FREE, rebuild_seconds=1000), solves=8)
    options = dict(
        backend=backend, solver="HIGHS", cut_pool=CutPoolPolicy(max_retained=0)
    )
    assert model.solve(**options) == pytest.approx(2)
    assert model.solve_report.cuts_added == 2
    assert model.solve(**options) == pytest.approx(2)
    assert model.solve_report.cuts_added == 2
    assert all(
        d.estimates[0].opportunities == 0
        for d in model.solve_report.promotion_decisions
    )
    margin.value = [-1, -1]
    assert model.solve(**options) == pytest.approx(0)
    margin.value = [1, 1]
    model.solve_master(backend=backend, solver="HIGHS")
    with pytest.raises(RobustSolveError):
        model.solve(**options, max_rounds=2)
    assert model.solve(**options) == pytest.approx(2)
    assert model.solve_report.robust_feasible
    assert len(model.solve_report.promotion_decisions) == 2
    for d in model.solve_report.promotion_decisions:
        (e,) = d.estimates
        assert d.solve_number == 4
        assert (e.repeat_solves, e.opportunities) == (1, 2)
        assert e.cut_probability == pytest.approx(1 / 4)


def test_mixed_installation_supplies_activity_but_no_rebuild_credit():
    atoms = [
        BudgetedLinearAtom("a", np.zeros(4), [1, 1, 0, 0], 1, 1),
        BudgetedLinearAtom("b", np.zeros(4), [0, 0, 1, 1], 1, 1),
    ]
    model, margin = build(atoms=atoms, solves=5)
    opts = dict(backend="persistent_highs")
    margin.value = [1, -1, -1, -1]
    assert model.solve(**opts) == pytest.approx(1)
    margin.value = [-1, 1, 1, -1]
    assert model.solve(**opts) == pytest.approx(2)
    assert model.solve_report.promoted_atoms == ("a",)
    assert model.solve_report.cuts_added == 1
    margin.value = [-1, -1, -1, 1]
    assert model.solve(**opts) == pytest.approx(1)
    estimate = model.solve_report.promotion_decisions[0].estimates[0]
    assert estimate.atom_id == "b" and estimate.avoided_seconds == 0
    assert estimate.cut_probability == pytest.approx(1 / 6)
    assert model.solve_report.cuts_added == 1 and not model.solve_report.promotions
    # A paid, cut-only solve now provides evidence of recurrence.
    assert model.solve(**opts, cut_pool=CutPoolPolicy(max_retained=0)) == pytest.approx(
        1
    )
    estimate = model.solve_report.promotion_decisions[0].estimates[0]
    assert estimate.repeat_solves == estimate.opportunities == 1
    assert estimate.cut_probability == pytest.approx(2 / 7)
    assert model.solve_report.promoted_atoms == ("b",)
    assert model.exact_certificates and model.solve_report.robust_feasible
