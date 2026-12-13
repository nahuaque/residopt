"""Direct master forecasts and interventions, independent of timing speedups."""

import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from benchmarks import master_solves as bench
from residopt import (
    BudgetedLinearAtom,
    CostAwarePromotionPolicy,
    CutPoolPolicy,
    ResidualCompiler,
    RobustSolveError,
)
from residopt._promotion import PromotionHistory

FREE = CostAwarePromotionPolicy(
    estimate_master_solves=True,
    incremental_highs=True,
    rebuild_seconds=0,
    setup_seconds_per_auxiliary=0,
    solve_seconds_per_auxiliary=0,
)


@pytest.mark.parametrize("bad", [None, "true", 1, np.bool_(False)])
def test_master_flag_is_opt_in_and_requires_recurrence(bad):
    assert not CostAwarePromotionPolicy().estimate_master_solves
    with pytest.raises(ValueError, match="estimate_master_solves"):
        replace(FREE, estimate_master_solves=bad)
    with pytest.raises(ValueError, match="estimate_recurrence"):
        replace(FREE, estimate_recurrence=False)


def test_shared_rounds_and_other_cuts_discount_batch_credit():
    h = PromotionHistory(FREE, 7)
    h.observe_round(["a", "b"], 2, master_seconds=0.5)
    d = h.decide(2, {"a": 3, "b": 3}, other_cuts=("other",))
    # Six future solves. Both candidates are two cuts deep including
    # their pending violation. A third row can also need the first round.
    both = 1 - (5 / 6) ** 2
    assert d.predicted_master_solves == pytest.approx(6 * (1 - (5 / 6) ** 3 + both))
    assert d.avoided_master_solves == pytest.approx(6 * both * (1 + 5 / 6))
    assert d.proposed_atoms == d.selected_atoms == ("a", "b")
    assert d.seconds_per_round == 2
    assert sum(e.avoided_seconds for e in d.estimates) == pytest.approx(
        2 * d.avoided_master_solves
    )
    assert all(e.cut_probability == pytest.approx(1 / 6) for e in d.estimates)
    assert h.decide(2, {"a": 3, "b": 3}, other_cuts=("other",)) == d
    assert h.verified_solves == 0
    bench.check_decision(d)
    json.dumps(asdict(d), allow_nan=False)


def test_batch_can_pay_when_neither_singleton_does_and_ties_stay_deferred():
    # A shared round is less likely to disappear if a second row remains.
    # Each candidate alone saves 5/3 rounds, together they save 11/3.
    h = PromotionHistory(replace(FREE, setup_seconds_per_auxiliary=0.6), 7)
    h.observe_round(["a", "b"], 1)
    assert not h.decide(2, {"a": 3}, other_cuts=("b",)).selected_atoms
    assert h.decide(2, {"a": 3, "b": 3}).selected_atoms == ("a", "b")
    h = PromotionHistory(replace(FREE, rebuild_seconds=2), 7)
    h.observe_round(["a"], 1)
    d = h.decide(2, {"a": 3})
    assert d.avoided_master_solves == pytest.approx(2)
    assert d.proposed_atoms == ("a",) and not d.selected_atoms


def test_partial_batch_keeps_input_order_and_only_charges_incremental_cost():
    h = PromotionHistory(
        replace(FREE, setup_seconds_per_auxiliary=0.2, rebuild_seconds=None), 7
    )
    h.observe_master("persistent_highs", 1.3, rebuilt=False)
    h.observe_round(["wide", "a", "b"], 1, master_seconds=0.8)
    d = h.decide(2, {"wide": 40, "a": 4, "b": 2})
    assert d.rebuild_seconds == pytest.approx(0.5)
    assert d.proposed_atoms == d.selected_atoms == ("a", "b")
    assert d.avoided_master_solves == pytest.approx(12 * (1 - (5 / 6) ** 2) * 5 / 6)
    bench.check_decision(d)
    h.observe_master("persistent_highs", 0.4, rebuilt=True)
    assert h.decide(2, {"a": 4}).rebuild_seconds == 0


def test_verified_depth_and_backend_price_lifetimes():
    h = PromotionHistory(FREE, 10)
    h.observe_master("persistent_highs", 1, rebuilt=False)
    h.observe_round(["a", "removed"], 3)
    h.observe_mixed(["a"])
    h.finish_solve({"a"}, deferred={"a"})
    h.finish_solve(set())
    d = h.decide(1, {"a": 3})
    # Seven future solves, 1/7 activation. Of the two observations
    # (depth two, and now one), only the first needed a second master.
    assert d.predicted_master_solves == d.avoided_master_solves == pytest.approx(1.5)
    assert d.seconds_per_round == 3
    assert d.estimates[0].opportunities == 1
    h.observe_round(["a"], 100)
    h.begin_solve()  # failed attempt
    assert h.decide(1, {"a": 3}) == d
    h.observe_master("cvxpy", 1, rebuilt=False)
    switched = h.decide(1, {"a": 3})
    assert switched.predicted_master_solves == d.predicted_master_solves
    assert not switched.seconds_per_round and not switched.selected_atoms
    h.observe_round(["a"], 2)
    assert h.decide(2, {"a": 3}).seconds_per_round == 2


@pytest.mark.parametrize("backend", ["persistent_highs", "cvxpy"])
def test_failed_attempt_pruning_and_horizon_preserve_robust_solution(backend):
    x = cp.Variable(2, nonneg=True)
    model = ResidualCompiler(
        budget_promotion=FREE, expected_resolves=2
    ).compile_problem(
        x=x,
        objective=cp.sum(x),
        minimize=False,
        base_constraints=[x <= 2],
        atoms=[BudgetedLinearAtom("a", [0, 0], [1, 1], 1, 1)],
    )
    opts = dict(backend=backend, solver="HIGHS", cut_pool=CutPoolPolicy(max_retained=0))
    with pytest.raises(RobustSolveError):
        model.solve(**opts, max_rounds=2)
    assert model._promotion_history.verified_solves == 0
    # The first failed attempt left a real cut, but no price. A single
    # new cut-only round supplies timing evidence for the next decision.
    assert model.solve(**opts) == pytest.approx(2)
    report = model.solve_report
    assert report.robust_feasible and report.promoted_atoms == ("a",)
    first, second = report.promotion_decisions
    assert first.seconds_per_round == 0 and not first.selected_atoms
    assert second.solve_number == 1 and second.remaining_solves == 1
    assert second.selected_atoms == ("a",)
    assert model.exact_certificates and len(report.checks) == 1
    if report.highs:
        assert report.highs.promotion_updates == 1
    assert model.solve(**opts) == pytest.approx(2)


def test_no_future_update_or_extra_solve_has_any_round_credit():
    h = PromotionHistory(FREE, 1)
    for _ in range(2):
        h.observe_round(["a"], 3)
        d = h.decide(2, {"a": 3})
        assert d.avoided_master_solves == d.predicted_master_solves == 0
        assert not d.selected_atoms and d.reason == "no remaining solves"
        h.finish_solve({"a"})


def test_failed_update_does_not_change_shared_master_price():
    h = PromotionHistory(replace(FREE, rebuild_seconds=None), 8)
    h.observe_master("persistent_highs", 2, rebuilt=False)
    h.observe_round(["a"], 1.5, master_seconds=0.5)
    h.finish_solve({"a"})
    expected = h.decide(1, {"a": 3})
    assert expected.rebuild_seconds == 1.5
    h.observe_master("persistent_highs", 9, rebuilt=True)
    h.observe_round(["b"], 5, master_seconds=3)
    h.begin_solve()
    assert h.decide(1, {"a": 3}) == expected


def test_timed_balances_all_orders_and_checks_later_reference(monkeypatch):
    seen = []
    data = object()

    def trial(arm, problem, *, trace):
        assert problem is data
        seen.append(arm)
        return [1.0, 2.0], dict(arm=arm)

    monkeypatch.setattr(bench.study, "trial", trial)
    rows = bench.timed(data, 7, [1.0, 2.0])
    assert len(rows) == len(seen) == 18
    assert {tuple(seen[i : i + 3]) for i in range(0, 18, 3)} == set(bench.ORDERS)
    with pytest.raises(RuntimeError, match="objective mismatch"):
        bench.timed(data, 7, [1.0, 2.1])


def test_replay_only_credits_updates_after_one_forced_batch(monkeypatch):
    # Repeated violation on solve two, then fresh scenarios on later
    # updates. Both paths need the same immediate follow-up master.
    monkeypatch.delitem(bench.study.SOLVER, "threads", raising=False)
    data = bench.study.Instance(
        np.zeros((1, 5)),
        np.ones((1, 5)),
        np.ones(1),
        np.ones((5, 5)) - 2 * np.eye(5),
        2.0,
    )
    with patch.object(bench.study, "CostAwarePromotionPolicy", return_value=FREE):
        (row,) = bench.audit(data, 0, bench.study.reference(data))
    assert row["solve"] == 2 and row["batch"] == "0"
    assert row["cuts_only"] == row["avoided"] == 3
    assert row["promoted"] == 0 and row["forecast"] == pytest.approx(0.5)


@pytest.mark.parametrize("replication", [False, True])
def test_saved_experiments_match_and_reject_missing_or_invalid_rows(replication):
    root = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/budget"
    suffix = "_replication.csv" if replication else ".csv"
    with (root / ("master_solves" + suffix)).open() as f:
        rows = list(csv.DictReader(f))
    times = bench.paired(rows, replication)
    assert len(times) == 96 and all(set(t) == set(bench.ARMS) for t in times.values())
    for bad in [
        rows[1:],
        rows + [rows[0]],
        [dict(rows[0], position=5), *rows[1:]],
        [dict(rows[0], total_seconds="nan"), *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            bench.paired(bad, replication)
    with (root / ("master_solves_audit" + suffix)).open() as f:
        audits = list(csv.DictReader(f))
    predicted, actual = bench.score_audit(audits, replication)
    assert 0 < len(predicted) == len(actual) <= len(times)
    with pytest.raises(ValueError, match="missing replay"):
        bench.score_audit(audits[1:], replication)
    next(r for r in audits if r["batch"])["avoided"] = "999"
    with pytest.raises(ValueError, match="invalid intervention"):
        bench.score_audit(audits, replication)
