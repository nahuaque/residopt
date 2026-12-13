"""Check paired inputs and validation independently of machine timings."""

from collections import Counter

import numpy as np
import pytest

from benchmarks import budgeted_linear as study


def test_selector_comparison_shares_inputs_and_balances_order(monkeypatch):
    seen = []

    def trial(arm, nominal, extra, cap, updates, **kwargs):
        assert kwargs == dict(backend="persistent_highs", track_promotion=True)
        if nominal.shape == (8, 10):
            seen.append((nominal, extra, cap, updates))
            assert updates.shape == (3, 10)
            assert np.count_nonzero(extra, axis=1).tolist() == [4, 8] * 4
        return [1.0] * len(updates), dict(arm=arm, total_seconds=1.0)

    monkeypatch.setattr(study, "trial", trial)
    arms = study.SELECTOR_ARMS
    cases = {"toy": (8, 10, (4, 8), True, 0.1, 3)}
    rows = study.compare_plans(arms, cases, 700)
    assert len(rows) == len(seen) == 50
    for i in range(len(arms)):
        assert Counter(r["arm"] for r in rows[i::5]) == {arm: 2 for arm in arms}
    for i in range(0, len(rows), 5):
        assert {r["seed"] for r in rows[i : i + 5]} == {700 + i // 5}
        assert {r["max_objective_spread"] for r in rows[i : i + 5]} == {0.0}
        for data in seen[i : i + 5]:
            assert all(a is b for a, b in zip(seen[i], data, strict=True))


@pytest.mark.parametrize("bad", [np.nan, 2 * study.TOLERANCE])
def test_selector_comparison_rejects_bad_later_updates(monkeypatch, bad):
    def trial(arm, *args, **kwargs):
        return [1.0, bad if arm == "selector" else 0.0], dict(
            arm=arm, total_seconds=1.0
        )

    monkeypatch.setattr(study, "trial", trial)
    with pytest.raises(RuntimeError, match="objective mismatch for toy seed 700"):
        study.compare_plans(study.SELECTOR_ARMS, {"toy": (8, 10, 4, True, 0.1, 2)}, 700)


@pytest.mark.parametrize("case", list(study.SELECTOR_CASES))
def test_default_policy_covers_the_measured_workloads(case, monkeypatch):
    # Avoid changing the process-wide HiGHS thread count in the test suite.
    monkeypatch.setattr(
        study, "SOLVER", {k: v for k, v in study.SOLVER.items() if k != "threads"}
    )
    m, n, widths, crowded, spread, solves = study.SELECTOR_CASES[case]
    data = study.instance(
        9600, crowded, spread=spread, m=m, n=n, widths=widths, solves=solves
    )
    objectives, row = study.trial("selector", *data, backend="persistent_highs")
    assert len(objectives) == solves
    expected = {
        "small": "full",
        "few": "screened",
        "crowded": "screened",
        "wide_few": "screened",
        "wide": "adaptive",
        "wide_shifting": "adaptive",
        "mixed": "adaptive",
        "single": "cuts",
    }
    assert row["selected"] == expected[case]
    assert row["max_violation"] <= study.TOLERANCE
    if case == "mixed":
        assert 0 < row["compiled"] < row["active"]
        assert row["compiled_aux"] == row["compiled"] * 7


def test_cost_comparison_audits_horizon_builds_and_freeze(monkeypatch):
    monkeypatch.setattr(
        study, "SOLVER", {k: v for k, v in study.SOLVER.items() if k != "threads"}
    )
    data = study.instance(9800, True, m=16, n=12, widths=(4, 8), spread=0.35, solves=4)
    values = []
    for arm in study.COST_ARMS:
        objectives, row = study.trial(
            arm, *data, backend="persistent_highs", track_cost=True
        )
        values.append(objectives)
        assert row["solves"] == len(objectives) == 4
        assert row["builds"] == row["promotion_batches"] + 1
        assert row["later_batches"] <= row["later_promoted"] <= row["promoted"]
        if arm == "frozen":
            assert row["later_promoted"] == 0
        if arm == "cost_aware":
            assert row["candidates"] >= row["decisions"] > 0
            assert row["promoted"] <= row["candidates"]
    assert np.ptp(values, axis=0).max() <= study.TOLERANCE


def test_recurrence_audit_counts_future_solves_and_excludes_compiled_rows():
    # The control promotes 2. Row 0 has a burst on update 2, then no new
    # cuts. Row 1 receives two more cuts in a single future solve.
    traces = {
        "adaptive": [
            (("2",), ("0", "1")),
            ((), ("0", "1", "0", "0", "1")),
            ((), ("0", "1", "0", "0", "1", "1", "1")),
        ],
        "recurrence": [((), ()), (("0", "1", "2"), ()), ((), ())],
    }
    rows = [
        dict(arm="adaptive", later_promoted=0),
        dict(arm="recurrence", later_promoted=3),
    ]
    study._audit_recurrence(rows, traces, np.ones((3, 5)))
    control, treatment = rows
    assert treatment["observable"] == 2 and treatment["no_future_cuts"] == 1
    assert treatment["later_aux"] == 18
    assert treatment["forecasts"] is None
    assert control["forecasts"] == 2
    assert control["empirical_error"] == 1
    assert control["recurrence_error"] == pytest.approx(1 / 6 + 5 / 6)


def test_forecast_does_not_use_current_or_future_hits():
    # Only one repeat to score. Its two same-solve cuts do not enter
    # either prediction. The last update stays quiet.
    path = [Counter({"0": 1}), Counter({"0": 3}), Counter({"0": 3})]
    errors = study._forecast_errors(path, [7], set())
    assert errors["forecasts"] == 1
    assert errors["recurrence_error"] == pytest.approx(1 / 6)
    assert errors["fixed_error"] == pytest.approx(1 / 6)
    assert errors["empirical_error"] == 1


def test_recurrence_comparison_has_matching_inputs_and_checked_decisions(monkeypatch):
    monkeypatch.setattr(
        study, "SOLVER", {k: v for k, v in study.SOLVER.items() if k != "threads"}
    )
    cases = {"toy": (12, 12, (4, 8), True, 0.35, 4)}
    rows = study.compare_plans(study.RECURRENCE_ARMS, cases, 720)
    assert len(rows) == 18
    for i in range(3):
        assert Counter(r["arm"] for r in rows[i::3]) == {
            a: 2 for a in study.RECURRENCE_ARMS
        }
    for r in rows:
        assert r["no_future_cuts"] <= r["observable"] <= r["later_promoted"]
        assert r["later_aux"] >= r["later_promoted"] * 5
        assert r["builds"] == 1 + r["promotion_batches"]
        assert r["max_objective_spread"] <= study.TOLERANCE
