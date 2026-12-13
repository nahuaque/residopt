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
