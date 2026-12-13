"""Audit the cross-family experiment independently of machine timings."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks import promotion_families as study


@pytest.mark.parametrize("family", study.FAMILIES)
def test_matched_updates_have_fixed_robust_rows_and_feasible_witness(family):
    def generate(regime):
        return study.FAMILIES[family](
            np.random.default_rng(42), study.REGIMES[regime], 4
        )

    small, large = generate("small"), generate("large")
    for key in ("nominal", "losses", "limits", "balance"):
        np.testing.assert_array_equal(getattr(small, key), getattr(large, key))
    np.testing.assert_array_equal(small.costs[0], large.costs[0])
    if family == "routing":
        np.testing.assert_array_equal(small.costs, large.costs)
        np.testing.assert_array_equal(small.demands[0], large.demands[0])
        np.testing.assert_allclose(large.demands.sum(axis=1), 20)
        assert not np.array_equal(small.demands, large.demands)
    else:
        assert not np.array_equal(small.costs, large.costs)
    for data in (small, large):
        n = data.nominal.shape[1]
        for step, cost in enumerate(data.costs):
            if family == "blending":
                y = np.full(n, 1 / n)
            elif family == "routing":
                y = np.repeat(data.demands[step] / 8, 8)
            else:
                y = np.ones(n)
            assert data.audit(step, y, cost @ y) <= study.TOLERANCE


def test_audit_catches_fractional_budget_equality_bounds_and_objective():
    data = study.Instance(
        np.zeros((1, 4)),
        np.array([[2, 4, 3, 1]]),
        np.array([8.0]),
        np.ones((1, 4)),
        1.0,
        np.ones((1, 4)),
        np.array([[4.0]]),
    )
    y = np.ones(4)
    assert data.audit(0, y, 4) == 0
    # Nominal and the top two full deviations still fit at this limit.
    for bad in (
        replace(data, limits=np.array([7.9])),
        replace(data, upper=0.9),
        replace(data, demands=np.array([[3.9]])),
    ):
        with pytest.raises(RuntimeError, match="invalid solution"):
            bad.audit(0, y, 4)
    for bad_value in (3.99, np.nan, np.inf):
        with pytest.raises(RuntimeError, match="invalid solution"):
            data.audit(0, y, bad_value)


@pytest.mark.parametrize("family", study.FAMILIES)
def test_both_policies_against_full_counterpart(family, monkeypatch):
    # The main suite may already have initialized the HiGHS thread scheduler.
    monkeypatch.delitem(study.SOLVER, "threads", raising=False)
    data = study.FAMILIES[family](np.random.default_rng(5), 0.30, 5)
    expected = study.reference(data)
    for arm in study.ARMS:
        values, row = study.trial(arm, data)
        np.testing.assert_allclose(values, expected, rtol=0, atol=study.TOLERANCE)
        assert row["rounds"] >= row["solves"] == 5
        assert row["max_violation"] <= study.TOLERANCE
        assert row["columns"] >= row["promoted"] >= row["batches"]
        assert row["promoted"] >= row["later_promoted"]
        assert row["cuts"] >= row["final_cuts"] >= 0


@pytest.mark.parametrize("bad", [np.nan, 2 * study.TOLERANCE])
def test_shared_inputs_and_reject_disagreement_even_if_both_policies_agree(
    bad, monkeypatch
):
    seen = []

    def reference(data):
        seen.append(data)
        return [1.0, bad]

    def trial(arm, data):
        assert data is seen[0]
        seen.append(arm)
        return [1.0, 0.0], dict(arm=arm)

    monkeypatch.setattr(study, "reference", reference)
    monkeypatch.setattr(study, "trial", trial)
    with pytest.raises(RuntimeError, match="objective mismatch"):
        study.compare_one("staffing", "small", 19, reverse=True, solves=2)
    a, b = study.ARMS
    assert seen[1:] == [b, a, a, b] * 2


def test_summarize_uses_paired_medians_and_resamples_regimes_together(monkeypatch):
    monkeypatch.setattr(study, "SEEDS", 2)
    rows = []
    for index in range(study.SEEDS):
        for family, regime, seed in study.cases(index):
            # Cost ratios 2 and 1/2 for each LP, paired across update sizes.
            ratio = 2 if (regime == "large") == bool(index) else 0.5
            for repeat in range(study.REPEATS):
                for i, arm in enumerate(study.ARMS):
                    seconds = 10 * (index + 1)
                    if i:
                        seconds *= ratio if repeat else 100  # outlier
                    rows.append(
                        dict(
                            family=family,
                            regime=regime,
                            seed=seed,
                            repeat=repeat,
                            arm=arm,
                            position=(i + repeat + index) % 2,
                            solves=study.SOLVES,
                            total_seconds=seconds,
                            cold_seconds=1,
                            max_violation=0,
                            max_objective_spread=0,
                        )
                    )
    *cases, overall = study.summarize(study.paired_times(rows))
    assert len(cases) == 6
    for case in cases:
        assert case["wins"] == 1 and case["n"] == 2
        assert case["ratio"] == pytest.approx(1)
        assert case["low"] == pytest.approx(0.5) and case["high"] == pytest.approx(2)
    assert overall["wins"] == 6 and overall["n"] == 12
    assert overall["low"] == overall["high"] == pytest.approx(1)
    for invalid in [
        rows[1:],
        rows + [rows[0]],
        rows[8:],
        [dict(rows[0], position=1), *rows[1:]],
        [dict(rows[0], max_violation=np.nan), *rows[1:]],
        [dict(rows[0], total_seconds=np.inf), *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            study.paired_times(invalid)


@pytest.mark.parametrize("replication", [False, True])
def test_published_sample_is_complete_and_balanced(replication):
    root = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/budget"
    path = root / ("families_replication.csv" if replication else "families.csv")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    *groups, overall = study.summarize(study.paired_times(rows, replication))
    assert len(groups) == 6
    assert all(group["n"] == study.SEEDS for group in groups)
    assert overall["n"] == study.SEEDS * len(groups)
    with pytest.raises(ValueError, match="unexpected workload"):
        study.paired_times(rows, not replication)
