"""Audit the fixed pre-solve rule without assuming a timing winner."""

from collections import Counter
import csv
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from benchmarks import initial_plan as bench


def test_decision_threshold_and_column_scaling():
    for m, n, limit in ((12, 48, 192), (10, 200, 400)):
        losses = np.zeros((m, n))
        losses.T.flat[: limit - m] = 1
        assert bench.choose(losses) == "full"
        losses.T.flat[limit - m] = 0.01
        assert bench.choose(losses) == "unlimited"
        assert bench.choose(losses[::-1, ::-1]) == "unlimited"


def test_experimental_balance_and_shared_seeds():
    cases = list(bench.cases())
    assert len(set(cases)) == len(cases) == 160
    seeds = {s for _, _, s in cases}
    assert len(seeds) == 60
    assert seeds.isdisjoint(s for _, _, s in bench.base.cases())
    for shape in bench.SHAPES:
        for regime in bench.study.REGIMES:
            orders = [
                order
                for f, r, s in cases
                if (f, r) == (shape, regime)
                for order in bench.orders(s)
            ]
            positions = Counter(pair for order in orders for pair in enumerate(order))
            adjacent = Counter(pair for order in orders for pair in pairwise(order))
            assert len(positions) == 100 and set(positions.values()) == {4}
            assert len(adjacent) == 90 and set(adjacent.values()) == {4}


@pytest.mark.parametrize("family", bench.NEW)
def test_matched_widths_and_robust_witness(family):
    seeds = {s for f, _, s in bench.cases() if f == family + "_narrow"}
    assert seeds == {s for f, _, s in bench.cases() if f == family + "_wide"}
    for seed in seeds:
        narrow, wide = (
            bench.generate(f"{family}_{w}", "large", seed) for w in ("narrow", "wide")
        )
        for key in ("nominal", "limits", "costs", "balance", "demands", "upper"):
            np.testing.assert_array_equal(getattr(narrow, key), getattr(wide, key))
        mask = narrow.losses != 0
        np.testing.assert_array_equal(narrow.losses[mask], wide.losses[mask])
        for data, width in ((narrow, 8), (wide, 24)):
            np.testing.assert_array_equal(np.count_nonzero(data.losses, axis=1), width)
            x = np.full(48, 1 / 48 if family == "allocation" else 0.25)
            for i, cost in enumerate(data.costs):
                assert data.audit(i, x, cost @ x) <= bench.study.TOLERANCE


@pytest.mark.parametrize("shape", bench.SHAPES)
def test_pilot_audits_and_selection(shape, monkeypatch):
    monkeypatch.delitem(bench.study.SOLVER, "threads", raising=False)
    monkeypatch.setattr(bench.study, "SOLVES", 3)
    data = bench.generate(shape, "large", 44)
    small = bench.generate(shape, "small", 44)
    for k in ("nominal", "limits", "losses", "balance"):
        np.testing.assert_array_equal(getattr(data, k), getattr(small, k))
    np.testing.assert_array_equal(data.costs[0], small.costs[0])
    if data.demands is not None:
        np.testing.assert_array_equal(data.demands[0], small.demands[0])
    rows = bench.compare_one(shape, "large", 44, pilot=True)
    assert {r["arm"] for r in rows} == set(bench.ARMS)
    for row in rows:
        bench.validate(row, data)
    result = next(r for r in rows if r["arm"] == "initial")
    full = shape == "routing" or shape.endswith("_narrow")
    assert result["selected"] == ("full" if full else "unlimited")


def test_bootstrap_retains_width_and_update_pairs():
    times = {}
    for key in bench.cases():
        shape, regime, seed = key
        direction = -1 if seed % 2 else 1
        if shape.endswith("_wide") or (
            shape in bench.base.FAMILIES and regime == "large"
        ):
            direction *= -1
        times[key] = {"initial": 2.0**direction, "full": 1.0}
    results = list(bench.contrast(times, "initial", "full"))
    assert [r["n"] for r in results[-3:]] == [80, 80, 160]
    for r in results[-3:]:
        assert r["ratio"] == pytest.approx(1)
        assert r["low"] == pytest.approx(1)
        assert r["high"] == pytest.approx(1)


def test_shared_choice_minimizes_paired_geometric_mean():
    times = {
        ("a", "small", 1): {"full": 1, "unlimited": 3},
        ("a", "large", 1): {"full": 10, "unlimited": 5},
        ("a", "small", 2): {"full": 4, "unlimited": 1},
        ("a", "large", 2): {"full": 2, "unlimited": 3},
    }
    bench.add_shared_choice(times)
    for (_, _, seed), p in times.items():
        assert p["best_shared"] == p["full" if seed == 1 else "unlimited"]


def test_validate_saved_measurements():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/benchmark_validation/budget/initial_plan.csv"
    )
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plans = bench.paired(rows)
    assert len(plans) == 160
    for (shape, _, _), p in plans.items():
        assert p["best_pair"] == min(p["full"], p["unlimited"])
        if shape == "routing":
            assert p["chosen_branch"] == p["full"]
            assert p["absolute_only"] == p["unlimited"]
        else:
            assert p["chosen_branch"] == p["absolute_only"]
    with pytest.raises(ValueError, match="missing trials"):
        bench.paired(rows[:-1])
    i = next(
        i
        for i, r in enumerate(rows)
        if r["arm"] == "initial" and r["selected"] == "unlimited"
    )
    for field, value, reason in (
        ("selected", "full", "initial decision"),
        ("decision_seconds", "0", "initial decision"),
        ("decision_seconds", "inf", "initial decision"),
        ("cuts", int(rows[i]["cuts"]) + 1, "different work"),
    ):
        changed = rows.copy()
        changed[i] = dict(rows[i], **{field: value})
        with pytest.raises(ValueError, match=reason):
            bench.paired(changed)
