"""Audit the checkpoint experiment without assuming a timing winner."""

from collections import Counter
import csv
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from benchmarks import revisit as bench


def test_checkpoint_requires_future_solve_and_uses_demand_changes():
    costs = np.ones((3, 5))
    checkpoint = bench.Checkpoint("revisit")
    assert not checkpoint.decide(costs, None)
    assert checkpoint.decide(costs, np.array([[1.0], [1.01], [0.8]]))
    assert checkpoint.observed == pytest.approx(0.2)
    data = bench.study.routing(np.random.default_rng(42), 0.3, bench.PREFIX)
    with pytest.raises(ValueError, match="continuation"):
        bench.trial("revisit", data, record_sizes=True)


def test_balanced_design_with_four_paths_per_start():
    cases = list(bench.cases())
    assert len(set(cases)) == len(cases) == 288
    seeds = Counter(s for _, _, s in cases)
    assert len(seeds) == 72 and set(seeds.values()) == {4}
    assert set(seeds).isdisjoint(s for _, _, s in bench.initial.cases())
    for shape in bench.STRATA:
        for regime in bench.study.REGIMES:
            orders = [
                order
                for f, r, s in cases
                if (f, r) == (shape, regime)
                for order in bench.orders(s)
            ]
            positions = Counter(pair for order in orders for pair in enumerate(order))
            adjacent = Counter(pair for order in orders for pair in pairwise(order))
            assert len(positions) == 36 and set(positions.values()) == {8}
            assert len(adjacent) == 30 and set(adjacent.values()) == {8}


@pytest.mark.parametrize("family", bench.FAMILIES)
def test_matching_prefixes_and_continuations(family):
    seeds = {s for f, _, s in bench.cases() if bench.STRATA[f] == family}
    for seed in seeds:
        paths = {
            (a, b): bench.generate(f"{family}_{a}", b, seed)
            for a in bench.study.REGIMES
            for b in bench.study.REGIMES
        }
        start = paths["small", "small"]
        for (early, late), data in paths.items():
            for field in ("nominal", "losses", "limits", "balance"):
                np.testing.assert_array_equal(
                    getattr(start, field), getattr(data, field)
                )
            for field in ("costs", "demands"):
                x = getattr(data, field)
                if x is None:
                    continue
                np.testing.assert_array_equal(x[0], getattr(start, field)[0])
                np.testing.assert_array_equal(
                    x[:3], getattr(paths[early, "small"], field)[:3]
                )
                np.testing.assert_array_equal(
                    x[3:], getattr(paths["small", late], field)[3:]
                )
            x = data.demands if family == "routing" else data.costs
            for part, label in [(x[1:3], early), (x[3:], late)]:
                change = np.max(abs(part / x[0] - 1))
                assert 0 < change <= bench.study.REGIMES[label]
                assert (change > bench.THRESHOLD) == (label == "large")


@pytest.mark.parametrize("family", bench.FAMILIES)
def test_live_checkpoint_uses_only_history_and_matches_native_edits(
    family, monkeypatch
):
    monkeypatch.delitem(bench.study.SOLVER, "threads", raising=False)
    monkeypatch.setattr(bench.study, "SOLVES", 5)
    decide = bench.Checkpoint.decide
    seen = []

    def check(self, costs, demands):
        assert len(costs) == 3
        assert demands is None or len(demands) == 3
        seen.append(self.arm)
        return decide(self, costs, demands)

    monkeypatch.setattr(bench.Checkpoint, "decide", check)
    for early, late in (("small", "large"), ("large", "small")):
        shape = f"{family}_{early}"
        data = bench.generate(shape, late, 44)
        rows = bench.compare_one(shape, late, 44, pilot=True)
        assert sorted(seen) == sorted(bench.ARMS)
        for row in rows:
            bench.validate(row, data)
        seen.clear()
        plans = {r["arm"]: r for r in rows}
        delayed = plans["revisit"]
        assert bool(delayed["finish"]) == (early == "large")
        branch = plans["finish" if early == "large" else "unlimited"]
        for key in ("rows", "cols", "cuts", "rounds", "completed"):
            assert delayed[key] == branch[key]
        finish = plans["finish"]
        assert finish["prefix_promoted"] + finish["completed"] == len(data.losses)
        assert (
            finish["final_cuts"] == 0
            and finish["rounds"] == finish["prefix_rounds"] + 2
        )


def test_bootstrap_and_hindsight_keep_the_same_history():
    times = {}
    for key in bench.cases():
        shape, regime, seed = key
        sign = -1 if seed % 2 else 1
        if shape.endswith(regime):
            sign *= -1
        times[key] = dict(unlimited=1.0, finish=2.0**sign)
    results = list(bench.contrast(times, "finish", "unlimited"))
    for r in results:
        if r["regime"] == "all":
            assert r["ratio"] == r["low"] == r["high"] == pytest.approx(1)
    bench.add_bounds(times)
    assert sum(bench.reversals(times, 1.05).values()) == 144
    assert not bench.reversals(times, 2)
    for key, p in times.items():
        assert p["best_path"] == min(p["unlimited"], p["finish"])
        assert p["best_start"] == p["best_prefix"] == p["finish"]
    pairs = {
        ("one", "small", 2): dict(finish=1, unlimited=4),
        ("one", "large", 2): dict(finish=3, unlimited=1),
        ("two", "small", 2): dict(finish=4, unlimited=1),
        ("two", "large", 2): dict(finish=3, unlimited=1),
    }
    bench.add_bounds(pairs)
    for (shape, _, _), p in pairs.items():
        assert p["best_start"] == p["unlimited"]
        assert p["best_prefix"] == p["finish" if shape == "one" else "unlimited"]


def test_saved_paths_and_reject_corruption():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/benchmark_validation/budget/revisit.csv"
    )
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plans = bench.paired(rows)
    assert len(plans) == 288
    for (shape, _, _), p in plans.items():
        assert p["chosen"] == p["finish" if shape.endswith("_large") else "unlimited"]
    with pytest.raises(ValueError, match="missing trials"):
        bench.paired(rows[1:])
    i = next(
        i
        for i, r in enumerate(rows)
        if r["arm"] == "revisit" and int(r["completed"]) > 0
    )
    for field, value in (
        ("finish", 0),
        ("observed", "nan"),
        ("prefix_seconds", 0),
        ("checkpoint_seconds", 0),
        ("assembly_seconds", 0),
        ("prefix_promoted", -1),
        ("completed", 0),
        ("prefix_rounds", 0),
        ("prefix_events", "wrong"),
        ("rounds", int(rows[i]["rounds"]) + 1),
    ):
        changed = rows.copy()
        changed[i] = dict(rows[i], **{field: value})
        with pytest.raises(ValueError):
            bench.paired(changed)
