"""Check the matched eight-policy comparison without depending on wall times."""

from collections import Counter
import csv
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from benchmarks import enforcement as bench

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/budget"


def test_balanced_orders_and_distinct_starting_problems():
    cases = list(bench.cases())
    assert len(set(cases)) == len(cases) == 128
    assert len({seed for _, _, seed in cases}) == 64
    for family in bench.FAMILIES:
        for regime in bench.study.REGIMES:
            positions = Counter()
            adjacent = Counter()
            for f, r, seed in cases:
                if (f, r) != (family, regime):
                    continue
                orders = list(bench.orders(seed))
                assert len(set(orders)) == 4
                for arm in bench.ARMS:
                    assert sum(order.index(arm) for order in orders) == 14
                for order in orders:
                    positions.update(enumerate(order))
                    adjacent.update(pairwise(order))
            assert len(positions) == 64 and set(positions.values()) == {8}
            assert len(adjacent) == 56 and set(adjacent.values()) == {8}


@pytest.mark.parametrize("family", bench.FAMILIES)
def test_all_plans_match_reference_on_pilot(family, monkeypatch):
    study = bench.study
    monkeypatch.delitem(study.SOLVER, "threads", raising=False)
    monkeypatch.setattr(study, "SOLVES", 3)
    small, large = (bench.generate(family, r, 45) for r in study.REGIMES)
    for attr in ("nominal", "losses", "limits", "balance"):
        np.testing.assert_array_equal(getattr(small, attr), getattr(large, attr))
    np.testing.assert_array_equal(small.costs[0], large.costs[0])
    if small.demands is not None:
        np.testing.assert_array_equal(small.demands[0], large.demands[0])
    rows = bench.compare_one(family, "large", 45, pilot=True)
    assert {r["arm"] for r in rows} == set(bench.ARMS)
    for row in rows:
        bench.validate_trial(row, large)


def test_reference_mismatch_and_unmatched_freeze(monkeypatch):
    monkeypatch.setattr(bench.study, "reference", lambda data: [1.0, 2.0])

    def trial(arm, data, *, record_sizes):
        return [1.0, 2.1], dict(first_promotions="")

    monkeypatch.setattr(bench.study, "trial", trial)
    with pytest.raises(RuntimeError, match="objective mismatch"):
        bench.compare_one("production", "large", 45, pilot=True)

    def unmatched(arm, data, *, record_sizes):
        return [1.0, 2.0], dict(first_promotions="1@2" if arm == "unlimited" else "")

    monkeypatch.setattr(bench.study, "trial", unmatched)
    with pytest.raises(RuntimeError, match="unmatched first"):
        bench.compare_one("production", "large", 45, pilot=True)


def test_resample_update_sizes_together():
    times = {
        key: {"unlimited": 2 if key[1] == "small" else 0.5, "cuts": 1}
        for key in bench.cases()
    }
    results = list(bench.contrast(times, "unlimited", "cuts"))
    assert len(results) == 13
    for row in results:
        if row["regime"] == "both":
            assert row["ratio"] == pytest.approx(1)
            assert row["low"] == row["high"] == pytest.approx(1)
            assert row["wins"] * 2 == row["n"]


def test_saved_pairs_and_per_sequence_hindsight():
    with (ROOT / "enforcement.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = bench.paired(rows)
    assert len(times) == 128
    for key, plans in times.items():
        assert plans["best_fixed"] == min(plans[a] for a in bench.FIXED)
    first = rows[:32]
    key = first[0]["family"], first[0]["regime"], int(first[0]["seed"])
    for arm in bench.ARMS:
        assert times[key][arm] == median(
            float(r["total_seconds"]) for r in first if r["arm"] == arm
        )
    for broken in (rows[1:], rows + [rows[0]]):
        with pytest.raises(ValueError):
            bench.paired(broken)
    for field, value in (
        ("position", 100),
        ("total_seconds", "nan"),
        ("max_violation", "inf"),
        ("max_objective_spread", 1),
        ("rows", "1"),
        ("cols", ""),
        ("rounds", 0),
    ):
        with pytest.raises(ValueError):
            bench.paired([dict(rows[0], **{field: value}), *rows[1:]])
    bad = next(
        r for r in rows if r["arm"] == "frozen" and "@3" in r["first_promotions"]
    )
    bad["first_promotions"] = bad["first_promotions"].replace("@3", "@2")
    with pytest.raises(ValueError, match="unmatched first"):
        bench.paired(rows)
    bad["first_promotions"] = bad["first_promotions"].replace("@2", "@0")
    with pytest.raises(ValueError, match="invalid trial"):
        bench.paired(rows)


def test_saved_memory_replays():
    with (ROOT / "enforcement_memory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(bench.FAMILIES) * len(bench.ARMS)
    assert {(r["family"], r["arm"]) for r in rows} == {
        (f, a) for f in bench.FAMILIES for a in bench.ARMS
    }
    for r in rows:
        assert 0 < int(r["start_bytes"]) <= int(r["peak_bytes"])
        assert 0 <= float(r["max_violation"]) <= bench.study.TOLERANCE
        assert 0 <= float(r["max_objective_error"]) <= bench.study.TOLERANCE
