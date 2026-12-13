"""Reproduce the mixed workload study and check failure handling."""

import csv
from pathlib import Path

import pytest

from benchmarks import mixed_workloads as mixed


def test_published_mixed_workloads():
    training = mixed.saved("calibration")
    assert mixed.size_limit(training) == 14
    seen = {r["base_problem_id"] for r in training + mixed.saved("holdout")}
    path = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/mixed"
    with (path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16
    for (case, size), row in zip(mixed.cases(), rows, strict=True):
        # Compare recorded hashes together. Rebuilding the matrices with a
        # different BLAS can change their least significant bits.
        assert row["base_problem_id"] and row["base_problem_id"] not in seen
        seen.add(row["base_problem_id"])
        assert int(row["seed"]) == case.seed
        assert int(row["d"]) == case.d and int(row["solves"]) == size
        assert int(row["verified_solves"]) == 36 * size
        assert float(row["max_upper_bound"]) <= mixed.TOLERANCE
        assert float(row["max_objective_gap"]) <= 10 * mixed.TOLERANCE
        assert int(row["size_compiled"]) == (12 if case.d <= 14 else 8)
    assert sum(int(r["verified_solves"]) for r in rows) == 4032
    totals = [sum(float(r[name]) for r in rows) for name in mixed.strategies(14)]
    assert totals == pytest.approx(
        [7.031, 1.269, 1.588, 0.954, 1.146, 1.005], abs=0.0005
    )
    assert (
        sum(
            float(r["screen_selected"]) < min(float(r["full"]), float(r["lazy"]))
            for r in rows
        )
        == 10
    )
    assert max(
        float(r["screen_selected"]) / float(r["lazy"]) for r in rows
    ) == pytest.approx(4.32, abs=0.005)


def test_spectral_mixed_study_has_independent_verified_comparisons():
    path = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/spectral"
    with (path / "mixed.csv").open() as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for split in ("calibration", "holdout"):
        with (path / f"{split}.csv").open() as f:
            seen.update(r["base_problem_id"] for r in csv.DictReader(f))
    for (case, size), row in zip(mixed.cases(), rows, strict=True):
        assert row["base_problem_id"] and row["base_problem_id"] not in seen
        seen.add(row["base_problem_id"])
        assert int(row["seed"]) == case.seed
        assert int(row["verified_solves"]) == 25 * size
        assert float(row["max_upper_bound"]) <= mixed.TOLERANCE
        assert float(row["max_objective_gap"]) <= 10 * mixed.TOLERANCE
        assert int(row["spectral_compiled"]) == int(row["full_compiled"]) == case.m
        assert int(row["lazy_compiled"]) == 0
    totals = [
        sum(float(r[name]) for r in rows) for name in mixed.formulation_strategies()
    ]
    assert totals == pytest.approx([7.073, 0.712, 1.280, 0.706, 0.541], abs=0.0005)


@pytest.mark.parametrize("compare", [False, True])
def test_rotations_require_complete_verified_trials(compare):
    case = mixed.bench.Case("tiny", "mixed", 2, 4, 3, 2401)
    specs, targets = mixed.bench.instance_data(case, 2)
    arms = mixed.formulation_strategies() if compare else mixed.strategies(0)
    trials = mixed.measure(case, specs, targets, arms)

    def summarize(runs):
        return mixed.summarize(
            case, 2, mixed.study.problem_id(specs, targets), arms, runs
        )

    result = summarize(trials)
    assert result["verified_solves"] == 2 * len(arms) ** 2
    if compare:
        assert result["spectral_compiled"] == 3
    else:
        assert result["size_compiled"] == 0
    assert result["full_compiled"] == 3
    with pytest.raises(ValueError, match="rotation"):
        summarize(trials[:-1])
    with pytest.raises(ValueError, match="divergent"):
        summarize([*trials[:-1], dict(trials[-1], max_objective_gap=1)])
    with pytest.raises(ValueError, match="unverified"):
        summarize([*trials[:-1], dict(trials[-1], verified=False)])
    with pytest.raises(ValueError, match="template"):
        summarize([*trials[:-1], dict(trials[-1], quadratic_templates=[])])


def test_batching_comparison_requires_distinct_emissions():
    case = mixed.bench.Case("tiny", "mixed", 2, 4, 6, 2401)
    specs, targets = mixed.bench.instance_data(case, 2)
    arms = mixed.batching_strategies()
    trials = mixed.measure(case, specs, targets, arms)
    problem = mixed.study.problem_id(specs, targets)
    assert mixed.summarize(case, 2, problem, arms, trials)["verified_solves"] == 32
    next(t for t in trials if t["strategy"] == "full")["spectral_batches"] = ()
    with pytest.raises(ValueError, match="batch plan"):
        mixed.summarize(case, 2, problem, arms, trials)


def test_batched_mixed_results_match_protocol():
    path = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/batching"
    with (path / "mixed.csv").open() as f:
        rows = list(csv.DictReader(f))
    for (case, size), row in zip(mixed.cases(), rows, strict=True):
        assert int(row["seed"]) == case.seed
        assert int(row["verified_solves"]) == 16 * size
        assert float(row["max_upper_bound"]) <= mixed.TOLERANCE
        assert float(row["max_objective_gap"]) <= 10 * mixed.TOLERANCE
        assert int(row["full_compiled"]) == int(row["individual_compiled"]) == case.m
    totals = [sum(float(r[name]) for r in rows) for name in mixed.batching_strategies()]
    assert totals == pytest.approx([0.651, 0.701, 1.260, 0.518], abs=0.0005)
