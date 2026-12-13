"""Reproduce the published fit and check the benchmark's data boundaries."""

import csv
from pathlib import Path

import numpy as np
import pytest

from benchmarks import calibrate_selector as study
from residopt import CalibratedSelector, Strategy
from residopt.calibrated import _COEFFICIENTS

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/selector"


def saved(split):
    with (ROOT / f"{split}.csv").open() as f:
        return list(csv.DictReader(f))


def test_calibration_reproduces_packaged_coefficients_without_holdout():
    train, test = saved("calibration"), saved("holdout")
    ids = {r["base_problem_id"] for r in train}
    reserved = {r["base_problem_id"] for r in test}
    assert ids.isdisjoint(reserved)
    assert len(ids) == 36 and len(reserved) == 17
    assert len(train) == 144 and len(test) == 68
    assert sum(int(r["verified_solves"]) for r in train) == 4784
    assert sum(int(r["verified_solves"]) for r in test) == 4968
    for actual, expected in zip(study.fit(train), _COEFFICIENTS, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
    correct, excess = study.cross_validate(train)
    assert correct == 119
    assert excess == pytest.approx(0.608, abs=0.001)
    study.check_splits()


def test_holdout_choices_replay_from_pre_solve_features_and_match_measured_costs():
    rows = saved("holdout")
    selector = CalibratedSelector()
    for r in rows:
        ctx = study.context(r)
        assert float(r["max_upper_bound"]) <= ctx.robust_tolerance
        assert float(r["max_objective_gap"]) <= 10 * ctx.robust_tolerance
        if r["family"] != "quadratic":
            continue
        atom = study.bench.make_atoms(
            study.bench.instance_data(
                study.bench.Case(
                    "replay",
                    "quadratic",
                    ctx.decision_dimension,
                    int(r["d"]),
                    ctx.atom_count,
                    1,
                ),
                1,
            )[0][:1]
        )[0]
        decision = selector(atom.describe(), ctx)
        assert decision.workload_estimate is not None
        assert (decision.strategy is Strategy.COMPILE) == bool(
            int(r["selected_compiled"])
        )
    metrics = study.holdout_metrics(rows)
    assert metrics["correct"] == 34 and metrics["quadratic_choices"] == 40
    assert metrics["excess_seconds"] == pytest.approx(0.463, abs=0.001)
    assert metrics["default_excess_seconds"] == pytest.approx(8.651, abs=0.001)
    assert metrics["wall_seconds"]["selected"] == pytest.approx(9.976, abs=0.001)


@pytest.mark.parametrize(
    "changes",
    [
        dict(verified_solves=0),
        dict(max_upper_bound=1),
        dict(max_objective_gap="nan"),
        dict(active_fraction="nan"),
        dict(oracle_first="inf"),
        dict(compiled_later=0),
        dict(compiled_seconds=1000),
        dict(workload_size=1),
        dict(solver="SCS"),
    ],
)
def test_fit_rejects_unverified_or_inconsistent_measurements(changes):
    row = saved("calibration")[0]
    with pytest.raises(ValueError):
        study.fit([dict(row, **changes)])


def test_failed_incomplete_and_duplicate_trials_are_not_fit(monkeypatch):
    example = study.bench.Case("tiny", "quadratic", 1, 4, 1, 152, tight_fraction=1)
    monkeypatch.setattr(study, "cases", lambda split: [(example, 2)])
    with pytest.raises(ValueError, match="repeated base problem"):
        study.check_splits()
    rows = [
        row for tol in study.TOLERANCES for row in study.measure("calibration", tol)
    ]
    pairs = study.paired_rows(rows, "calibration")
    assert len(pairs) == 4
    assert all(r["verified_solves"] == 8 for r in pairs)
    with pytest.raises(ValueError, match="duplicate training"):
        study.fit([pairs[0], pairs[0]])
    with pytest.raises(ValueError, match="duplicate trial"):
        study.paired_rows([*rows, rows[0]], "calibration")
    with pytest.raises(ValueError, match="incomplete comparison"):
        study.paired_rows(rows[1:], "calibration")
    for changes in (
        dict(verified=False),
        dict(base_problem_id="another"),
        dict(objectives=[0, 999]),
        dict(solver="SCS"),
        dict(warm_seconds=0),
    ):
        with pytest.raises(ValueError):
            study.paired_rows([*rows[:-1], dict(rows[-1], **changes)], "calibration")
    rows[0]["solves"][0]["checks"][0]["upper_bound"] = np.nan
    with pytest.raises(ValueError, match="invalid verification"):
        study.paired_rows(rows, "calibration")
