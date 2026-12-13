"""Reproduce the published fit and check the benchmark's data boundaries."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import calibrate_selector as study, halm_repeated
from residopt import CalibratedSelector, Strategy, StrategyContext
from residopt.calibrated import _BATCH_COEFFICIENTS, _COEFFICIENTS, _SOCP_COEFFICIENTS

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/selector"


def saved(split, formulation="sdp"):
    directory = ROOT if formulation == "sdp" else ROOT.parent / "spectral"
    if formulation == "batch":
        directory = ROOT.parent / "batching"
    with (directory / f"{split}.csv").open() as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize(
    "formulation, coefficients, expected_correct, expected_excess",
    [
        ("sdp", _COEFFICIENTS, 119, 0.608),
        ("socp", _SOCP_COEFFICIENTS, 134, 0.00645),
        ("batch", _BATCH_COEFFICIENTS, 141, 0.00439),
    ],
)
def test_calibration_reproduces_packaged_coefficients_without_holdout(
    formulation, coefficients, expected_correct, expected_excess
):
    train, test = saved("calibration", formulation), saved("holdout", formulation)
    assert study._single_formulation(train + test) == (
        "socp" if formulation == "batch" else formulation
    )
    assert study.context(train[0]).batch_spectral == (formulation == "batch")
    ids = {r["base_problem_id"] for r in train}
    reserved = {r["base_problem_id"] for r in test}
    assert ids.isdisjoint(reserved)
    assert len(ids) == 36 and len(reserved) == 17
    assert len(train) == 144 and len(test) == 68
    assert sum(int(r["verified_solves"]) for r in train) == 4784
    assert sum(int(r["verified_solves"]) for r in test) == 4968
    for actual, expected in zip(study.fit(train), coefficients, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
    correct, excess = study.cross_validate(train)
    assert correct == expected_correct
    assert excess == pytest.approx(expected_excess, abs=0.001)
    study.check_splits()


@pytest.mark.parametrize(
    "formulation, correct, excess, default_excess, seconds",
    [
        ("sdp", 34, 0.463, 8.651, 9.976),
        ("socp", 38, 0.00661, 0.00661, 3.232),
        ("batch", 38, 0.000542, 0.000542, 3.002),
    ],
)
def test_holdout_choices_replay_from_pre_solve_features_and_match_measured_costs(
    formulation, correct, excess, default_excess, seconds
):
    rows = saved("holdout", formulation)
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
            )[0][:1],
            formulation=r.get("formulation", "sdp"),
        )[0]
        decision = selector(atom.describe(), ctx)
        assert decision.workload_estimate is not None
        assert (decision.strategy is Strategy.COMPILE) == bool(
            int(r["selected_compiled"])
        )
    metrics = study.holdout_metrics(rows)
    assert metrics["correct"] == correct and metrics["quadratic_choices"] == 40
    assert metrics["excess_seconds"] == pytest.approx(excess, abs=0.001)
    assert metrics["default_excess_seconds"] == pytest.approx(default_excess, abs=0.001)
    assert metrics["wall_seconds"]["selected"] == pytest.approx(seconds, abs=0.001)


def test_formulations_cannot_be_pooled_in_one_fit():
    with pytest.raises(ValueError, match="single quadratic formulation"):
        study.fit([saved("calibration")[0], saved("calibration", "socp")[1]])
    with pytest.raises(ValueError, match="batching policy"):
        study.fit([saved("calibration", "batch")[0], saved("calibration", "socp")[1]])


@pytest.mark.parametrize(
    "name,step,solves,expected",
    [
        ("startup", 1e-5, 2, Strategy.COMPILE),
        ("reuse", 1e-5, 30, Strategy.ORACLE),
        ("movement", 1e-3, 30, Strategy.COMPILE),
    ],
)
def test_replay_halm_decisions_without_access_to_holdout_timings(
    name, step, solves, expected
):
    rows = saved("halm", "batch")
    assert sum(int(r["repeats"]) * int(r["fits"]) for r in rows) == 5340
    source = "reuse" if name == "startup" else name
    train = [r for r in rows if r["case"] == source and int(r["seed"]) < 300]
    case = SimpleNamespace(stations=32, widths=(64, 64), step=step, fits=30)
    profile = halm_repeated.profile_from_rows(train, case, 1e-6)
    selector = CalibratedSelector(spectral_profile=profile)
    context = StrategyContext(2, None, solves, "CLARABEL", 1e-6, 131, True, (64, 64))
    atom = study.bench.make_atoms(
        study.bench.instance_data(
            study.bench.Case("test", "quadratic", 131, 64, 2, 17), 1
        )[0][:1]
    )[0]
    assert selector(atom.describe(), context).strategy is expected
    selected = [r for r in rows if r["case"] == name and r["method"] == "selected"]
    assert {int(r["seed"]) for r in selected} == set(range(300, 305))
    assert all((int(r["cuts"]) > 0) == (expected is Strategy.ORACLE) for r in selected)
    with pytest.raises(ValueError, match="invalid calibration"):
        halm_repeated.profile_from_rows([*train, selected[0]], case, 1e-6)
    with pytest.raises(ValueError, match="incomplete"):
        halm_repeated.profile_from_rows(train[:-1], case, 1e-6)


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
        dict(formulation="auto"),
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
        dict(quadratic_templates=[study.TEMPLATES["socp"]]),
    ):
        with pytest.raises(ValueError):
            study.paired_rows([*rows[:-1], dict(rows[-1], **changes)], "calibration")
    rows[0]["solves"][0]["checks"][0]["upper_bound"] = np.nan
    with pytest.raises(ValueError, match="invalid verification"):
        study.paired_rows(rows, "calibration")
