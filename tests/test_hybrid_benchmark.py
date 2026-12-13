import json

import numpy as np
import pytest

from benchmarks.hybrid_solver import (
    CASES,
    Case,
    add_agreement_checks,
    instance_data,
    main,
    make_atoms,
    run_suite,
    run_trial,
    summarize,
)


@pytest.mark.parametrize("case", [case for suite in CASES.values() for case in suite])
def test_extending_workload_preserves_atoms_and_target_prefix(case):
    long_specs, long_targets = instance_data(case, 5)
    for size in (1, 3):
        specs, targets = instance_data(case, size)
        np.testing.assert_array_equal(targets, long_targets[:size])
        for (family, data), (other, expected) in zip(specs, long_specs, strict=True):
            assert family == other
            assert data.keys() == expected.keys()
            for name in data:
                np.testing.assert_array_equal(data[name], expected[name])


def test_deterministic_workload_has_fresh_unprepared_atoms():
    case = Case("tiny", "mixed", 2, 3, 3, 987)
    specifications, targets = instance_data(case, 2)
    again, repeated_targets = instance_data(case, 2)
    for actual, expected in zip(targets, repeated_targets, strict=True):
        np.testing.assert_array_equal(actual, expected)
    first, second = make_atoms(specifications), make_atoms(again)
    first[0].oracle(targets[0])
    for a, b in zip(first, second, strict=True):
        assert a is not b
        assert "_ellipsoid_factor" not in b.__dict__
        assert "_quadratic_ball" not in b.__dict__
        np.testing.assert_array_equal(a.S, b.S)
        assert not np.shares_memory(a.S, b.S)


def test_all_strategies_use_verified_solves_and_agree():
    result = run_suite(
        [Case("tiny", "mixed", 2, 3, 3, 987)],
        repeats=1,
        workload_size=2,
        tolerance=1e-7,
    )
    assert len(result["rows"]) == 3
    for row in result["rows"]:
        assert row["verified"]
        assert len(row["solves"]) == 2
        assert row["max_objective_gap"] < 1e-4
        assert row["max_solution_gap"] < 1e-3
        for report in row["solves"]:
            assert report["status"] == "verified"
            assert len(report["checks"]) == 3
            assert max(check["upper_bound"] for check in report["checks"]) <= 1e-7
            assert report["timing"]["final_verification_seconds"] > 0
            assert all(stat["calls"] >= 1 for stat in report["oracle_stats"])
    full, oracle, hybrid = result["rows"]
    assert full["initial_compiled"] == 3
    assert oracle["initial_compiled"] == 0
    assert hybrid["compilation"]["screening_oracle_seconds"] > 0
    assert all(summary["verified_trials"] == 1 for summary in result["summary"])
    json.dumps(result, allow_nan=False)


def test_recovery_is_visible_in_timing_and_only_paid_once():
    case = CASES["recovery"][0]
    specifications, targets = instance_data(case, 2)
    row = run_trial(
        case, specifications, targets, "hybrid", 0, solver="CLARABEL", tolerance=1e-5
    )
    assert row["verified"]
    assert row["screening_status"] == "unbounded"
    assert row["compilation"]["nominal_solve_seconds"] > 0
    assert row["compilation"]["screening_oracle_seconds"] == 0
    assert row["initial_compiled"] == 0
    assert row["final_compiled"] == 1
    first, second = row["solves"]
    assert first["recovered_atoms"] == ("bound",)
    assert first["timing"]["recovery_seconds"] > 0
    assert second["recovered_atoms"] == ()
    assert second["timing"]["recovery_seconds"] == 0


@pytest.mark.parametrize("strategy", ["full", "oracle", "hybrid"])
def test_failed_trials_are_retained_without_success_metrics(strategy):
    case = Case("tiny", "ellipsoid", 1, 2, 2, 987)
    specifications, targets = instance_data(case, 1)
    row = run_trial(
        case, specifications, targets, strategy, 0, solver="MISSING", tolerance=1e-5
    )
    assert not row["verified"]
    assert row["error"]
    assert row["total_seconds"] > 0
    if strategy != "hybrid":
        assert row["solves"][0]["status"] == "solver_error"
        assert row["solves"][0]["timing"]["master_solve_seconds"] > 0
    add_agreement_checks([row])
    summary = summarize([row])[0]
    assert summary["trials"] == 1
    assert summary["verified_trials"] == 0
    assert summary["total_seconds"] is None
    assert summary["max_objective_gap"] is None
    assert summary["oracle_seconds"] is None
    json.dumps(row, allow_nan=False)


def test_cli_writes_failed_trials_before_exiting(tmp_path, monkeypatch, capsys):
    output = tmp_path / "failed.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "hybrid_solver.py",
            "--suite",
            "recovery",
            "--repeat",
            "1",
            "--workload-size",
            "1",
            "--solver",
            "MISSING",
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit, match="failed verification"):
        main()
    result = json.loads(output.read_text())
    assert len(result["rows"]) == 3
    assert all(not row["verified"] and row["error"] for row in result["rows"])
    assert capsys.readouterr().out.count("FAILED unbounded_nominal") == 3


def test_cut_pool_comparison_rotates_fresh_verified_workloads_and_counts_cuts():
    case = Case("tiny", "ellipsoid", 1, 2, 2, 987)
    result = run_suite([case], repeats=2, workload_size=3, compare_cut_pools=True)
    names = ["full", "oracle", "oracle_latest", "oracle_reset"]
    assert [r["strategy"] for r in result["rows"]] == names + names[1:] + names[:1]
    assert result["schema_version"] == 3
    for row in result["rows"]:
        assert row["verified"] and row["max_objective_gap"] < 1e-4
        assert 0 < row["warm_seconds"] < row["total_seconds"]
        pool_size = 0
        for report in row["solves"]:
            assert report["cuts_retained"] + report["cuts_discarded"] == pool_size
            pool_size = report["cuts_retained"] + report["cuts_added"]
            assert len(report["checks"]) == case.m
            if row["strategy"] == "oracle_reset":
                assert row["cut_pool"]["max_retained"] == 0
                assert report["cuts_retained"] == 0
            elif row["strategy"] == "oracle_latest":
                assert row["cut_pool"]["max_per_atom"] == 1
                assert report["cuts_retained"] <= case.m
            else:
                assert report["cuts_discarded"] == 0
    full, oracle, latest, reset = result["summary"]
    assert full["peak_cut_pool"] == 0
    assert oracle["peak_cut_pool"] == latest["peak_cut_pool"] == 1
    assert reset["cuts_discarded"] == 2
    assert reset["cuts_added"] == 3
    assert reset["rounds"] > oracle["rounds"]
    json.dumps(result, allow_nan=False)
