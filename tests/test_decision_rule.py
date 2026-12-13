import csv
from pathlib import Path

import numpy as np
import pytest

from benchmarks.decision_rule import (
    amortization_decision_rows,
    feature_vector,
    grouped_splits,
    is_verified,
    load_rows,
    print_summary,
    safe_ratio,
    screened_active_fraction,
    target_log_uplift,
    validate,
)


def verified_row(**changes):
    row = dict(
        case="test",
        m="2",
        d="2",
        screened_active_fraction="0.5",
        compiled_status="optimal",
        baseline_status="verified",
        compiled_final_feasible_rate="1.0",
        baseline_final_feasible_rate="1.0",
        uplift="2",
        core_uplift="2",
    )
    row.update(changes)
    return row


@pytest.mark.parametrize("prefix", ["compiled", "baseline"])
@pytest.mark.parametrize("rate", ["", "nan", "0.5", "1.1"])
def test_both_strategies_need_explicit_full_feasibility(prefix, rate):
    assert not is_verified(verified_row(**{prefix + "_final_feasible_rate": rate}))


@pytest.mark.parametrize(
    "status",
    ["", "solver_error", "unbounded", "infeasible", "inner_verified_final_infeasible"],
)
def test_failed_and_missing_status_is_rejected(status):
    assert not is_verified(verified_row(baseline_status=status))


def test_posthoc_activity_cannot_enter_deployable_features():
    row = verified_row(compiled_active_fraction="0.9")
    del row["screened_active_fraction"]
    with pytest.raises(ValueError, match="screened_active_fraction"):
        screened_active_fraction(row)
    with pytest.raises(ValueError):
        feature_vector(row, feature_set="apriori")
    assert np.all(np.isfinite(feature_vector(row, feature_set="leaky")))


def test_amortization_compiled_feasibility_is_preserved():
    rows = [
        dict(
            case="a",
            strategy="compiled_cached",
            total_seconds="1",
            solver_seconds="1",
            feasible_rate="0.0",
        ),
        dict(
            case="a",
            strategy="cut_lazy",
            total_seconds="2",
            solver_seconds="2",
            feasible_rate="1.0",
        ),
    ]
    converted = amortization_decision_rows(rows)[0]
    assert converted["compiled_final_feasible_rate"] == "0.0"
    assert not is_verified(converted)
    rows[0]["feasible_rate"] = "1.0"
    assert is_verified(amortization_decision_rows(rows)[0])


@pytest.mark.parametrize("value", ["", "nan", "inf", "0", "-1"])
def test_invalid_targets_are_not_fabricated_as_ties(value):
    with pytest.raises(ValueError):
        target_log_uplift(verified_row(core_uplift=value), "core")


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_bad_timings_cannot_become_a_tie(value):
    with pytest.raises(ValueError):
        safe_ratio(1.0, value)


def test_legacy_rows_are_excluded_with_an_explanation(tmp_path):
    path = tmp_path / "summary.csv"
    valid = verified_row()
    legacy = verified_row(compiled_final_feasible_rate="")
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=valid.keys())
        writer.writeheader()
        writer.writerows([valid, legacy])
    with pytest.warns(UserWarning, match="excluded 1 rows"):
        rows = load_rows([path], include_infeasible=False)
    assert len(rows) == 1
    assert len(load_rows([path], include_infeasible=True)) == 2


def measured_row(identity, compiled=1, baseline=2, **changes):
    row = verified_row(
        timing_protocol="verified-v2",
        base_problem_id=identity * 64,
        compiled_total_seconds=str(compiled),
        baseline_total_seconds=str(baseline),
        compiled_core_oracle_seconds=str(compiled / 2),
        baseline_core_oracle_seconds=str(baseline / 2),
        uplift=str(baseline / compiled),
        core_uplift=str(baseline / compiled),
    )
    row.update(changes)
    return row


def test_problem_holdout_groups_all_variants_even_across_sources():
    single, repeated = Path("single.csv"), Path("repeated.csv")
    rows = [
        (single, measured_row("a", cut_policy="all")),
        (single, measured_row("a", inner_tolerance="1e-4")),
        (
            repeated,
            measured_row("a", case="other", cut_policy="warm", workload_size="50"),
        ),
        (single, measured_row("b")),
        (repeated, measured_row("c")),
    ]
    folds = grouped_splits(rows, "leave-one-problem-out")
    assert len(folds) == 3
    assert sorted(len(test) for _, _, test in folds) == [1, 1, 3]
    for fold, train, test in folds:
        assert all(r["base_problem_id"] != fold for _, r in train)
        assert all(r["base_problem_id"] == fold for _, r in test)
        assert len(train) + len(test) == len(rows)
    suites = grouped_splits(rows, "leave-one-suite-out")
    assert {fold for fold, _, _ in suites} == {"single", "repeated"}


@pytest.mark.parametrize("target,scale", [("wall", 1.0), ("core", 0.5)])
def test_prediction_excess_is_relative_to_fastest_verified_arm(target, scale, capsys):
    # Each fold trains only on the opposite winner. Both predictions are wrong.
    rows = [
        (Path("a.csv"), measured_row("a", compiled=1, baseline=3)),
        (Path("b.csv"), measured_row("b", compiled=8, baseline=4)),
    ]
    decisions = validate(
        rows,
        target=target,
        feature_set="apriori",
        protocol="leave-one-problem-out",
        penalty=1,
    )
    assert [r.fold for r in decisions] == [r.base_problem_id for r in decisions]
    assert all(r.split == "heldout" and r.verified and not r.correct for r in decisions)
    assert [r.fastest_seconds for r in decisions] == [scale, 4 * scale]
    assert [r.selected_seconds for r in decisions] == [3 * scale, 8 * scale]
    assert [r.excess_seconds for r in decisions] == [2 * scale, 4 * scale]
    assert [r.excess_fraction for r in decisions] == [2.0, 1.0]
    print_summary(decisions)
    summary = capsys.readouterr().out
    assert "0/2" in summary
    assert "120.00%" in summary  # Ratio of sums, not the mean of percentages.


@pytest.mark.parametrize(
    "other,message",
    [
        (verified_row(timing_protocol="verified-v2"), "base_problem_id"),
        (measured_row("a"), "distinct groups"),
        (measured_row("b", compiled_final_feasible_rate="0.5"), "verified comparisons"),
        (measured_row("b", timing_protocol="legacy"), "mix"),
        (measured_row("b", compiled_total_seconds="nan"), "finite positive"),
        (measured_row("b", uplift="0.5"), "disagrees"),
    ],
)
def test_invalid_problem_holdout_never_falls_back_to_filenames(other, message):
    with pytest.raises(ValueError, match=message):
        validate(
            [(Path("a.csv"), measured_row("a")), (Path("b.csv"), other)],
            target="wall",
            feature_set="wall",
            protocol="leave-one-problem-out",
            penalty=1,
        )


def test_workloads_are_paired_only_with_the_matching_compiled_reference():
    pair = dict(
        case="shared",
        workload_size="5",
        solver_seconds="1",
        oracle_seconds="1",
        total_seconds="4",
        feasible_rate="1",
    )
    compiled = dict(pair, base_problem_id="a" * 64, strategy="compiled_cached")
    cuts = dict(pair, base_problem_id="b" * 64, strategy="cut_lazy")
    with pytest.raises(ValueError, match="one compiled reference"):
        amortization_decision_rows([compiled, cuts])
    cuts["base_problem_id"] = compiled["base_problem_id"]
    decision = amortization_decision_rows([compiled, cuts])[0]
    assert decision["compiled_core_oracle_seconds"] == "2.0"
    assert decision["core_uplift"] == "1.0"


def test_missing_solver_time_cannot_be_replaced_by_oracle_time():
    common = dict(total_seconds="2", oracle_seconds="1", feasible_rate="1")
    compiled = dict(common, strategy="compiled_cached", solver_seconds="nan")
    cuts = dict(common, strategy="cut_lazy", solver_seconds="0.5")
    decision = amortization_decision_rows([compiled, cuts])[0]
    assert target_log_uplift(decision, "wall") == 0
    with pytest.raises(ValueError, match="core_uplift"):
        target_log_uplift(decision, "core")


def test_saved_validation_summaries_cover_all_overlap_groups():
    directory = Path(__file__).resolve().parents[1] / "docs" / "benchmark_validation"
    rows = load_rows(sorted(directory.glob("*.csv")), include_infeasible=False)
    assert len(rows) == 49
    folds = grouped_splits(rows, "leave-one-problem-out")
    assert len(folds) == 34
    overlaps = {
        frozenset(r["case"] for _, r in test)
        for _, _, test in folds
        if len({source for source, _ in test}) > 1
    }
    assert overlaps == {
        frozenset(("m200_d50", "amort_m200_d50")),
        frozenset(("active_050", "amort_active_050")),
        frozenset(("q_grid_m12_d8", "q_amort_m12_d8")),
    }
    for _, row in rows:
        for target in ("core", "wall"):
            assert np.isfinite(target_log_uplift(row, target))
