import csv

import numpy as np
import pytest

from benchmarks.decision_rule import (
    amortization_decision_rows,
    feature_vector,
    is_verified,
    load_rows,
    safe_ratio,
    screened_active_fraction,
    target_log_uplift,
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
