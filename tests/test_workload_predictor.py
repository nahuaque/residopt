import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks import decision_rule as rule
from benchmarks import repeated_workloads
from benchmarks._workload import Workload, best_strategy, phase_times

ROOT = Path(__file__).resolve().parents[1] / "docs" / "benchmark_validation"
POLICIES = ["cut_scratch_lazy", "cut_warm_lazy", "cut_warm_drop_lazy"]


def saved_rows():
    train = rule.load_rows(
        [*sorted(ROOT.glob("*.csv")), ROOT / "workloads/calibration.csv"],
        include_infeasible=False,
    )
    holdout = rule.load_rows([ROOT / "workloads/holdout.csv"], include_infeasible=False)
    return train, holdout


def evaluate(train, holdout, features="workload"):
    return rule.validate(
        train,
        holdout=holdout,
        feature_set=features,
        penalty=1,
        target="wall",
        protocol="holdout",
    )


def test_phases_are_positive_consistent_and_normalized_per_later_solve():
    row = dict(
        compiled_total_seconds="11",
        compiled_cold_seconds="3",
        compiled_warm_seconds="8",
    )
    assert phase_times(row, "compiled", 5) == (3, 2)
    for invalid in ("", "nan", "-1", "inf", "0", "7"):
        with pytest.raises(ValueError, match="cold/warm"):
            phase_times(dict(row, compiled_warm_seconds=invalid), "compiled", 5)


@pytest.mark.parametrize("size", ["0", "-1", "2.5", "nan", "inf", ""])
def test_invalid_workload_size_is_not_single_solve(size):
    with pytest.raises(ValueError, match="workload_size"):
        rule.expected_resolves({"workload_size": size})


def test_retention_only_affects_later_solves():
    x = Workload("socp", 100, 16, 24, 12, 0.5, 5)
    y = replace(x, size=50)
    assert x.structure() == y.structure()
    cold = x.cut_features(POLICIES[0], warm=False)
    for policy in POLICIES:
        assert cold == y.cut_features(policy, warm=False)
        same = x.cut_features(policy, warm=True) == y.cut_features(policy, warm=True)
        assert same == (policy != "cut_warm_lazy")
    with pytest.raises(ValueError, match="cut policy"):
        x.cut_features("cut_unknown_lazy", warm=True)
    with pytest.raises(ValueError, match="activity"):
        replace(x, active=float("nan"))
    with pytest.raises(ValueError, match="two solves"):
        replace(x, size=1)


def test_train_and_holdout_are_separate_and_only_training_times_affect_predictions():
    train, holdout = saved_rows()
    expected = evaluate(train, holdout)
    changed = [
        (
            Path("renamed.csv"),
            dict(
                r,
                case=r["case"] + "-changed",
                compiled_total_seconds="10",
                baseline_total_seconds="1",
                uplift="0.1",
                compiled_cold_seconds="bad",
                baseline_warm_seconds="bad",
                oracle_calls="infinite",
                iterations="unknown",
                final_cut_pool="9999",
                compiled_active_fraction="0",
                cuts="0",
                solver_seconds="bad",
            ),
        )
        for _, r in holdout
    ]
    rescored = evaluate(train, changed)
    assert [r.predicted_log_uplift for r in rescored] == [
        r.predicted_log_uplift for r in expected
    ]
    assert [r.actual_log_uplift for r in rescored] != [
        r.actual_log_uplift for r in expected
    ]
    assert [c.selected for c in rule.workload_choices(rescored)] == [
        c.selected for c in rule.workload_choices(expected)
    ]
    with pytest.raises(ValueError, match="share a base problem"):
        evaluate(train + [holdout[0]], changed)


def test_transposed_or_incomplete_training_measurements_are_rejected():
    train, holdout = saved_rows()
    source, example = holdout[0]
    for fields, reason in [
        (dict(compiled_final_feasible_rate="0.5"), "verified-v2"),
        (dict(baseline_cold_seconds="nan"), "cold/warm"),
        (dict(compiled_warm_seconds=""), "cold/warm"),
        (dict(uplift="0.1"), "disagrees"),
    ]:
        with pytest.raises(ValueError, match=reason):
            rule.fit_workloads([(source, dict(example, **fields))])
    with pytest.raises(ValueError, match="verified comparisons"):
        evaluate(train, [(source, dict(example, baseline_final_feasible_rate="0"))])
    with pytest.raises(ValueError, match="duplicate"):
        rule.fit_workloads([holdout[0], holdout[0]])
    with pytest.raises(ValueError, match="repeated training"):
        evaluate(
            [item for item in train if rule.expected_resolves(item[1]) == 1], holdout
        )


def test_fit_reuses_the_compiled_reference_once_per_workload():
    train, holdout = saved_rows()
    model = rule.fit_workloads(train)
    assert model.compiled[0].n_samples_seen_ == 23
    assert model.cut_cold[0].n_samples_seen_ == 69
    assert model.cut_warm[0].n_samples_seen_ == 69
    x = rule.workload_inputs(holdout[0][1])
    assert model.choose(x, []) == "compiled_cached"
    with pytest.raises(ValueError, match="nonfinite"):
        best_strategy({"compiled_cached": 0, "cut_warm_lazy": float("nan")})
    assert (
        best_strategy({"cut_warm_lazy": 0, "compiled_cached": 0}) == "compiled_cached"
    )


def test_choice_reports_one_actual_cost_and_can_select_a_suboptimal_policy():
    train, holdout = saved_rows()
    rows = evaluate(train, holdout[:3])
    # Make the predicted winner deliberately slow. All three comparisons
    # refer to the same compiled solve and only one policy is selected.
    results = [
        replace(
            r,
            predicted_log_uplift=prediction,
            compiled_seconds=5,
            baseline_seconds=cost,
        )
        for r, prediction, cost in zip(rows, [1, -1, -0.5], [3, 12, 4], strict=True)
    ]
    (choice,) = rule.workload_choices(results)
    assert choice.selected == "cut_warm_lazy"
    assert choice.fastest == "cut_scratch_lazy"
    assert choice.excess_seconds == 9
    with pytest.raises(ValueError, match="share a compiled"):
        rule.workload_choices([results[0], replace(results[1], compiled_seconds=10)])
    with pytest.raises(ValueError, match="duplicate"):
        rule.workload_choices([results[0], results[0]])


def test_single_solve_rows_keep_existing_predictions():
    train, _ = saved_rows()
    single = [item for item in train if rule.expected_resolves(item[1]) == 1][:2]
    excluded = set(rule.problem_ids(single))
    remaining = [(src, r) for src, r in train if r["base_problem_id"] not in excluded]
    baseline = evaluate(remaining, single, "wall")
    revised = evaluate(remaining, single)
    assert [r.predicted_log_uplift for r in revised] == [
        r.predicted_log_uplift for r in baseline
    ]
    assert rule.workload_choices(revised) == []


def test_repeated_model_only_uses_verified_problem_splits():
    train, _ = saved_rows()
    opts = dict(target="wall", penalty=1, feature_set="workload")
    for protocol in ("alternate", "leave-one-suite-out"):
        with pytest.raises(ValueError, match="disjoint"):
            rule.validate(train, protocol=protocol, **opts)
    with pytest.raises(ValueError, match="wall target"):
        rule.validate(
            train, protocol="leave-one-problem-out", **dict(opts, target="core")
        )


def test_saved_experiment_uses_distinct_problems_and_no_post_solve_inputs():
    train, holdout = saved_rows()
    assert len(set(rule.problem_ids(train))) == 54
    assert len(set(rule.problem_ids(holdout))) == 10
    assert len(holdout) == 30
    for split in ("calibration", "holdout"):
        with (ROOT / f"workloads/{split}.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        for _, config, size in repeated_workloads.cases(split):
            case = [r for r in rows if r["case"] == config.name]
            assert {r["strategy"] for r in case} == {"compiled_cached", *POLICIES}
            assert all(
                int(r["workload_size"]) == size and float(r["feasible_rate"]) == 1
                for r in case
            )
    choices = rule.workload_choices(evaluate(train, holdout))
    model = rule.fit_workloads(train)
    assert len(choices) == 10
    for choice in choices:
        example = next(r for _, r in holdout if choice.case == r["case"])
        features = rule.workload_inputs(example)
        assert choice.selected == model.choose(features, POLICIES)
        assert np.isfinite(choice.excess_seconds) and choice.excess_seconds >= 0


def test_repeated_predictor_reduces_excess_on_matched_training_data():
    train, holdout = saved_rows()
    for test_set in (None, holdout):

        def score(features):
            decisions = rule.validate(
                train,
                target="wall",
                feature_set=features,
                penalty=1,
                protocol="holdout" if test_set else "leave-one-problem-out",
                holdout=test_set,
            )
            repeated = [r for r in decisions if r.workload_size > 1]
            return sum(r.excess_seconds for r in repeated), sum(
                c.excess_seconds for c in rule.workload_choices(repeated)
            )

        previous = score("wall")
        revised = score("workload")
        assert revised[0] < previous[0]
        assert revised[1] <= previous[1]


def test_cli_writes_both_comparisons_and_choices(monkeypatch, tmp_path, capsys):
    pairs, choices = tmp_path / "pairs.csv", tmp_path / "choices.csv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "decision_rule.py",
            str(ROOT / "workloads/calibration.csv"),
            "--feature-set",
            "workload",
            "--holdout",
            str(ROOT / "workloads/holdout.csv"),
            "--out",
            str(pairs),
            "--workload-out",
            str(choices),
        ],
    )
    rule.main()
    assert "one choice per workload" in capsys.readouterr().out
    with choices.open() as handle:
        assert len(list(csv.DictReader(handle))) == 10
    with pairs.open() as handle:
        assert len(list(csv.DictReader(handle))) == 30
