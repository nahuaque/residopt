"""Validate compile-or-oracle predictions and repeated workload choices."""

from __future__ import annotations

import argparse
import csv
import math
import re
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from ._workload import Workload, WorkloadPredictor, best_strategy
else:
    from _workload import Workload, WorkloadPredictor, best_strategy


@dataclass(frozen=True)
class DecisionRow:
    protocol: str
    fold: str
    source: str
    case: str
    base_problem_id: str
    workload_size: int
    timing_protocol: str
    family: str
    baseline: str
    cut_policy: str
    split: str
    target: str
    feature_set: str
    actual_winner: str
    predicted_winner: str
    actual_log_uplift: float
    predicted_log_uplift: float
    correct: bool
    verified: bool
    fastest_seconds: float | None
    selected_seconds: float | None
    excess_seconds: float | None
    excess_fraction: float | None
    compiled_seconds: float | None
    baseline_seconds: float | None


@dataclass(frozen=True)
class WorkloadChoice:
    fold: str
    source: str
    case: str
    base_problem_id: str
    workload_size: int
    feature_set: str
    selected: str
    fastest: str
    selected_seconds: float
    fastest_seconds: float
    excess_seconds: float


def parse_float(row: dict[str, str], name: str, default: float = 0.0) -> float:
    value = row.get(name, "")
    if value in {"", "None", "none", "nan"}:
        return default
    return float(value)


def row_family(row: dict[str, str]) -> str:
    if row.get("family"):
        return row["family"]
    if "oracle_iterations" in row or "target_tight_fraction" in row:
        return "quadratic"
    return "socp"


def row_key(row: dict[str, str], source: Path) -> tuple[str, str, str, str]:
    return (
        source.name,
        row.get("case", ""),
        row.get("baseline", ""),
        row.get("cut_policy", ""),
    )


def screened_active_fraction(row: dict[str, str]) -> float:
    value = parse_float(row, "screened_active_fraction", float("nan"))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(
            "deployable features require a finite screened_active_fraction in [0, 1]"
        )
    return value


def expected_resolves(row: dict[str, str]) -> int:
    if "workload_size" not in row:
        return 1
    count = parse_float(row, "workload_size", math.nan)
    if not math.isfinite(count) or count < 1 or not count.is_integer():
        raise ValueError("workload_size must be a positive integer")
    return int(count)


def workload_inputs(row: dict[str, str]) -> Workload:
    return Workload(
        family=row["family"],
        n=int(row["n"]),
        p=int(row["p"]),
        m=int(row["m"]),
        d=int(row["d"]),
        active=screened_active_fraction(row),
        size=expected_resolves(row),
    )


def fit_workloads(rows, penalty: float = 1.0) -> WorkloadPredictor:
    """Train only on verified repeated workloads from the training partition."""
    examples = []
    for source, row in rows:
        if expected_resolves(row) == 1:
            continue
        if not is_verified(row) or row.get("timing_protocol") != "verified-v2":
            raise ValueError("workload model requires verified-v2 measurements")
        target_log_uplift(row, "wall")
        key = (source, row["base_problem_id"], row["case"], row["workload_size"])
        examples.append((key, workload_inputs(row), row))
    return WorkloadPredictor.fit(examples, penalty)


def family_cone_score(row: dict[str, str]) -> float:
    family = row_family(row)
    m = max(1.0, parse_float(row, "m", 1.0))
    d = max(1.0, parse_float(row, "d", 1.0))
    if family == "quadratic":
        return m * (d + 1.0) ** 3
    return m * (d + 1.0) ** 2


def modeling_overhead_score(row: dict[str, str]) -> float:
    """A deployable proxy for canonicalization/setup cost."""

    family = row_family(row)
    m = max(1.0, parse_float(row, "m", 1.0))
    d = max(1.0, parse_float(row, "d", 1.0))
    block_count = m
    affine_payload = m * d
    if family == "quadratic":
        return block_count + affine_payload + 0.25 * m * (d + 1.0) ** 2
    return block_count + affine_payload


def cut_policy_features(row: dict[str, str]) -> tuple[float, float, float, float]:
    baseline = row.get("baseline", "")
    cut_policy = row.get("cut_policy", "")
    token = f"{baseline} {cut_policy}"
    return (
        1.0 if "lazy" in token else 0.0,
        1.0 if "warm" in token else 0.0,
        1.0 if "drop" in token else 0.0,
        1.0 if "scratch" in token else 0.0,
    )


def feature_vector(row: dict[str, str], *, feature_set: str) -> np.ndarray:
    family = row_family(row)
    is_quadratic = 1.0 if family == "quadratic" else 0.0
    is_socp = 1.0 - is_quadratic
    m = max(1.0, parse_float(row, "m", 1.0))
    d = max(1.0, parse_float(row, "d", 1.0))
    if feature_set == "leaky" and "screened_active_fraction" not in row:
        active = parse_float(row, "compiled_active_fraction", 0.0)
    else:
        active = screened_active_fraction(row)
    resolves = expected_resolves(row)
    cone_score = family_cone_score(row)
    modeling_score = modeling_overhead_score(row)
    features = [
        1.0,
        is_quadratic,
        math.log1p(m),
        math.log1p(d),
        active,
        active * math.log1p(m),
        is_socp * math.log1p(m * (d + 1.0) ** 2),
        is_quadratic * math.log1p(m * (d + 1.0) ** 3),
        math.log1p(resolves),
    ]
    if feature_set == "wall":
        is_lazy, is_warm, is_drop, is_scratch = cut_policy_features(row)
        amortized_modeling = modeling_score / resolves
        features.extend(
            [
                math.log1p(cone_score),
                math.log1p(modeling_score),
                math.log1p(amortized_modeling),
                math.log1p(cone_score / resolves),
                active * math.log1p(modeling_score),
                active * math.log1p(resolves),
                is_lazy,
                is_warm,
                is_drop,
                is_scratch,
                is_socp * is_lazy,
                is_socp * is_warm,
                is_socp * is_drop,
                is_quadratic * is_warm,
                is_quadratic * is_drop,
            ]
        )
    if feature_set == "leaky":
        oracle_calls = max(1.0, parse_float(row, "oracle_calls", m))
        oracle_iterations = max(0.0, parse_float(row, "oracle_iterations", 0.0))
        inner_tolerance = max(1e-12, parse_float(row, "inner_tolerance", 1e-5))
        features.extend(
            [
                math.log1p(oracle_calls),
                is_quadratic * math.log1p(oracle_iterations),
                math.log(1.0 / inner_tolerance),
            ]
        )
    return np.array(features, dtype=float)


def suite_name(source: Path) -> str:
    return source.stem


def comparison_times(row: dict[str, str], target: str) -> tuple[float, float]:
    """Return compiled and cut times in the units of the prediction target."""
    if target == "wall":
        compiled, baseline = "compiled_total_seconds", "baseline_total_seconds"
    elif target == "core":
        compiled, baseline = (
            "compiled_core_oracle_seconds",
            "baseline_core_oracle_seconds",
        )
        if not row.get("timing_protocol") and compiled not in row:
            compiled = "compiled_solver_seconds"
    else:
        raise ValueError(f"unknown timing target: {target}")
    times = (parse_float(row, compiled, math.nan), parse_float(row, baseline, math.nan))
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError(f"expected finite positive {compiled} and {baseline}")
    return times


def predict_rows(
    *,
    train: Sequence[tuple[Path, dict[str, str]]],
    test: Sequence[tuple[Path, dict[str, str]]],
    target: str,
    penalty: float,
    feature_set: str,
    protocol: str,
    fold: str,
    include_train_predictions: bool,
) -> list[DecisionRow]:
    if not train or not test:
        raise ValueError("need nonempty train and heldout rows")

    split_rows: list[tuple[str, Sequence[tuple[Path, dict[str, str]]]]] = [
        ("heldout", test)
    ]
    if include_train_predictions:
        split_rows.insert(0, ("train", train))

    workload_model = None
    direct_features = feature_set
    direct_model = None
    needs_direct = True
    if feature_set == "workload":
        if target != "wall":
            raise ValueError("workload features require the wall target")
        sizes = {expected_resolves(r) for _, rows in split_rows for _, r in rows}
        if any(size > 1 for size in sizes):
            workload_model = fit_workloads(train, penalty)
        # Leave the single-solve wall predictor and its training data intact.
        needs_direct = 1 in sizes
        direct_features = "wall"
    if needs_direct:
        x_train = np.vstack(
            [feature_vector(row, feature_set=direct_features) for _, row in train]
        )
        y_train = np.array(
            [target_log_uplift(row, target) for _, row in train], dtype=float
        )
        direct_model = fit_model(x_train, y_train, penalty)

    output: list[DecisionRow] = []
    for split, rows in split_rows:
        for source, row in rows:
            actual = target_log_uplift(row, target)
            if workload_model is not None and expected_resolves(row) > 1:
                predicted = workload_model.predict_log_uplift(
                    workload_inputs(row), row["baseline"]
                )
            else:
                x_row = feature_vector(row, feature_set=direct_features).reshape(1, -1)
                predicted = float(direct_model.predict(x_row)[0])
            actual_winner = (
                "compile" if actual > 0.0 else "oracle" if actual < 0.0 else "tie"
            )
            predicted_winner = "compile" if predicted > 0.0 else "oracle"
            verified = is_verified(row)
            compiled = baseline = fastest = selected = excess = fraction = None
            if verified:
                compiled, baseline = comparison_times(row, target)
                fastest = min(compiled, baseline)
                selected = compiled if predicted_winner == "compile" else baseline
                excess = selected - fastest
                fraction = excess / fastest
            output.append(
                DecisionRow(
                    protocol=protocol,
                    fold=fold,
                    source=source.name,
                    case=row.get("case", ""),
                    base_problem_id=row.get("base_problem_id", ""),
                    workload_size=expected_resolves(row),
                    timing_protocol=row.get("timing_protocol", "legacy"),
                    family=row_family(row),
                    baseline=row.get("baseline", ""),
                    cut_policy=row.get("cut_policy", ""),
                    split=split,
                    target=target,
                    feature_set=feature_set,
                    actual_winner=actual_winner,
                    predicted_winner=predicted_winner,
                    actual_log_uplift=actual,
                    predicted_log_uplift=predicted,
                    correct=actual_winner in {predicted_winner, "tie"},
                    verified=verified,
                    fastest_seconds=fastest,
                    selected_seconds=selected,
                    excess_seconds=excess,
                    excess_fraction=fraction,
                    compiled_seconds=compiled,
                    baseline_seconds=baseline,
                )
            )
    return output


def alternating_split(
    ordered: Sequence[tuple[Path, dict[str, str]]],
) -> tuple[list[tuple[Path, dict[str, str]]], list[tuple[Path, dict[str, str]]]]:
    return (
        [item for index, item in enumerate(ordered) if index % 2 == 0],
        [item for index, item in enumerate(ordered) if index % 2 == 1],
    )


def problem_ids(rows):
    identities = [row.get("base_problem_id", "") for _, row in rows]
    if any(
        not re.fullmatch(r"[0-9a-f]{64}", identity or "") for identity in identities
    ):
        raise ValueError(
            "regenerate benchmark summaries with a SHA-256 base_problem_id for every row"
        )
    if not all(is_verified(row) for _, row in rows):
        raise ValueError("problem holdout requires verified comparisons")
    return identities


def grouped_splits(
    ordered: Sequence[tuple[Path, dict[str, str]]],
    protocol: str,
) -> list[
    tuple[str, list[tuple[Path, dict[str, str]]], list[tuple[Path, dict[str, str]]]]
]:
    if protocol == "leave-one-suite-out":
        groups = np.array([suite_name(source) for source, _ in ordered])
    elif protocol == "leave-one-problem-out":
        groups = np.array(problem_ids(ordered))
    else:
        raise ValueError(f"unknown validation protocol: {protocol}")
    if len(set(groups)) < 2:
        raise ValueError(f"{protocol} requires at least two distinct groups")
    logo = LeaveOneGroupOut()
    splits = []
    for train_indices, test_indices in logo.split(
        np.zeros(len(ordered)), groups=groups
    ):
        fold = str(groups[test_indices[0]])
        splits.append(
            (
                fold,
                [ordered[index] for index in train_indices],
                [ordered[index] for index in test_indices],
            )
        )
    return splits


def target_log_uplift(row: dict[str, str], target: str) -> float:
    field = "core_uplift" if target == "core" else "uplift"
    value = parse_float(row, field, float("nan"))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive measured ratio")
    if row.get("timing_protocol"):
        compiled, baseline = comparison_times(row, target)
        if not math.isclose(value, baseline / compiled, rel_tol=1e-9):
            raise ValueError(f"{field} disagrees with measured arm timings")
    return math.log(value)


def is_verified(row: dict[str, str]) -> bool:
    allowed = {"verified", "optimal", "optimal_inaccurate"}
    for prefix in ("baseline", "compiled"):
        statuses = row.get(f"{prefix}_status", "").removeprefix("mixed:").split(",")
        if not set(statuses) <= allowed:
            return False
        if parse_float(row, f"{prefix}_final_feasible_rate", float("nan")) != 1.0:
            return False
    return True


def load_rows(
    paths: Sequence[Path],
    *,
    include_infeasible: bool,
) -> list[tuple[Path, dict[str, str]]]:
    rows: list[tuple[Path, dict[str, str]]] = []
    for path in paths:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            file_rows = list(reader)
            if reader.fieldnames and {"strategy", "total_seconds"} <= set(
                reader.fieldnames
            ):
                file_rows = amortization_decision_rows(file_rows)
            rejected = 0
            for row in file_rows:
                if not {"uplift", "m", "d"} <= row.keys():
                    continue
                if not include_infeasible and not is_verified(row):
                    rejected += 1
                    continue
                rows.append((path, row))
            if rejected:
                warnings.warn(
                    f"{path}: excluded {rejected} rows without successful final verification of both strategies; regenerate legacy summaries with compiled_final_feasible_rate",
                    stacklevel=2,
                )
    return rows


def amortization_decision_rows(
    rows: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    def core_seconds(row):
        # A missing solver statistic cannot be inferred from oracle wall time.
        solver = parse_float(row, "solver_seconds", math.nan)
        oracle = (
            parse_float(row, "oracle_seconds", math.nan)
            if "oracle_seconds" in row or row.get("timing_protocol")
            else 0.0
        )
        if not (
            math.isfinite(solver)
            and solver > 0
            and math.isfinite(oracle)
            and oracle >= 0
        ):
            return math.nan
        return solver + oracle

    by_case: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(
            row.get(field, "")
            for field in (
                "base_problem_id",
                "timing_protocol",
                "case",
                "workload_size",
                "n",
                "p",
                "m",
                "d",
            )
        )
        by_case.setdefault(key, []).append(row)

    decisions: list[dict[str, str]] = []
    for case_rows in by_case.values():
        compiled_rows = [
            row for row in case_rows if row.get("strategy") == "compiled_cached"
        ]
        if len(compiled_rows) != 1:
            raise ValueError(
                "amortization comparisons require one compiled reference per case and workload"
            )
        compiled = compiled_rows[0]
        compiled_total = parse_float(compiled, "total_seconds", 0.0)
        compiled_core = core_seconds(compiled)
        for row in case_rows:
            strategy = row.get("strategy", "")
            if not strategy.startswith("cut_"):
                continue
            oracle_total = parse_float(row, "total_seconds", 0.0)
            oracle_core = core_seconds(row)
            decision = dict(row)
            decision["baseline"] = strategy
            decision["cut_policy"] = strategy.removeprefix("cut_")
            decision["compiled_total_seconds"] = str(compiled_total)
            decision["baseline_total_seconds"] = str(oracle_total)
            for phase in ("cold_seconds", "warm_seconds"):
                decision["compiled_" + phase] = compiled.get(phase, "")
                decision["baseline_" + phase] = row.get(phase, "")
            decision["compiled_core_oracle_seconds"] = str(compiled_core)
            decision["baseline_core_oracle_seconds"] = str(oracle_core)
            decision["uplift"] = str(safe_ratio(oracle_total, compiled_total))
            # Wall comparisons are still usable when core timing is unavailable.
            decision["core_uplift"] = (
                str(safe_ratio(oracle_core, compiled_core))
                if math.isfinite(oracle_core) and math.isfinite(compiled_core)
                else ""
            )
            decision["baseline_final_feasible_rate"] = row.get("feasible_rate", "")
            decision["compiled_final_feasible_rate"] = compiled.get("feasible_rate", "")
            # Amortization rates come from an explicit check after every solve.
            decision["baseline_status"] = (
                "verified"
                if parse_float(row, "feasible_rate", float("nan")) == 1.0
                else "unverified"
            )
            decision["compiled_status"] = (
                "verified"
                if parse_float(compiled, "feasible_rate", float("nan")) == 1.0
                else "unverified"
            )
            decisions.append(decision)
    return decisions


def safe_ratio(numerator: float, denominator: float) -> float:
    if not all(
        math.isfinite(value) and value > 0 for value in (numerator, denominator)
    ):
        raise ValueError("timings must be finite and positive to compute an uplift")
    return numerator / denominator


def fit_model(features: np.ndarray, target: np.ndarray, penalty: float) -> object:
    model = make_pipeline(StandardScaler(), Ridge(alpha=penalty))
    model.fit(features, target)
    return model


def validate(
    rows: Sequence[tuple[Path, dict[str, str]]],
    *,
    target: str,
    penalty: float,
    feature_set: str,
    protocol: str,
    holdout: Sequence[tuple[Path, dict[str, str]]] | None = None,
) -> list[DecisionRow]:
    ordered = sorted(rows, key=lambda item: row_key(item[1], item[0]))
    all_rows = ordered + list(holdout or [])
    if len({row.get("timing_protocol", "legacy") for _, row in all_rows}) > 1:
        raise ValueError("cannot mix different timing protocols in one validation run")
    if feature_set == "workload":
        if protocol not in {"leave-one-problem-out", "holdout"}:
            raise ValueError("workload predictions require a disjoint problem holdout")
        if not all(row.get("timing_protocol") == "verified-v2" for _, row in all_rows):
            raise ValueError("workload model requires verified-v2 measurements")
    if protocol == "holdout":
        if feature_set == "leaky":
            raise ValueError("separate holdout requires pre-solve features")
        if not holdout:
            raise ValueError("empty holdout")
        if set(problem_ids(ordered)).intersection(problem_ids(holdout)):
            raise ValueError("training and holdout share a base problem")
        return predict_rows(
            train=ordered,
            test=holdout,
            target=target,
            penalty=penalty,
            feature_set=feature_set,
            protocol=protocol,
            fold="holdout",
            include_train_predictions=False,
        )
    if holdout is not None:
        raise ValueError("holdout data requires the holdout protocol")
    if len(ordered) < 2:
        raise ValueError("validation requires at least two rows")
    if protocol == "alternate":
        train, test = alternating_split(ordered)
        return predict_rows(
            train=train,
            test=test,
            target=target,
            penalty=penalty,
            feature_set=feature_set,
            protocol=protocol,
            fold="alternate",
            include_train_predictions=True,
        )

    output: list[DecisionRow] = []
    for fold, train, test in grouped_splits(ordered, protocol):
        output.extend(
            predict_rows(
                train=train,
                test=test,
                target=target,
                penalty=penalty,
                feature_set=feature_set,
                protocol=protocol,
                fold=fold,
                include_train_predictions=False,
            )
        )
    return output


def workload_choices(rows: Sequence[DecisionRow]) -> list[WorkloadChoice]:
    """Make one held-out decision per workload using predicted ratios only."""
    groups = {}
    for row in rows:
        if (
            row.split == "heldout"
            and row.target == "wall"
            and row.workload_size > 1
            and row.feature_set != "leaky"
            and row.protocol != "alternate"
        ):
            key = (
                row.fold,
                row.source,
                row.case,
                row.base_problem_id,
                row.workload_size,
                row.feature_set,
            )
            groups.setdefault(key, []).append(row)
    choices = []
    for key, group in groups.items():
        if not all(row.verified for row in group):
            continue
        if len({row.compiled_seconds for row in group}) != 1:
            raise ValueError("workload policies must share a compiled reference")
        predictions = {"compiled_cached": 0.0}
        times = {"compiled_cached": group[0].compiled_seconds}
        for row in group:
            if row.baseline in predictions:
                raise ValueError("duplicate cut policy for one workload")
            predictions[row.baseline] = row.predicted_log_uplift
            times[row.baseline] = row.baseline_seconds
        selected = best_strategy(predictions)
        fastest = min(times, key=times.get)
        choices.append(
            WorkloadChoice(
                *key,
                selected,
                fastest,
                times[selected],
                times[fastest],
                times[selected] - times[fastest],
            )
        )
    return choices


def write_csv(
    path: Path, rows: Sequence[DecisionRow] | Sequence[WorkloadChoice]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[field.name for field in fields(rows[0])]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def print_summary(rows: Sequence[DecisionRow]) -> None:
    for split in sorted({row.split for row in rows}):
        split_rows = [row for row in rows if row.split == split]
        accuracy = sum(row.correct for row in split_rows) / len(split_rows)
        print(
            f"{split} accuracy {sum(row.correct for row in split_rows)}/{len(split_rows)} ({accuracy:.1%})"
        )
        verified = [row for row in split_rows if row.verified]
        if verified:
            fastest = math.fsum(r.fastest_seconds for r in verified)
            excess = math.fsum(r.excess_seconds for r in verified)
            print(
                f"  {len(verified)} verified pairs, fastest {fastest:.6f}s, "
                f"excess {excess:.6f}s ({excess / fastest:.2%})"
            )
        if rows[0].protocol == "leave-one-problem-out":
            print(f"  {len({r.fold for r in split_rows})} held-out base problems")
    choices = workload_choices(rows)
    if choices:
        repeated = [
            r
            for r in rows
            if r.verified and r.workload_size > 1 and r.split == "heldout"
        ]
        print(
            f"repeated pairs {sum(r.correct for r in repeated)}/{len(repeated)}, excess {math.fsum(r.excess_seconds for r in repeated):.6f}s"
        )
        fastest = math.fsum(c.fastest_seconds for c in choices)
        extra = math.fsum(c.excess_seconds for c in choices)
        print(
            f"one choice per workload {sum(c.excess_seconds == 0 for c in choices)}/{len(choices)}, fastest {fastest:.6f}s, excess {extra:.6f}s ({extra / fastest:.2%})"
        )
    if any(row.protocol == "leave-one-suite-out" for row in rows):
        print("heldout by suite:")
        for fold in sorted({row.fold for row in rows}):
            fold_rows = [
                row for row in rows if row.fold == fold and row.split == "heldout"
            ]
            accuracy = sum(row.correct for row in fold_rows) / len(fold_rows)
            print(
                f"  {fold}: {sum(row.correct for row in fold_rows)}/{len(fold_rows)} ({accuracy:.0%})"
            )
    print("heldout misses:")
    for row in rows:
        if row.split == "heldout" and not row.correct:
            cost = f"excess={row.excess_seconds:.6f}s" if row.verified else "unverified"
            print(
                f"  {row.source}:{row.case} {row.baseline} {row.cut_policy} "
                f"actual={row.actual_winner} predicted={row.predicted_winner} {cost}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="Benchmark summary CSVs.")
    parser.add_argument("--target", choices=("wall", "core"))
    parser.add_argument(
        "--feature-set",
        choices=("apriori", "wall", "workload", "leaky"),
        default="apriori",
        help=(
            "Use deployable structural features, wall-time modeling/cut-policy "
            "features, separate cold and warm workload models, or post-hoc leaky baseline counters."
        ),
    )
    split = parser.add_mutually_exclusive_group()
    split.add_argument(
        "--protocol",
        choices=("leave-one-suite-out", "leave-one-problem-out", "alternate"),
    )
    split.add_argument(
        "--holdout",
        type=Path,
        nargs="+",
        help="Score separate CSVs with disjoint base problems.",
    )
    parser.add_argument("--include-infeasible", action="store_true")
    parser.add_argument("--penalty", type=float, default=1.0)
    parser.add_argument("--out", type=Path, help="Write row-level predictions to CSV.")
    parser.add_argument(
        "--workload-out",
        type=Path,
        help="Write one held-out wall-time choice per repeated workload.",
    )
    args = parser.parse_args()
    if args.target is None:
        args.target = "wall" if args.feature_set == "workload" else "core"
    if args.feature_set == "workload" and args.target != "wall":
        parser.error("workload prediction requires --target wall")
    if args.workload_out and (
        args.target != "wall"
        or args.feature_set == "leaky"
        or args.protocol == "alternate"
    ):
        parser.error(
            "--workload-out requires grouped wall-time predictions with pre-solve features"
        )
    return args


def main() -> None:
    args = parse_args()
    rows = load_rows(args.csv, include_infeasible=args.include_infeasible)
    holdout = None
    protocol = args.protocol or (
        "leave-one-problem-out"
        if args.feature_set == "workload"
        else "leave-one-suite-out"
    )
    if args.holdout:
        # Never silently remove a failed candidate before ranking a holdout.
        holdout = load_rows(args.holdout, include_infeasible=True)
        protocol = "holdout"
    decisions = validate(
        rows,
        target=args.target,
        penalty=args.penalty,
        feature_set=args.feature_set,
        protocol=protocol,
        holdout=holdout,
    )
    print_summary(decisions)
    if args.workload_out:
        choices = workload_choices(decisions)
        if not choices:
            raise SystemExit("No verified repeated wall-time workloads to report")
        write_csv(args.workload_out, choices)
    if args.out:
        write_csv(args.out, decisions)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
