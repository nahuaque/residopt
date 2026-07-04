"""Validate a simple empirical compile-or-oracle decision rule on benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class DecisionRow:
    source: str
    case: str
    family: str
    baseline: str
    cut_policy: str
    split: str
    target: str
    actual_winner: str
    predicted_winner: str
    actual_log_uplift: float
    predicted_log_uplift: float
    correct: bool


def parse_float(row: dict[str, str], name: str, default: float = 0.0) -> float:
    value = row.get(name, "")
    if value in {"", "None", "none", "nan"}:
        return default
    return float(value)


def row_family(row: dict[str, str]) -> str:
    return "quadratic" if "oracle_iterations" in row else "socp"


def row_key(row: dict[str, str], source: Path) -> tuple[str, str, str, str]:
    return (
        source.name,
        row.get("case", ""),
        row.get("baseline", ""),
        row.get("cut_policy", ""),
    )


def feature_vector(row: dict[str, str]) -> np.ndarray:
    family = row_family(row)
    is_quadratic = 1.0 if family == "quadratic" else 0.0
    is_socp = 1.0 - is_quadratic
    m = max(1.0, parse_float(row, "m", 1.0))
    d = max(1.0, parse_float(row, "d", 1.0))
    active = parse_float(row, "compiled_active_fraction", 0.0)
    oracle_calls = max(1.0, parse_float(row, "oracle_calls", m))
    oracle_iterations = max(0.0, parse_float(row, "oracle_iterations", 0.0))
    inner_tolerance = max(1e-12, parse_float(row, "inner_tolerance", 1e-5))
    return np.array(
        [
            1.0,
            is_quadratic,
            math.log1p(m),
            math.log1p(d),
            active,
            is_socp * math.log1p(m * (d + 1.0) ** 2),
            is_quadratic * math.log1p(m * (d + 1.0) ** 3),
            math.log1p(oracle_calls),
            is_quadratic * math.log1p(oracle_iterations),
            math.log(1.0 / inner_tolerance),
        ],
        dtype=float,
    )


def target_log_uplift(row: dict[str, str], target: str) -> float:
    if target == "core":
        value = parse_float(row, "core_uplift", 1.0)
    else:
        value = parse_float(row, "uplift", 1.0)
    return math.log(max(value, 1e-12))


def is_verified(row: dict[str, str]) -> bool:
    status = row.get("baseline_status", "")
    feasible_rate = parse_float(row, "baseline_final_feasible_rate", 1.0)
    return "infeasible" not in status and feasible_rate >= 1.0


def load_rows(
    paths: Sequence[Path],
    *,
    include_infeasible: bool,
) -> list[tuple[Path, dict[str, str]]]:
    rows: list[tuple[Path, dict[str, str]]] = []
    for path in paths:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if (
                    "uplift" in row
                    and "m" in row
                    and "d" in row
                    and (include_infeasible or is_verified(row))
                ):
                    rows.append((path, row))
    return rows


def fit_ridge(features: np.ndarray, target: np.ndarray, penalty: float) -> np.ndarray:
    regularizer = penalty * np.eye(features.shape[1])
    regularizer[0, 0] = 0.0
    return np.linalg.solve(features.T @ features + regularizer, features.T @ target)


def validate(
    rows: Sequence[tuple[Path, dict[str, str]]],
    *,
    target: str,
    penalty: float,
) -> list[DecisionRow]:
    ordered = sorted(rows, key=lambda item: row_key(item[1], item[0]))
    train = [item for index, item in enumerate(ordered) if index % 2 == 0]
    test = [item for index, item in enumerate(ordered) if index % 2 == 1]
    if not train or not test:
        raise ValueError("need at least two usable benchmark rows")

    x_train = np.vstack([feature_vector(row) for _, row in train])
    y_train = np.array(
        [target_log_uplift(row, target) for _, row in train], dtype=float
    )
    coefficients = fit_ridge(x_train, y_train, penalty)

    output: list[DecisionRow] = []
    for split, split_rows in (("train", train), ("heldout", test)):
        for source, row in split_rows:
            actual = target_log_uplift(row, target)
            predicted = float(feature_vector(row) @ coefficients)
            actual_winner = "compile" if actual > 0.0 else "oracle"
            predicted_winner = "compile" if predicted > 0.0 else "oracle"
            output.append(
                DecisionRow(
                    source=source.name,
                    case=row.get("case", ""),
                    family=row_family(row),
                    baseline=row.get("baseline", ""),
                    cut_policy=row.get("cut_policy", ""),
                    split=split,
                    target=target,
                    actual_winner=actual_winner,
                    predicted_winner=predicted_winner,
                    actual_log_uplift=actual,
                    predicted_log_uplift=predicted,
                    correct=actual_winner == predicted_winner,
                )
            )
    return output


def write_csv(path: Path, rows: Sequence[DecisionRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[field.name for field in fields(rows[0])]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def print_summary(rows: Sequence[DecisionRow]) -> None:
    for split in ("train", "heldout"):
        split_rows = [row for row in rows if row.split == split]
        accuracy = sum(row.correct for row in split_rows) / len(split_rows)
        print(
            f"{split}: {sum(row.correct for row in split_rows)}/{len(split_rows)} ({accuracy:.0%})"
        )
    print("heldout misses:")
    for row in rows:
        if row.split == "heldout" and not row.correct:
            print(
                f"  {row.source}:{row.case} {row.family} "
                f"actual={row.actual_winner} predicted={row.predicted_winner}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="Benchmark summary CSVs.")
    parser.add_argument("--target", choices=("wall", "core"), default="core")
    parser.add_argument("--include-infeasible", action="store_true")
    parser.add_argument("--penalty", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, help="Write row-level predictions to CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.csv, include_infeasible=args.include_infeasible)
    decisions = validate(rows, target=args.target, penalty=args.penalty)
    print_summary(decisions)
    if args.out:
        write_csv(args.out, decisions)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
