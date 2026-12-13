"""Measure native budget LP insertion with and without a warm simplex basis."""

import argparse
import csv
from pathlib import Path
from statistics import median
from unittest.mock import patch

import highspy as hp
import numpy as np

from residopt._highs import PersistentHighs

if __package__:
    from .budgeted_linear import RECURRENCE_CASES, TOLERANCE, instance, trial
else:
    from budgeted_linear import RECURRENCE_CASES, TOLERANCE, instance, trial

ARMS = (
    ("adaptive", "rebuild"),
    ("adaptive", "insert"),
    ("frozen", "rebuild"),
    ("frozen", "insert"),
    ("unlimited", "rebuild"),
    ("unlimited", "reset"),
    ("unlimited", "insert"),
    ("recurrence", "rebuild"),
    ("recurrence", "insert"),
)
CASES = {k: RECURRENCE_CASES[k] for k in ("mixed_long", "shifting_long", "few_long")}


def run(arm, mode, data):
    def measure():
        return trial(
            arm,
            *data,
            backend="persistent_highs",
            track_cost=True,
            incremental_highs=mode != "rebuild",
            track_native=True,
        )

    if mode == "reset":
        # A benchmark intervention only. Keep the model and all installed
        # rows identical, but discard the basis after each insertion.
        extend = PersistentHighs._extend

        def reset(workspace, blocks, x_size, had_basis):
            extend(workspace, blocks, x_size, False)
            if (
                workspace._highs.setBasis() != hp.HighsStatus.kOk
                or workspace._highs.getBasis().valid
            ):
                raise RuntimeError("could not reset the basis")

        with patch.object(PersistentHighs, "_extend", reset):
            objectives, row = measure()
    else:
        objectives, row = measure()
    if row["bases_preserved"] + row["bases_repaired"] > row["promotion_updates"]:
        raise RuntimeError("invalid basis accounting")
    return objectives, dict(mode=mode, **row)


def compare(cases=CASES, first_seed=10800):
    results = []
    for arm, mode in ARMS:
        run(arm, mode, instance(0, False))
    for case, (m, n, widths, crowded, spread, solves) in cases.items():
        for i in range(2 * len(ARMS)):
            seed = first_seed + i
            data = instance(
                seed, crowded, m=m, n=n, widths=widths, spread=spread, solves=solves
            )
            shift = i // 2
            order = ARMS[shift:] + ARMS[:shift]
            if i % 2:
                order = order[::-1]
            values, rows = [], []
            for pos, (arm, mode) in enumerate(order):
                objectives, row = run(arm, mode, data)
                values.append(objectives)
                rows.append(dict(case=case, seed=seed, position=pos, **row))
            gap = np.ptp(values, axis=0).max()
            if not np.isfinite(gap) or gap > TOLERANCE:
                raise RuntimeError(f"objective mismatch for {case} seed {seed}")
            by_plan = {(r["arm"], r["mode"]): r for r in rows}
            for mode in ("rebuild", "insert"):
                continued = by_plan["unlimited", mode]
                frozen = by_plan["frozen", mode]
                if continued["first_promotions"] != frozen["first_promotions"]:
                    raise RuntimeError(
                        f"initial promotion mismatch for {case} seed {seed}"
                    )
            results.extend(dict(r, max_objective_spread=gap) for r in rows)
        for arm, mode in ARMS:
            times = [
                r["total_seconds"]
                for r in results
                if (r["case"], r["arm"], r["mode"]) == (case, arm, mode)
            ]
            print(case, arm, mode, f"{median(times) * 1000:.2f} ms", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.csv.exists():
        parser.error("Choose a new CSV path")
    results = compare()
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
