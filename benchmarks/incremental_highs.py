"""Measure native budget LP insertion with and without a warm simplex basis."""

import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, mean, median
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
POLICIES = tuple(plan for plan in ARMS if plan[1] != "reset")
FIRST_SEED = 10800
N_SEEDS = 2 * len(ARMS)  # Keep the original inputs in both designs.


def orders(index, repeated):
    """Keep the original rotation or pair each of two rotations with its reverse."""
    if not repeated:
        shift = index // 2
        order = ARMS[shift:] + ARMS[:shift]
        yield order[::-1] if index % 2 else order
        return
    for offset in (0, len(POLICIES) // 2):
        shift = (index + offset) % len(POLICIES)
        order = POLICIES[shift:] + POLICIES[:shift]
        yield order
        yield order[::-1]


def rotating_bottlenecks(*, new_scenarios):
    """Cycle through three resources with either one or six exposures per row."""
    nominal = np.repeat(np.eye(3), 6, axis=1)
    prices = -np.ones((18, 18))
    for step in range(18):
        product = 6 * (step % 3) + (step // 3 if new_scenarios else 0)
        prices[step, product] = 1
    return nominal, nominal.copy(), np.ones(3), prices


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


def rotation_audit():
    """Count work on the same rotating bottlenecks with two price sequences."""
    for new in (False, True):
        data = rotating_bottlenecks(new_scenarios=new)
        for arm in ("frozen", "unlimited", "batched"):
            values, row = run(arm, "insert", data)
            # Only one margin is positive. Its coefficient can double.
            if not np.allclose(values, 0.5, atol=TOLERANCE, rtol=0):
                raise RuntimeError("unexpected rotation objective")
            yield "new" if new else "same", row


def compare(cases=CASES, first_seed=FIRST_SEED, *, repeated=False):
    results = []
    plans = POLICIES if repeated else ARMS
    for arm, mode in plans:
        run(arm, mode, instance(0, False))
    for case, (m, n, widths, crowded, spread, solves) in cases.items():
        for i in range(N_SEEDS):
            seed = first_seed + i
            data = instance(
                seed, crowded, m=m, n=n, widths=widths, spread=spread, solves=solves
            )
            values, rows = [], []
            for repeat, sequence in enumerate(orders(i, repeated)):
                by_plan = {}
                for pos, (arm, mode) in enumerate(sequence):
                    objectives, row = run(arm, mode, data)
                    values.append(objectives)
                    if repeated:
                        row["repeat"] = repeat
                    rows.append(dict(case=case, seed=seed, position=pos, **row))
                    by_plan[arm, mode] = row["first_promotions"]
                for mode in ("rebuild", "insert"):
                    if by_plan["unlimited", mode] != by_plan["frozen", mode]:
                        raise RuntimeError(
                            f"initial promotion mismatch for {case} seed {seed}"
                        )
            gap = np.ptp(values, axis=0).max()
            if not np.isfinite(gap) or gap > TOLERANCE:
                raise RuntimeError(f"objective mismatch for {case} seed {seed}")
            results.extend(dict(r, max_objective_spread=gap) for r in rows)
        if not repeated:
            for arm, mode in plans:
                times = [
                    r["total_seconds"]
                    for r in results
                    if (r["case"], r["arm"], r["mode"]) == (case, arm, mode)
                ]
                print(case, arm, mode, f"{median(times) * 1000:.2f} ms", flush=True)
    return results


def paired(rows):
    """Validate either saved design before reducing repeats within each input."""
    groups = defaultdict(dict)
    repeated = None
    for row in rows:
        if repeated is None:
            repeated = "repeat" in row
        elif repeated != ("repeat" in row):
            raise ValueError("mixed timing designs")
        key = row["case"], int(row["seed"])
        trial_id = int(row.get("repeat", 0)), row["arm"], row["mode"]
        if trial_id in groups[key]:
            raise ValueError("duplicate trial")
        if not (
            int(row["solves"]) == 18
            and 0 <= float(row["max_objective_spread"]) <= TOLERANCE
            and isfinite(float(row["max_violation"]))
            and float(row["max_violation"]) <= TOLERANCE
            and 0 < float(row["cold_seconds"]) < float(row["total_seconds"])
            and isfinite(float(row["total_seconds"]))
            and int(row["rounds"]) == int(row["reuses"]) + int(row["builds"])
            and int(row["rounds"]) >= 18
            and 0 <= int(row["final_cuts"]) <= int(row["cuts"])
            and int(row["cuts"]) == int(row["final_cuts"]) + int(row["retired"])
        ):
            raise ValueError("invalid trial")
        groups[key][trial_id] = row
    expected = {(case, FIRST_SEED + i) for case in CASES for i in range(N_SEEDS)}
    if groups.keys() != expected:
        raise ValueError("missing or unexpected input")
    results = {}
    for key, block in groups.items():
        schedule = list(orders(key[1] - FIRST_SEED, repeated))
        if sum(map(len, schedule)) != len(block):
            raise ValueError("wrong number of trials")
        for i, sequence in enumerate(schedule):
            for position, plan in enumerate(sequence):
                row = block.get((i, *plan))
                if row is None or int(row["position"]) != position:
                    raise ValueError("unexpected order")
            for mode in ("rebuild", "insert"):
                frozen = block[i, "frozen", mode]
                simple = block[i, "unlimited", mode]
                if (
                    int(frozen["later_promoted"])
                    or frozen["first_promotions"] != simple["first_promotions"]
                ):
                    raise ValueError("invalid freeze control")
        results[key] = {
            plan: {
                field: median(
                    float(block[i, *plan][field]) for i in range(len(schedule))
                )
                for field in ("total_seconds", "rounds", "cuts")
            }
            for plan in POLICIES
        }
    return results


def summarize(results):
    for case in (*CASES, "all"):
        data = [d for (c, _), d in results.items() if case in (c, "all")]
        for mode in ("rebuild", "insert"):
            print(case, mode, "mean ms, masters, cuts")
            for arm, backend in POLICIES:
                if mode == backend:
                    times, rounds, cuts = (
                        mean(d[arm, mode][k] for d in data)
                        for k in ("total_seconds", "rounds", "cuts")
                    )
                    print(arm, f"{1000 * times:.1f} {rounds:.1f} {cuts:.1f}")
            for arm, baseline in (
                ("unlimited", "frozen"),
                ("recurrence", "unlimited"),
                ("recurrence", "frozen"),
                ("adaptive", "frozen"),
            ):
                ratios = [
                    d[arm, mode]["total_seconds"] / d[baseline, mode]["total_seconds"]
                    for d in data
                ]
                wins = sum(r < 1 for r in ratios)
                print(
                    arm,
                    "/",
                    baseline,
                    f"{geometric_mean(ratios) - 1:+.1%} {wins}/{len(data)}",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--csv", type=Path)
    action.add_argument("--summarize", type=Path)
    action.add_argument("--rotation", action="store_true")
    parser.add_argument(
        "--repeated",
        action="store_true",
        help="Run each of eight policy and backend combinations four times per input",
    )
    args = parser.parse_args()
    if args.repeated and not args.csv:
        parser.error("--repeated requires --csv")
    if args.summarize:
        with args.summarize.open(newline="") as stream:
            summarize(paired(csv.DictReader(stream)))
        parser.exit()
    if args.rotation:
        for scenario, row in rotation_audit():
            print(scenario, row["arm"], "masters", row["rounds"], "cuts", row["cuts"])
        parser.exit()
    if args.csv.exists():
        parser.error("Choose a new CSV path")
    results = compare(repeated=args.repeated)
    if args.repeated:
        summarize(paired(results))
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
