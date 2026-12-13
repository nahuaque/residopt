"""Trace promotion timing and isolate the effect of changes after solve one."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median, geometric_mean
from unittest.mock import patch

import numpy as np
from residopt import CompiledModel

if __package__:
    from .budgeted_linear import SELECTOR_CASES, instance, trial, TOLERANCE
else:
    from budgeted_linear import SELECTOR_CASES, instance, trial, TOLERANCE

FOLDER = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/budget"
CASES = {
    "few": (96, 48, 12, False, 0.02, 6),
    "crowded": (96, 48, 12, True, 0.02, 6),
    "shifting": (96, 48, 12, True, 0.35, 6),
    "few_shifting": (96, 48, 12, False, 0.35, 6),
}


def generate(seed, spec):
    m, n, widths, crowded, spread, solves = spec
    return instance(
        seed, crowded, m=m, n=n, widths=widths, spread=spread, solves=solves
    )


def measured(arm, data, freeze=False):
    old_solve = CompiledModel.solve
    steps = []

    def trace(model, **kwargs):
        # The only experimental change. Keep cuts, compiled rows, verification,
        # solver workspace and the first solve's decisions exactly as before.
        if freeze and len(steps) == 1:
            model._violation_counts.clear()
        value = old_solve(model, **kwargs)
        report = model.solve_report
        if not report.robust_feasible or len(report.checks) != len(model.atoms):
            raise RuntimeError("expected verification of every original row")
        steps.append([(e.atom_id, e.round_number) for e in report.promotions])
        return value

    with patch.object(CompiledModel, "solve", trace):
        objectives, out = trial(
            arm, *data, backend="persistent_highs", track_promotion=True
        )
    if len(steps) != 6:
        raise RuntimeError("expected six solves")
    return objectives, out, steps


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(output):
    results = []
    for study, cases, arms in [
        ("selector", SELECTOR_CASES, ["selector", "adaptive"]),
        ("promotion", CASES, ["adaptive", "unlimited"]),
    ]:
        with (FOLDER / (study + ".csv")).open() as stream:
            saved = list(csv.DictReader(stream))
        for arm in arms:
            traces = []
            for row in saved:
                if row["arm"] != arm or row["case"] == "single":
                    continue
                case, seed = row["case"], int(row["seed"])
                _, out, steps = measured(arm, generate(seed, cases[case]))
                for key, v in out.items():
                    if key.endswith("seconds"):
                        continue
                    if ("" if v is None else str(v)) != row[key]:
                        raise RuntimeError(
                            f"replay differs on {study} {arm} {case} {seed} {key}"
                        )
                traces.append(steps)
                for i, step in enumerate(steps, 1):
                    results.append(
                        dict(
                            study=study,
                            arm=arm,
                            case=case,
                            seed=seed,
                            solve=i,
                            promotions=len(step),
                            events=" ".join(f"{a}@{r}" for a, r in step),
                        )
                    )
            print(
                study,
                arm,
                "runs",
                len(traces),
                "any first",
                sum(bool(t[0]) for t in traces),
                "any later",
                sum(any(t[1:]) for t in traces),
                "promoted rows by solve",
                [sum(len(t[i]) for t in traces) for i in range(6)],
                "rounds first",
                Counter(r for t in traces for _, r in t[0]),
                flush=True,
            )
    write(output, results)


def compare(output):
    # Matched pairs run in both directions twice. Warmups excluded.
    raw = []
    for freeze in (False, True):
        measured("unlimited", generate(0, CASES["crowded"]), freeze)
    for case, spec in CASES.items():
        for seed in range(9400, 9410):
            data = generate(seed, spec)
            for repeat in range(4):
                pair = {}
                for pos in range(2):
                    freeze = bool((repeat + pos + seed) % 2)
                    values, r, steps = measured("unlimited", data, freeze)
                    if freeze and any(steps[1:]):
                        raise RuntimeError("promotion occurred after freeze")
                    pair[freeze] = (values, r, steps)
                    raw.append(
                        dict(
                            case=case,
                            seed=seed,
                            repeat=repeat,
                            order=pos,
                            policy="frozen" if freeze else "continue",
                            first_promoted=len(steps[0]),
                            later_promoted=sum(map(len, steps[1:])),
                            later_seconds=r["total_seconds"] - r["cold_seconds"],
                            **r,
                        )
                    )
                if pair[False][2][0] != pair[True][2][0]:
                    raise RuntimeError("first solve promotions differ")
                gap = np.max(np.abs(np.subtract(pair[False][0], pair[True][0])))
                if not np.isfinite(gap) or gap > TOLERANCE:
                    raise RuntimeError(f"objective mismatch for {case} seed {seed}")
                for r in raw[-2:]:
                    r["max_objective_spread"] = gap
        print("completed", case, flush=True)
    write(output, raw)
    print(
        "max errors",
        max(r["max_violation"] for r in raw),
        max(r["max_objective_spread"] for r in raw),
    )
    for group in [*CASES, "all", "changed"]:
        sub = [r for r in raw if r["case"] == group or group in ("all", "changed")]
        keys = sorted(
            set(
                (r["case"], r["seed"])
                for r in sub
                if group != "changed" or r["later_promoted"]
            )
        )
        print(group, len(keys))
        for metric in ["total_seconds", "later_seconds"]:

            def med(key, label):
                return median(
                    r[metric] * 1000
                    for r in sub
                    if (r["case"], r["seed"]) == key and r["policy"] == label
                )

            cont = [med(k, "continue") for k in keys]
            frozen = [med(k, "frozen") for k in keys]
            ratios = [a / b for a, b in zip(cont, frozen, strict=True)]
            print(
                metric,
                "continue then freeze medians ms",
                round(median(cont), 3),
                round(median(frozen), 3),
                "sum ms",
                round(sum(cont), 3),
                round(sum(frozen), 3),
                "gm continue / frozen",
                round(geometric_mean(ratios), 4),
                "continue wins",
                sum(v < 1 for v in ratios),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("trace", "compare"))
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.csv.exists():
        parser.error("Choose a new CSV path")
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    {"trace": replay, "compare": compare}[args.study](args.csv)
