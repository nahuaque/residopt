"""Test a pre-solve choice between full compilation and unlimited promotion."""

import argparse
import csv
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np

if __package__:
    from . import enforcement as base
else:
    import enforcement as base

study = base.study
ARMS = (*base.ARMS, "selector", "initial")
NEW = ("allocation", "procurement")
FAMILIES = (*base.FAMILIES, *NEW)
STRATA = {
    **{f: f for f in base.FAMILIES},
    **{f"{f}_{w}": f for f in NEW for w in ("narrow", "wide")},
}
SHAPES = tuple(STRATA)
SEEDS = 10
FIRST = 17000


def choose(losses):
    """Estimate full LP expansion using only uncertain coefficients."""
    m, n = losses.shape
    return "full" if m + np.count_nonzero(losses) <= max(192, 2 * n) else "unlimited"


def generate(shape, regime, seed):
    rng = np.random.default_rng(seed)
    spread = study.REGIMES[regime]
    solves = study.SOLVES
    if shape == "production":
        a, losses, limits, prices = base.instance(
            seed, True, m=32, n=24, widths=(6, 20), spread=spread, solves=solves
        )
        return study.Instance(a, losses, limits, -prices, 1.0)
    if shape == "blending":
        return study.blending(rng, spread, solves, m=24, n=28, narrow=6)
    if shape == "routing":
        return study.routing(rng, spread, solves, k=24, hubs=10, capacity=3.2)
    if shape == "staffing":
        return study.staffing(rng, spread, solves, periods=16)

    family, width = shape.split("_")
    return portfolio(
        rng, family, spread, solves, m=12, n=48, width={"narrow": 8, "wide": 24}[width]
    )


def portfolio(rng, family, spread, solves, *, m, n, width):
    # Mask after drawing the coefficients to keep the nominal LP identical.
    a = rng.uniform(0.5, 1.5, (m, n))
    losses = a * rng.uniform(0.15, 0.55, (m, n))
    ranks = rng.permuted(np.tile(np.arange(n), (m, 1)), axis=1)
    losses[ranks >= width] = 0
    if family == "allocation":
        # Maximize return with a unit budget and exposure caps. Equal weights
        # remain feasible under any loss vector of budget 2.5.
        limits = (a.sum(axis=1) + 2.5 * 0.55 * 1.5) / n
        costs = study._prices(rng, -rng.uniform(0.5, 1.5, n), spread, solves)
        return study.Instance(
            a, losses, limits, costs, 0.12, np.ones((1, n)), np.ones((solves, 1))
        )
    if family == "procurement":
        # Each group supplies exactly three units. Minimum quality
        # requirements allow for uncertain yields from individual suppliers.
        groups = np.repeat(np.eye(4), n // 4, axis=1)
        costs = study._prices(rng, rng.uniform(0.8, 1.2, n), spread, solves)
        return study.Instance(
            -a,
            losses,
            -0.21 * a.sum(axis=1),
            costs,
            1.0,
            groups,
            np.full((solves, 4), 3.0),
        )
    raise ValueError(family)


def cases():
    rng = np.random.default_rng(60)
    for i in range(SEEDS):
        block = [
            (f, r, FIRST + 100 * FAMILIES.index(STRATA[f]) + i)
            for f in SHAPES
            for r in study.REGIMES
        ]
        rng.shuffle(block)
        yield from block


def orders(seed):
    # Ten-plan balanced Latin square. Pair both rotations with their reverses.
    for offset in (0, 3):
        order = tuple(
            ARMS[(seed + offset + i) % 10] for i in (0, 1, 9, 2, 8, 3, 7, 4, 6, 5)
        )
        yield order
        yield order[::-1]


def trial(arm, data, *, record_sizes):
    chooser = choose if arm == "initial" else None
    values, row = study.trial(arm, data, record_sizes=record_sizes, choose=chooser)
    selected = row.pop("arm")
    decision = row.pop("decision_seconds", 0.0)
    return values, dict(arm=arm, selected=selected, decision_seconds=decision, **row)


def compare_one(shape, regime, seed, *, pilot=False):
    data = generate(shape, regime, seed)
    return base.run_orders(shape, regime, seed, data, orders(seed), trial, pilot=pilot)


def validate(row, data):
    arm = row["arm"]
    expected = arm
    if arm == "initial":
        expected = choose(data.losses)
    elif arm == "selector":
        # All full sizes in this experiment also fit the 1024 active limit.
        size = np.count_nonzero(data.losses) + len(data.losses)
        expected = "full" if size <= 192 else "screened"
    elapsed = float(row["decision_seconds"])
    if (
        row["selected"] != expected
        or not 0 <= elapsed < float(row["cold_seconds"])
        or (arm == "initial") != (elapsed > 0)
    ):
        raise ValueError("invalid initial decision")
    base.validate_trial(dict(row, arm=expected), data)


def paired(rows):
    rows = list(rows)
    times = base.paired_design(rows, cases(), generate, orders, ARMS, validate)
    # Check that dispatch actually reproduced the selected policy's work.
    paths = {}
    for row in rows:
        sequence = row["family"], row["regime"], int(row["seed"])
        key = sequence, int(row["repeat"]), row["selected"]
        if row["arm"] == "initial":
            # Price the decision at the independently timed branch median.
            times[sequence]["chosen_branch"] = times[sequence][row["selected"]]
        if row["arm"] == "selector":
            # The stock selector uses the 192 cutoff here. Replace its
            # screening branch with unlimited for an offline comparison.
            branch = "full" if row["selected"] == "full" else "unlimited"
            times[sequence]["absolute_only"] = times[sequence][branch]
        work = tuple(
            row[k]
            for k in (
                "compiled",
                "first_promotions",
                "promoted",
                "later_promoted",
                "batches",
                "rounds",
                "cuts",
                "final_cuts",
                "rows",
                "cols",
            )
        )
        if paths.setdefault(key, work) != work:
            raise ValueError("selected plan produced different work")
    for plans in times.values():
        plans["best_pair"] = min(plans["full"], plans["unlimited"])
    add_shared_choice(times)
    return times


def add_shared_choice(times):
    """Best hindsight branch required to agree on identical initial LPs."""
    for shape, regime, seed in times:
        if regime == "small":
            pair = [times[shape, r, seed] for r in study.REGIMES]
            branch = min(
                ("full", "unlimited"),
                key=lambda a: geometric_mean(p[a] for p in pair),
            )
            for p in pair:
                p["best_shared"] = p[branch]


def contrast(times, arm, baseline):
    """Resample each family's starting LPs, retaining both widths and update sizes."""
    return base.paired_contrasts(
        times,
        arm,
        baseline,
        STRATA,
        pools={
            "resized": base.FAMILIES,
            "new": tuple(s for s in STRATA if STRATA[s] in NEW),
        },
    )


def summarize(rows):
    rows = list(rows)
    times = paired(rows)
    print("Maximum violation", max(float(r["max_violation"]) for r in rows))
    print(
        "Maximum objective spread", max(float(r["max_objective_spread"]) for r in rows)
    )
    decision = [
        1e6 * float(r["decision_seconds"]) for r in rows if r["arm"] == "initial"
    ]
    print("Choice microseconds, median and maximum", median(decision), max(decision))
    for shape in (*SHAPES, "all"):
        plans = [p for (f, _, _), p in times.items() if f == shape or shape == "all"]
        ratios = [p["chosen_branch"] / p["best_pair"] for p in plans]
        print(
            shape,
            "faster branch",
            ratios.count(1),
            "/",
            len(plans),
            "over 5% slower",
            sum(r > 1.05 for r in ratios),
            "worst ratio",
            round(max(ratios), 4),
            "shared choice misses",
            sum(p["best_shared"] > p["best_pair"] for p in plans),
            "median ms",
            {a: round(1000 * median(p[a] for p in plans), 2) for a in ARMS},
        )
    for arm, baselines in (
        (
            "initial",
            (*base.ARMS, "selector", "best_pair", "best_fixed", "chosen_branch"),
        ),
        ("chosen_branch", ("best_pair", "absolute_only", "best_shared")),
        ("best_shared", ("best_pair",)),
        ("unlimited", ("frozen", "full")),
    ):
        for baseline in baselines:
            print(arm, "/", baseline)
            for x in contrast(times, arm, baseline):
                print(
                    "{family} {regime} {wins}/{n} {ratio:.4f} [{low:.4f}, {high:.4f}]".format(
                        **x
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--csv", type=Path)
    action.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.csv:
        base.measure(args.csv, SHAPES, cases(), compare_one, SEEDS)
    else:
        with args.summarize.open(newline="") as stream:
            summarize(csv.DictReader(stream))
