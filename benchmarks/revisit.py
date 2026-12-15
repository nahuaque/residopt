"""Revisit the remaining budget LP rows once, after two observed updates."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import geometric_mean, mean, median

import numpy as np

if __package__:
    from . import initial_plan as initial
else:
    import initial_plan as initial

base = initial.base
study = initial.study
ARMS = ("full", "unlimited", "initial", "frozen", "finish", "revisit")
FAMILIES = initial.FAMILIES
PREFIX = 3
THRESHOLD = 0.10
SEEDS = 12
FIRST = 18000
# The shape encodes the prefix. The regime column identifies the continuation.
STRATA = {f"{family}_{early}": family for family in FAMILIES for early in study.REGIMES}


def generate(shape, regime, seed):
    family, early = shape.split("_")
    rng = np.random.default_rng(seed)
    solves = study.SOLVES
    spread = study.REGIMES["large"]
    if family == "production":
        a, losses, limits, prices = base.instance(
            seed, True, m=40, n=28, widths=(6, 22), spread=spread, solves=solves
        )
        data = study.Instance(a, losses, limits, -prices, 1.0)
    elif family == "blending":
        data = study.blending(rng, spread, solves, m=30, n=32, narrow=8)
    elif family == "routing":
        data = study.routing(rng, spread, solves, k=22, hubs=9, capacity=3.3)
    elif family == "staffing":
        data = study.staffing(rng, spread, solves, periods=20)
    else:
        data = initial.portfolio(
            rng,
            family,
            spread,
            solves,
            m=16,
            n=48 if family == "procurement" else 56,
            width=32,
        )

    factors = np.full((solves, 1), study.REGIMES[regime] / spread)
    factors[:PREFIX] = study.REGIMES[early] / spread

    def scale(path):
        return None if path is None else path[0] + factors * (path - path[0])

    return replace(data, costs=scale(data.costs), demands=scale(data.demands))


def cases():
    rng = np.random.default_rng(98)
    for i in range(SEEDS):
        block = [
            (shape, r, FIRST + 100 * FAMILIES.index(family) + i)
            for shape, family in STRATA.items()
            for r in study.REGIMES
        ]
        rng.shuffle(block)
        yield from block


def orders(seed):
    for offset in (0, 2):
        order = tuple(ARMS[(seed + offset + i) % 6] for i in (0, 1, 5, 2, 4, 3))
        yield order
        yield order[::-1]


def movement(costs, demands):
    # All initial costs and balances in these generators are nonzero.
    return max(
        float(np.max(np.abs(path[1:] / path[0] - 1)))
        for path in (costs, demands)
        if path is not None
    )


@dataclass
class Checkpoint:
    arm: str
    step = PREFIX
    observed: float = 0.0
    finish: bool = False

    def decide(self, costs, demands):
        """Only the observed costs and balances enter the threshold test."""
        if self.arm == "revisit":
            self.observed = movement(costs, demands)
            self.finish = self.observed > THRESHOLD
        else:
            self.finish = self.arm == "finish"
        return self.finish


def trial(arm, data, *, record_sizes):
    checkpoint = Checkpoint(arm)
    plan = "unlimited" if arm in ("finish", "revisit") else arm
    values, row = study.trial(
        plan,
        data,
        record_sizes=record_sizes,
        choose=initial.choose if arm == "initial" else None,
        checkpoint=checkpoint,
    )
    selected = row.pop("arm")
    decision = row.pop("decision_seconds", 0.0)
    return values, dict(
        arm=arm,
        selected=selected,
        decision_seconds=decision,
        observed=checkpoint.observed,
        finish=int(checkpoint.finish),
        **row,
    )


def compare_one(shape, regime, seed, *, pilot=False):
    data = generate(shape, regime, seed)
    return base.run_orders(shape, regime, seed, data, orders(seed), trial, pilot=pilot)


def validate(row, data):
    """Reconstruct the allowed decision and check the batch and its effects."""
    arm = row["arm"]
    selected = arm
    if arm == "initial":
        selected = initial.choose(data.losses)
    elif arm in ("finish", "revisit"):
        selected = "unlimited"
    checkpoint = Checkpoint(arm)
    finish = checkpoint.decide(
        data.costs[:PREFIX], None if data.demands is None else data.demands[:PREFIX]
    )
    prefix = float(row["prefix_seconds"])
    decision = float(row["decision_seconds"])
    check = float(row["checkpoint_seconds"])
    assembly = float(row["assembly_seconds"])
    if not (
        row["selected"] == selected
        and int(row["finish"]) == int(finish)
        and np.isclose(float(row["observed"]), checkpoint.observed, rtol=0, atol=1e-14)
        and 0 <= decision < float(row["cold_seconds"]) < prefix
        and (decision > 0) == (arm == "initial")
        and check > 0
        and assembly >= 0
        and (assembly > 0) == finish
        and prefix + check + assembly < float(row["total_seconds"])
    ):
        raise ValueError("invalid checkpoint decision or timing")

    m, n = data.losses.shape
    widths = 1 + np.count_nonzero(data.losses, axis=1)
    cols = list(map(int, row["cols"].split()))
    before = int(row["prefix_promoted"])
    completed = int(row["completed"])
    rounds = int(row["prefix_rounds"])
    cuts = int(row["prefix_cuts"])
    base.validate_trial(
        dict(row, arm=selected), data, external_batches=int(completed > 0)
    )
    events = [
        tuple(map(int, e.replace("@", ":").split(":")))
        for e in row["prefix_events"].split()
    ]
    ids = {atom for _, atom, _ in events}
    if not (
        PREFIX <= rounds <= int(row["rounds"]) - (study.SOLVES - PREFIX)
        and 0 <= cuts <= int(row["cuts"])
        and len(events) == len(ids) == before <= int(row["promoted"])
        and all(
            1 <= step <= PREFIX and 0 <= atom < m and 1 <= r <= rounds - PREFIX
            for step, atom, r in events
        )
        and row["first_promotions"]
        == " ".join(f"{a}@{r}" for i, a, r in events if i == 1)
        and (
            selected == "full"
            or all(
                cols[i - 1] == n + sum(widths[a] for step, a, _ in events if step <= i)
                for i in range(1, PREFIX + 1)
            )
        )
        and completed == (m - before if finish else 0)
    ):
        raise ValueError("invalid prefix or completion count")
    native_rows = list(map(int, row["rows"].split()))
    full_rows = (
        2 * n + m + sum(widths) + (0 if data.balance is None else len(data.balance))
    )
    if finish and not (
        int(row["promoted"]) == m
        and int(row["final_cuts"]) == 0
        and int(row["cuts"]) == cuts
        and int(row["rounds"]) == rounds + study.SOLVES - PREFIX
        and all(c == n + sum(widths) for c in cols[PREFIX:])
        and all(r == full_rows for r in native_rows[PREFIX:])
    ):
        raise ValueError("incomplete exact continuation")


def paired(rows):
    """Check that the measured decisions actually replay the two controls."""
    rows = list(rows)
    times = base.paired_design(
        rows, cases(), generate, orders, ARMS, validate, fixed=()
    )
    prefixes = {}
    paths = {}
    for row in rows:
        shape, regime, seed = row["family"], row["regime"], int(row["seed"])
        key = shape, regime, seed
        # The two continuations must agree through solve three, even across
        # different policies that start with the same enforcement plan.
        prefix = tuple(
            row[k]
            for k in (
                "prefix_promoted",
                "prefix_rounds",
                "prefix_cuts",
                "prefix_events",
            )
        ) + tuple(tuple(row[k].split()[:PREFIX]) for k in ("rows", "cols"))
        group = shape, seed, row["selected"]
        if prefixes.setdefault(group, prefix) != prefix:
            raise ValueError("unmatched prefix")
        branch = "finish" if int(row["finish"]) else row["selected"]
        work = tuple(
            row[k]
            for k in (
                "rounds",
                "cuts",
                "final_cuts",
                "promoted",
                "completed",
                "batches",
                "rows",
                "cols",
            )
        )
        if paths.setdefault((key, branch), work) != work:
            raise ValueError("unmatched continuation")
        if row["arm"] == "revisit":
            times[key]["chosen"] = times[key][branch]
    add_bounds(times)
    return times


def add_bounds(times):
    """Timing references, never supplied to a running policy."""

    def best(group):
        return min(
            ("finish", "unlimited"), key=lambda a: geometric_mean(p[a] for p in group)
        )

    by_start = defaultdict(list)
    by_prefix = defaultdict(list)
    for (shape, _, seed), plans in times.items():
        # Seeds are unique to one family, shared by all four paths.
        by_start[seed].append(plans)
        by_prefix[shape, seed].append(plans)
        plans["best_path"] = min(plans["finish"], plans["unlimited"])
    for groups, name in ((by_start, "best_start"), (by_prefix, "best_prefix")):
        for group in groups.values():
            winner = best(group)
            for plans in group:
                plans[name] = plans[winner]


def reversals(times, factor=1.0):
    """Count prefixes where a different branch wins each future by a given factor."""
    counts = defaultdict(int)
    for shape, regime, seed in times:
        if regime == "small":
            pair = [times[shape, r, seed] for r in study.REGIMES]
            ratios = [p["finish"] / p["unlimited"] for p in pair]
            if min(ratios) < 1 / factor and max(ratios) > factor:
                counts[STRATA[shape]] += 1
    return dict(counts)


def contrast(times, arm, baseline):
    """Draw starting LPs within families, retaining all four continuations."""
    rng = np.random.default_rng(99)
    pooled = []
    for family in FAMILIES:
        seeds = sorted({s for f, _, s in times if STRATA[f] == family})
        paths = [
            [
                times[f"{family}_{early}", late, s]
                for early in ("small", "large")
                for late in ("small", "large")
            ]
            for s in seeds
        ]
        ratios = np.array([[p[arm] / p[baseline] for p in path] for path in paths])
        draws = rng.integers(len(seeds), size=(10000, len(seeds)))
        logs = np.log(ratios)[draws]
        pooled.append((ratios, logs))
        for i, label in enumerate(
            ("small-small", "small-large", "large-small", "large-large")
        ):
            yield base.interval(family, label, ratios[:, i], logs[:, :, i])
        yield base.interval(family, "all", ratios, logs)
    ratios = np.vstack([v for v, _ in pooled])
    logs = np.concatenate([v for _, v in pooled], axis=1)
    for name, ids in (
        ("small-small", [0]),
        ("small-large", [1]),
        ("large-small", [2]),
        ("large-large", [3]),
        ("early-small", [0, 1]),
        ("early-large", [2, 3]),
        ("stable", [0, 3]),
        ("switched", [1, 2]),
        ("all", [0, 1, 2, 3]),
    ):
        yield base.interval("all", name, ratios[:, ids], logs[:, :, ids])


def work_by_family(rows):
    """Use one median per sequence and plan, averaged across a family's paths."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"], r["regime"], int(r["seed"]), r["arm"]].append(r)
    for family in FAMILIES:
        for arm in ("full", "unlimited", "finish", "revisit"):
            runs = [
                v
                for (f, _, _, a), v in groups.items()
                if STRATA[f] == family and a == arm
            ]

            def average(field):
                return mean(median(float(r[field]) for r in v) for v in runs)

            yield dict(
                family=family,
                arm=arm,
                prefix_ms=1000 * average("prefix_seconds"),
                rest_ms=1000
                * mean(
                    median(
                        float(r["total_seconds"]) - float(r["prefix_seconds"])
                        for r in v
                    )
                    for v in runs
                ),
                assembled_ms=1000 * average("assembly_seconds"),
                completed=average("completed"),
                remaining_masters=average("rounds") - average("prefix_rounds"),
            )


def summarize(rows):
    rows = list(rows)
    times = paired(rows)
    print("Maximum violation", max(float(r["max_violation"]) for r in rows))
    print(
        "Maximum objective spread", max(float(r["max_objective_spread"]) for r in rows)
    )
    revisit = [r for r in rows if r["arm"] == "revisit"]
    print(
        "Checkpoint median microseconds",
        median(float(r["checkpoint_seconds"]) * 1e6 for r in revisit),
    )
    print(
        "Nonempty batches",
        sum(int(r["completed"]) > 0 for r in revisit if int(r["repeat"]) == 0),
    )
    for factor in (1, 1.05):
        counts = reversals(times, factor)
        print("Reversals at factor", factor, sum(counts.values()), counts)
    print(
        "Faster continuation chosen",
        sum(p["chosen"] == p["best_path"] for p in times.values()),
    )
    for x in work_by_family(rows):
        print(
            "{family} {arm} prefix_ms={prefix_ms:.3f} rest_ms={rest_ms:.3f} assembled_ms={assembled_ms:.3f} completed={completed:.2f} remaining_masters={remaining_masters:.2f}".format(
                **x
            )
        )
    for family in (*FAMILIES, "all"):
        plans = [
            p
            for (shape, _, _), p in times.items()
            if family == "all" or STRATA[shape] == family
        ]
        print(
            family,
            "median ms",
            {a: round(1000 * median(p[a] for p in plans), 2) for a in ARMS},
        )
    for arm, baselines in (
        ("revisit", (*ARMS[:-1], "chosen", "best_path")),
        ("finish", ("unlimited", "full")),
        ("unlimited", ("frozen",)),
        ("chosen", ("best_prefix", "best_path")),
        ("best_start", ("best_prefix",)),
        ("best_prefix", ("best_path",)),
        ("best_path", ("full", "unlimited", "initial")),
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
        base.measure(args.csv, STRATA, cases(), compare_one, SEEDS)
    else:
        with args.summarize.open(newline="") as stream:
            summarize(csv.DictReader(stream))
