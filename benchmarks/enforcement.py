"""Compare fixed and adaptive enforcement on matched repeated robust LPs."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import numpy as np

if __package__:
    from . import promotion_families as study
    from .budgeted_linear import instance
else:
    import promotion_families as study
    from budgeted_linear import instance

FIXED = ("full", "cuts", "screened", "width")
ARMS = FIXED + ("one_batch", "frozen", "unlimited", "rounds")
FAMILIES = ("production", *study.FAMILIES)
FIRST = 16000
SEEDS = 16


def generate(family, regime, seed):
    spread = study.REGIMES[regime]
    if family == "production":
        nominal, losses, limits, prices = instance(
            seed, True, m=48, n=32, widths=(6, 24), spread=spread, solves=study.SOLVES
        )
        return study.Instance(nominal, losses, limits, -prices, 1.0)
    return study.FAMILIES[family](np.random.default_rng(seed), spread, study.SOLVES)


def orders(seed):
    # Balance position and preceding plan across each eight seeds.
    for offset in (0, 2):
        sequence = tuple(
            ARMS[(seed + offset + i) % 8] for i in (0, 1, 7, 2, 6, 3, 5, 4)
        )
        yield sequence
        yield sequence[::-1]


def cases():
    rng = np.random.default_rng(39)
    for i in range(SEEDS):
        block = [
            (f, r, FIRST + 100 * j + i)
            for j, f in enumerate(FAMILIES)
            for r in study.REGIMES
        ]
        rng.shuffle(block)
        yield from block


def compare_one(family, regime, seed, *, pilot=False):
    return run_orders(
        family,
        regime,
        seed,
        generate(family, regime, seed),
        orders(seed),
        study.trial,
        pilot=pilot,
    )


def run_orders(family, regime, seed, data, schedule, trial, *, pilot=False):
    """Time fresh models against one reference path for the matched orders."""
    values = [study.reference(data)]
    rows = []
    for repeat, order in enumerate(schedule):
        first = {}
        for position, arm in enumerate(order):
            objectives, row = trial(arm, data, record_sizes=True)
            values.append(objectives)
            first[arm] = row["first_promotions"]
            rows.append(
                dict(
                    family=family,
                    regime=regime,
                    seed=seed,
                    repeat=repeat,
                    position=position,
                    **row,
                )
            )
        if first["unlimited"] != first["frozen"]:
            raise RuntimeError("unmatched first solve")
        if pilot:
            break
    gap = np.ptp(values, axis=0).max()
    if not np.isfinite(gap) or gap > study.TOLERANCE:
        raise RuntimeError(f"objective mismatch on {family} {regime} {seed}")
    return [dict(row, max_objective_spread=gap) for row in rows]


def compare(path):
    measure(path, FAMILIES, cases(), compare_one, SEEDS)


def measure(path, families, inputs, run, seeds):
    if path.exists():
        raise FileExistsError(path)
    block = len(families) * len(study.REGIMES)
    for family in families:
        run(family, "large", 42, pilot=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as stream:
        writer = None
        for index, key in enumerate(inputs, 1):
            rows = run(*key)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            if index % block == 0:
                print(f"Finished {index // block}/{seeds} seed blocks", flush=True)


def validate_trial(row, data, *, external_batches=0):
    """Check policy invariants, verification fields and native dimensions."""
    arm = row["arm"]
    m, n = data.nominal.shape
    widths = np.count_nonzero(data.losses, axis=1)
    compiled = int(row["compiled"])
    promoted = int(row["promoted"])
    later = int(row["later_promoted"])
    cuts = int(row["cuts"])
    retained = int(row["final_cuts"])
    batches = int(row["batches"])
    columns = int(row["columns"])
    extra_rounds = int(row["rounds"]) - study.SOLVES
    first = [
        tuple(map(int, event.split("@"))) for event in row["first_promotions"].split()
    ]
    ids = {atom for atom, _ in first}
    if not (
        int(row["solves"]) == study.SOLVES
        and 0 <= float(row["max_objective_spread"]) <= study.TOLERANCE
        and 0 <= float(row["max_violation"]) <= study.TOLERANCE
        and 0 <= later <= promoted <= m - compiled <= m
        and 0 <= retained <= cuts
        and len(ids) == len(first) == promoted - later
        and all(0 <= atom < m and 2 <= step <= extra_rounds for atom, step in first)
        and len({step for _, step in first})
        <= batches - external_batches
        <= extra_rounds
        and batches <= promoted
        and bool(batches) == bool(promoted)
        and bool(columns) == bool(promoted)
        and columns >= promoted
        and (arm not in FIXED or (not promoted and cuts == retained))
        and (arm in FIXED or compiled == 0)
        and (
            arm != "full"
            or (compiled == m and cuts == 0 and int(row["rounds"]) == study.SOLVES)
        )
        and (arm != "cuts" or compiled == 0)
        and (arm != "width" or compiled == sum(widths <= study.WIDTH))
        and (arm != "frozen" or later == 0)
        and (arm != "one_batch" or batches <= 1)
    ):
        raise ValueError("invalid trial or policy")
    total = float(row["total_seconds"])
    screen = float(row["screening_seconds"])
    if not (
        0 < float(row["cold_seconds"]) < total < float("inf")
        and 0 <= screen < float(row["cold_seconds"])
        and (screen > 0) == (arm == "screened")
        and 0 < float(row["verification_seconds"]) <= total
        and 0 < float(row["master_seconds"]) <= total
        and 0 <= float(row["promotion_seconds"]) <= total
    ):
        raise ValueError("invalid elapsed time")
    rows = list(map(int, row["rows"].split()))
    cols = list(map(int, row["cols"].split()))
    base = 2 * n + m + (0 if data.balance is None else len(data.balance))
    # Each new auxiliary adds one native row. Cuts can be retired.
    if not (
        len(rows) == len(cols) == study.SOLVES
        and cols == sorted(cols)
        and min(cols) >= n
        and all(r >= base + c - n for r, c in zip(rows, cols))
        and rows[-1] == base + cols[-1] - n + retained
        and (arm in FIXED or cols[0] == n + sum(widths[i] + 1 for i in ids))
        and (arm in FIXED or cols[-1] == n + columns)
        and (arm not in FIXED or cols[-1] == cols[0])
        and (arm != "full" or cols[-1] == n + sum(widths + 1))
        and (arm != "width" or cols[-1] == n + sum(widths[widths <= study.WIDTH] + 1))
    ):
        raise ValueError("inconsistent native dimensions")


def paired(rows):
    """Require the complete balanced design and reduce only within inputs."""
    return paired_design(rows, cases(), generate, orders, ARMS, validate_trial)


def paired_design(rows, inputs, generate, orders, arms, validate, *, fixed=FIXED):
    """Audit the shared controls before aggregating any repeated measurements."""
    groups = defaultdict(dict)
    expected = set(inputs)
    for row in rows:
        key = row["family"], row["regime"], int(row["seed"])
        trial = int(row["repeat"]), row["arm"]
        if key not in expected or trial in groups[key]:
            raise ValueError("unexpected or duplicate trial")
        groups[key][trial] = row
    if groups.keys() != expected:
        raise ValueError("missing inputs")
    results = {}
    for key, block in groups.items():
        data = generate(*key)
        schedule = list(orders(key[-1]))
        if len(block) != len(arms) * len(schedule):
            raise ValueError("missing trials")
        for i, sequence in enumerate(schedule):
            for position, arm in enumerate(sequence):
                row = block.get((i, arm))
                if row is None or int(row["position"]) != position:
                    raise ValueError("incorrect trial order")
                validate(row, data)
            if (
                block[i, "frozen"]["first_promotions"]
                != block[i, "unlimited"]["first_promotions"]
            ):
                raise ValueError("unmatched first solve")
        times = {
            a: median(float(block[i, a]["total_seconds"]) for i in range(len(schedule)))
            for a in arms
        }
        if fixed:
            times["best_fixed"] = min(times[a] for a in fixed)
        results[key] = times
    return results


def contrast(times, arm, baseline):
    """Stratified paired bootstrap, drawing both update sizes together."""
    yield from paired_contrasts(times, arm, baseline, {f: f for f in FAMILIES})


def paired_contrasts(times, arm, baseline, strata, *, pools=None):
    """Map each shape to a family, resampling all its variants together."""
    rng = np.random.default_rng(99)
    samples = {}
    blocks = {}
    for shape, family in strata.items():
        seeds = sorted(s for f, r, s in times if f == shape and r == "small")
        if family not in samples:
            samples[family] = seeds, rng.integers(len(seeds), size=(10000, len(seeds)))
        expected, indices = samples[family]
        if seeds != expected:
            raise ValueError("unmatched seeds within family")
        pairs = [[times[shape, r, s] for r in study.REGIMES] for s in seeds]
        ratios = np.array([[p[arm] / p[baseline] for p in pair] for pair in pairs])
        logs = np.log(ratios)[indices]
        blocks[shape] = (ratios, logs)
        for i, regime in enumerate(study.REGIMES):
            yield interval(shape, regime, ratios[:, i], logs[:, :, i])
        yield interval(shape, "both", ratios, logs)
    for name, shapes in {**(pools or {}), "all": strata}.items():
        yield interval(
            name,
            "both",
            np.vstack([blocks[s][0] for s in shapes]),
            np.concatenate([blocks[s][1] for s in shapes], axis=1),
        )


def interval(family, regime, ratios, logs):
    low, high = np.exp(
        np.quantile(logs.reshape(len(logs), -1).mean(axis=1), [0.025, 0.975])
    )
    return dict(
        family=family,
        regime=regime,
        wins=int((ratios < 1).sum()),
        n=ratios.size,
        ratio=np.exp(np.log(ratios).mean()),
        low=low,
        high=high,
    )


def metrics(rows):
    """Reduce repeats within each sequence before averaging work by family."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["regime"], int(row["seed"]), row["arm"]].append(row)
    for family in FAMILIES:
        for arm in ARMS:
            samples = [
                v for (f, _, _, a), v in groups.items() if f == family and a == arm
            ]

            def average(field, step=None):
                return mean(
                    median(
                        float(r[field] if step is None else r[field].split()[step])
                        for r in repeats
                    )
                    for repeats in samples
                )

            yield dict(
                family=family,
                arm=arm,
                **{
                    field: average(field)
                    for field in (
                        "total_seconds",
                        "cold_seconds",
                        "verification_seconds",
                        "screening_seconds",
                        "rounds",
                        "cuts",
                        "compiled",
                        "promoted",
                        "later_promoted",
                    )
                },
                **{
                    f"{field}_{step + 1}": average(field, step)
                    for field in ("rows", "cols")
                    for step in (0, 8, 17)
                },
            )


def summarize(rows):
    rows = list(rows)
    times = paired(rows)
    print("Maximum violation", max(float(r["max_violation"]) for r in rows))
    print(
        "Maximum objective spread", max(float(r["max_objective_spread"]) for r in rows)
    )
    later = {
        (r["family"], r["regime"], r["seed"])
        for r in rows
        if r["arm"] == "unlimited" and int(r["later_promoted"])
    }
    print("Sequences with later unlimited promotions", len(later))
    for family in FAMILIES:
        winners = Counter(
            min(FIXED, key=plan.get) for (f, _, _), plan in times.items() if f == family
        )
        print(family, "fastest fixed counts", dict(winners))
        for regime in study.REGIMES:
            plans = [p for (f, r, _), p in times.items() if (f, r) == (family, regime)]
            print(
                family,
                regime,
                "median ms",
                {
                    a: round(median(p[a] for p in plans) * 1000, 2)
                    for a in (*ARMS, "best_fixed")
                },
            )
    for record in metrics(rows):
        print(
            "Mean",
            " ".join(
                f"{k}={v:.6g}" if isinstance(v, float) else str(v)
                for k, v in record.items()
            ),
        )
    for arm, baselines in (
        ("unlimited", ("frozen", *FIXED, "one_batch", "best_fixed")),
        ("rounds", ("unlimited", "best_fixed")),
    ):
        for baseline in baselines:
            print(arm, "/", baseline)
            for x in contrast(times, arm, baseline):
                print(
                    "{family} {regime} {wins}/{n} {ratio:.4f} [{low:.4f}, {high:.4f}]".format(
                        **x
                    )
                )


def memory_worker(family, arm):
    """Measure whole-process high-water RSS without contaminating paired timings."""
    import gc
    import resource

    def peak():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024

    before = peak()
    worst = 0.0
    values = []
    for key in cases():
        if key[0] != family:
            continue
        gc.collect()
        objectives, row = study.trial(arm, generate(*key), record_sizes=True)
        values.append(objectives)
        worst = max(worst, row["max_violation"])
    return dict(
        family=family,
        arm=arm,
        start_bytes=before,
        peak_bytes=peak(),
        max_violation=worst,
        values=values,
    )


def memory(path):
    """Use a fresh interpreter per family and plan, checking objectives in the parent."""
    if sys.platform not in ("darwin", "linux"):
        raise RuntimeError("RSS study supports Linux and macOS")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as stream:
        writer = None
        for family in FAMILIES:
            reference = np.array(
                [study.reference(generate(*key)) for key in cases() if key[0] == family]
            )
            for arm in ARMS:
                raw = subprocess.check_output(
                    [sys.executable, __file__, "--worker", family, arm], text=True
                )
                row = json.loads(raw)
                values = np.array(row.pop("values"))
                if values.shape != reference.shape or not np.allclose(
                    values, reference, atol=study.TOLERANCE, rtol=0
                ):
                    raise RuntimeError("memory replay objective mismatch")
                row["max_objective_error"] = np.abs(values - reference).max()
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            print(f"Finished memory replay for {family}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--csv", type=Path)
    action.add_argument("--summarize", type=Path)
    action.add_argument("--memory", type=Path)
    action.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.csv:
        compare(args.csv)
    elif args.memory:
        memory(args.memory)
    elif args.worker:
        print(json.dumps(memory_worker(*args.worker)))
    else:
        with args.summarize.open(newline="") as stream:
            summarize(csv.DictReader(stream))
