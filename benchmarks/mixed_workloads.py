"""Compare verified strategies on unseen mixtures of LP, SOCP and SDP atoms."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from residopt import CalibratedSelector, Strategy, StrategyDecision

if __package__:
    from . import calibrate_selector as study, hybrid_solver as bench
else:
    import calibrate_selector as study
    import hybrid_solver as bench

DATA = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/selector"
TOLERANCE = 1e-5


def saved(split):
    with (DATA / f"{split}.csv").open() as f:
        return list(csv.DictReader(f))


def size_limit(training):
    """Minimize summed workload medians on quadratic calibration rows only."""
    if not training or any(r["family"] != "quadratic" for r in training):
        raise ValueError("expected quadratic calibration rows")

    def seconds(d):
        return sum(
            float(r["compiled_seconds" if int(r["d"]) <= d else "oracle_seconds"])
            for r in training
        )

    return min(sorted({0, *(int(r["d"]) for r in training)}), key=seconds)


def strategies(limit):
    score_limit = (limit + 1) ** 3 + 1

    def size_rule(description, context):
        score = description.cost.cone_score
        return StrategyDecision(
            Strategy.COMPILE if score <= score_limit else Strategy.ORACLE,
            "training-only size threshold",
            score,
            description.oracle_cost.score,
        )

    # The harness's two calibrated paths accept any selector callback.
    selector = CalibratedSelector()
    return {
        "full": ("full", None, "sdp"),
        "lazy": ("oracle", None, "sdp"),
        "size": ("calibrated", size_rule, "sdp"),
        "selected": ("calibrated", selector, "sdp"),
        "screen_size": ("screened_calibrated", size_rule, "sdp"),
        "screen_selected": ("screened_calibrated", selector, "sdp"),
    }


def formulation_strategies():
    return {
        "full": ("full", None, "sdp"),
        "spectral": ("full", None, "socp"),
        "lazy": ("oracle", None, "socp"),
        "selected": ("calibrated", CalibratedSelector(), "socp"),
        "screen_selected": ("screened_calibrated", CalibratedSelector(), "socp"),
    }


def cases():
    for i, d in enumerate(range(6, 21, 2)):
        for j, (p, fraction, size) in enumerate(((3, 0.5, 4), (6, 0.75, 10))):
            seed = 12001 + 2 * i + j
            yield (
                bench.Case(
                    f"mixed_{seed}", "mixed", p, d, 12, seed, tight_fraction=fraction
                ),
                size,
            )


def measure(case, specs, targets, arms):
    trials = []
    order = list(arms)
    for repeat in range(len(order)):
        for name in order[repeat:] + order[:repeat]:
            strategy, policy, formulation = arms[name]
            row = bench.run_trial(
                case,
                specs,
                targets,
                strategy,
                repeat,
                solver="CLARABEL",
                tolerance=TOLERANCE,
                selector=policy,
                formulation=formulation,
            )
            row["strategy"] = name
            trials.append(row)
    bench.add_agreement_checks(trials)
    return trials


def summarize(case, size, problem, arms, trials):
    expected = {(arm, i) for arm in arms for i in range(len(arms))}
    if (
        len(trials) != len(expected)
        or {(t["strategy"], t["repeat"]) for t in trials} != expected
    ):
        raise ValueError("expected one trial per strategy and rotation")
    for t in trials:
        study._verify(t)
        formulation = arms[t["strategy"]][2]
        if t["formulation"] != formulation or t["quadratic_templates"] != [
            study.TEMPLATES[formulation]
        ] * (case.m // 3):
            raise ValueError("unexpected quadratic template")
        if (
            t["case"] != case.name
            or t["workload_size"] != size
            or t["robust_tolerance"] != TOLERANCE
            or (t["active_fraction"] is not None) != t["strategy"].startswith("screen_")
            or t["max_objective_gap"] is None
            or not 0 <= t["max_objective_gap"] <= 10 * TOLERANCE
        ):
            raise ValueError(f"inconsistent or divergent trial for {case.name}")
    result = dict(
        seed=case.seed,
        base_problem_id=problem,
        p=case.p,
        d=case.d,
        m=case.m,
        tight=case.tight_fraction,
        solves=size,
        verified_solves=size * len(trials),
        max_upper_bound=max(
            c["upper_bound"] for t in trials for s in t["solves"] for c in s["checks"]
        ),
        max_objective_gap=max(t["max_objective_gap"] for t in trials),
    )
    for name in arms:
        runs = [t for t in trials if t["strategy"] == name]
        counts = {t["initial_compiled"] for t in runs}
        if len(counts) != 1:
            raise ValueError("inconsistent plans across repeats")
        result[name] = median(t["total_seconds"] for t in runs)
        result[name + "_compiled"] = counts.pop()
    if (
        result["full_compiled"] != case.m
        or result.get("spectral_compiled", case.m) != case.m
        or result["lazy_compiled"] != 0
    ):
        raise ValueError("incorrect reference plans")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New results directory"
    )
    parser.add_argument("--compare-formulations", action="store_true")
    args = parser.parse_args()
    out = args.output
    training = saved("calibration")
    limit = None if args.compare_formulations else size_limit(training)
    arms = formulation_strategies() if args.compare_formulations else strategies(limit)
    # Regenerate all splits on this machine as well. Hashes of matrix
    # products can differ across BLAS implementations.
    seen = {r["base_problem_id"] for r in training + saved("holdout")}
    seen.update(
        study.problem_id(*bench.instance_data(case, 1))
        for split in ("calibration", "holdout")
        for case, _ in study.cases(split)
    )
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        bench.provenance(),
        tolerance=TOLERANCE,
        solver="CLARABEL",
        size_limit=limit,
        arms=list(arms),
        repeats=len(arms),
        mixed_benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    rows = []
    for case, size in cases():
        specs, targets = bench.instance_data(case, size)
        problem = study.problem_id(specs, targets)
        if problem in seen:
            raise ValueError(f"repeated base problem {case.name}")
        seen.add(problem)
        print(f"Running {case.name} with {size} solves", flush=True)
        trials = measure(case, specs, targets, arms)
        (out / f"{case.name}.json").write_text(json.dumps(trials, allow_nan=False))
        rows.append(summarize(case, size, problem, arms, trials))
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified solves {sum(r['verified_solves'] for r in rows)}")
    for name in arms:
        print(f"{name} {sum(r[name] for r in rows):.3f} s")


if __name__ == "__main__":
    main()
