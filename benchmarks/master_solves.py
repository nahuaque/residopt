"""Measure incremental promotion and audit predicted savings against paired replays."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from itertools import permutations
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from residopt._promotion import PromotionHistory

if __package__:
    from . import promotion_families as study
else:
    import promotion_families as study


ARMS = ("unlimited", "cost_aware", "rounds")
ORDERS = tuple(permutations(ARMS))


def cases(replication=False):
    rng = np.random.default_rng(27 if replication else 26)
    for index in range(study.SEEDS):
        block = [
            (family, regime, (15000 if replication else 14000) + 100 * i + index)
            for i, family in enumerate(study.FAMILIES)
            for regime in study.REGIMES
        ]
        rng.shuffle(block)
        yield from block


def check_decision(d):
    predicted, avoided, price = (
        d.predicted_master_solves,
        d.avoided_master_solves,
        d.seconds_per_round,
    )
    if not (
        isfinite(predicted)
        and 0 <= avoided <= predicted
        and isfinite(price)
        and price >= 0
    ):
        raise RuntimeError("invalid round forecast")
    batch = [e for e in d.estimates if e.atom_id in d.proposed_atoms]
    if tuple(e.atom_id for e in batch) != d.proposed_atoms or not isclose(
        sum(e.avoided_seconds for e in batch), avoided * price, abs_tol=1e-12
    ):
        raise RuntimeError("inconsistent batch credit")
    if d.selected_atoms and d.selected_atoms != d.proposed_atoms:
        raise RuntimeError("inconsistent selection")


def timed(data, seed, reference):
    rows, values = [], [reference]
    order = np.random.default_rng(seed).permutation(len(ORDERS))
    for repeat, case in enumerate(order):
        for position, arm in enumerate(ORDERS[case]):
            trace = []
            objectives, row = study.trial(arm, data, trace=trace)
            values.append(objectives)
            decisions = [d for report in trace for d in report.promotion_decisions]
            if arm == "rounds":
                for d in decisions:
                    check_decision(d)
            rows.append(
                dict(repeat=repeat, position=position, decisions=len(decisions), **row)
            )
    gap = np.ptp(values, axis=0).max()
    if not np.isfinite(gap) or gap > study.TOLERANCE:
        raise RuntimeError(f"objective mismatch on seed {seed}")
    return [dict(row, max_objective_spread=gap) for row in rows]


def audit(data, seed, reference):
    """Intervene on just the first proposed batch after the initial solve.

    Start both paths with unlimited promotion on solve one. Keep every
    subsequent candidate on cuts except for the one forced intervention.
    """
    decide = PromotionHistory.decide
    proposal = None
    prefix = []
    values = [reference]
    paths = []
    for install in (False, True):
        cursor = 0
        reached = False

        def intervene(history, *args, **kwargs):
            nonlocal proposal, cursor, reached
            d = decide(history, *args, **kwargs)
            names = tuple(e.atom_id for e in d.estimates)
            selected = ()
            if not reached:
                # Replay the first path's choices, even if measured prices
                # change. No future observations inform the forecast.
                key = d.solve_number, d.round_number, names
                if install:
                    if cursor >= len(prefix) or key != prefix[cursor]:
                        raise RuntimeError(
                            "decision paths diverged before intervention"
                        )
                    cursor += 1
                else:
                    prefix.append(key)
                    if d.solve_number > 1 and d.proposed_atoms:
                        check_decision(d)
                        proposal = d
                if d.solve_number == 1:
                    selected = names
                elif proposal is not None and (d.solve_number, d.round_number) == (
                    proposal.solve_number,
                    proposal.round_number,
                ):
                    reached = True
                    if install:
                        selected = proposal.proposed_atoms
            return replace(d, selected_atoms=selected)

        trace = []
        with patch.object(PromotionHistory, "decide", intervene):
            objectives, _ = study.trial("rounds", data, trace=trace)
        values.append(objectives)
        paths.append(trace)
        if proposal is None:
            break
        if not reached:
            raise RuntimeError("missing intervention")
    gap = np.ptp(values, axis=0).max()
    if not np.isfinite(gap) or gap > study.TOLERANCE:
        raise RuntimeError(f"replay objective mismatch on seed {seed}")
    result = dict(
        max_objective_spread=gap,
        solve=None,
        round=None,
        batch="",
        accepted=None,
        forecast=None,
        cuts_only=None,
        promoted=None,
        avoided=None,
    )
    if proposal is not None:
        step = proposal.solve_number
        control, intervention = paths
        if (
            control[0].promotions != intervention[0].promotions
            or [r.rounds for r in control[: step - 1]]
            != [r.rounds for r in intervention[: step - 1]]
            or any(r.promotions for r in control[1:])
            or tuple(a for r in intervention[1:] for a in r.promoted_atoms)
            != proposal.proposed_atoms
        ):
            raise RuntimeError("incorrect replay intervention")
        # Skip the decision solve itself. Every future parameter update
        # needs one master on both paths even if separation is unnecessary.
        cuts, promoted = (sum(r.rounds - 1 for r in path[step:]) for path in paths)
        result.update(
            solve=step,
            round=proposal.round_number,
            batch=" ".join(proposal.proposed_atoms),
            accepted=bool(proposal.selected_atoms),
            forecast=proposal.avoided_master_solves,
            cuts_only=cuts,
            promoted=promoted,
            avoided=cuts - promoted,
        )
    return [result]


def compare(experiment, replication=False):
    for generate in study.FAMILIES.values():
        warmup = generate(
            np.random.default_rng(0), study.REGIMES["large"], study.SOLVES
        )
        study.reference(warmup)
        for arm in ARMS:
            study.trial(arm, warmup)
    results = []
    for i, (family, regime, seed) in enumerate(cases(replication), 1):
        data = study.FAMILIES[family](
            np.random.default_rng(seed), study.REGIMES[regime], study.SOLVES
        )
        ref = study.reference(data)
        for row in experiment(data, seed, ref):
            results.append(dict(family=family, regime=regime, seed=seed, **row))
        if i % 12 == 0:
            print(f"Completed {i} sequences", flush=True)
    return results


def paired(rows, replication=False):
    runs = defaultdict(dict)
    expected = set(cases(replication))
    for r in rows:
        key = r["family"], r["regime"], int(r["seed"])
        if key not in expected or int(r["solves"]) != study.SOLVES:
            raise ValueError("unexpected workload")
        if any(
            not 0 <= float(r[k]) <= study.TOLERANCE
            for k in ("max_objective_spread", "max_violation")
        ):
            raise ValueError("invalid verification")
        repeat, arm = int(r["repeat"]), r["arm"]
        order = np.random.default_rng(key[2]).permutation(len(ORDERS))
        if not 0 <= repeat < len(order) or ORDERS[order[repeat]].index(arm) != int(
            r["position"]
        ):
            raise ValueError("unexpected run order")
        t = float(r["total_seconds"])
        if (
            (arm, repeat) in runs[key]
            or not 0 < float(r["cold_seconds"]) < t
            or not isfinite(t)
        ):
            raise ValueError("duplicate or invalid time")
        runs[key][arm, repeat] = t
    if runs.keys() != expected or any(
        len(run) != len(ARMS) * len(ORDERS) for run in runs.values()
    ):
        raise ValueError("missing trial")
    return {
        k: {arm: median(run[arm, i] for i in range(len(ORDERS))) for arm in ARMS}
        for k, run in runs.items()
    }


def summarize(times):
    for baseline in ARMS[:2]:
        print("Round estimate vs", baseline)
        pair = {k: [r[baseline], r["rounds"]] for k, r in times.items()}
        for g in study.summarize(pair):
            print(
                (
                    "{family} {regime}  {wins}/{n} wins  ratio {ratio:.4f} "
                    "[{low:.4f}, {high:.4f}]"
                ).format(**g)
            )


def score_audit(rows, replication=False):
    """Validate the intervention sample, including the no-proposal cases."""
    expected = set(cases(replication))
    forecasts, observed = [], []
    for r in rows:
        key = r["family"], r["regime"], int(r["seed"])
        if (
            key not in expected
            or not 0 <= float(r["max_objective_spread"]) <= study.TOLERANCE
        ):
            raise ValueError("invalid replay")
        expected.remove(key)
        if not r["batch"]:
            if any(
                r[k] not in ("", None)
                for k in (
                    "solve",
                    "round",
                    "accepted",
                    "forecast",
                    "cuts_only",
                    "promoted",
                    "avoided",
                )
            ):
                raise ValueError("incomplete replay")
            continue
        cuts, promoted = int(r["cuts_only"]), int(r["promoted"])
        forecast = float(r["forecast"])
        if (
            min(cuts, promoted) < 0
            or int(r["avoided"]) != cuts - promoted
            or not 1 < int(r["solve"]) < study.SOLVES
            or int(r["round"]) < 1
            or str(r["accepted"]) not in ("True", "False")
            or not isfinite(forecast)
            or forecast <= 0
        ):
            raise ValueError("invalid intervention")
        forecasts.append(forecast)
        observed.append(cuts - promoted)
    if expected:
        raise ValueError("missing replay")
    return forecasts, observed


def summarize_audit(pairs):
    predicted, actual = np.asarray(pairs)
    if not len(actual):
        print("No proposals to score")
        return
    print(
        f"{len(actual)} proposals, {sum(actual > 0)} saved rounds, "
        f"{sum(actual == 0)} unchanged, {sum(actual < 0)} added rounds"
    )
    print(
        f"Mean forecast {predicted.mean():.3f}, observed {actual.mean():.3f}, "
        f"mean absolute error {np.abs(predicted - actual).mean():.3f}, "
        f"zero forecast error {np.abs(actual).mean():.3f}"
    )


def save(path, results):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replication", action="store_true", help="Use the second set of seeds"
    )
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--csv", type=Path)
    options.add_argument("--summarize", type=Path)
    options.add_argument("--score", type=Path, help="Score an existing replay CSV")
    options.add_argument(
        "--pooled", type=Path, nargs=2, metavar=("INITIAL", "REPLICATION")
    )
    options.add_argument(
        "--audit", type=Path, help="Replay matched interventions to a separate CSV"
    )
    args = parser.parse_args()
    if args.pooled and args.replication:
        parser.error("--pooled already includes the replication")
    if args.score:
        with args.score.open(newline="") as stream:
            summarize_audit(score_audit(csv.DictReader(stream), args.replication))
    elif args.summarize or args.pooled:
        times = {}
        for i, path in enumerate(args.pooled or [args.summarize]):
            with path.open(newline="") as stream:
                times.update(paired(csv.DictReader(stream), args.replication or i == 1))
        summarize(times)
    else:
        path = args.csv or args.audit
        if path.exists():
            parser.error("Choose a new CSV path")
        results = compare(timed if args.csv else audit, args.replication)
        if args.csv:
            summarize(paired(results, args.replication))
        else:
            summarize_audit(score_audit(results, args.replication))
        save(path, results)
