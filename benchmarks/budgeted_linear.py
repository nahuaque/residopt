"""Compare verified budget LP strategies on synthetic product mixes."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import cvxpy as cp
import numpy as np
from scipy import sparse

from residopt import (
    BudgetedLinearAtom,
    BudgetPromotionPolicy,
    BudgetSupportAtom,
    CostAwarePromotionPolicy,
    LPStrategySelector,
    ResidualCompiler,
)
from residopt._promotion import PromotionHistory

TOLERANCE = 1e-6
SOLVER = dict(
    solver="HIGHS",
    threads=1,
    primal_feasibility_tolerance=1e-8,
    dual_feasibility_tolerance=1e-8,
)
ARMS = (
    "dense",
    "individual",
    "batched",
    "screened_individual",
    "screened",
    "vectorized",
)
PROMOTION_ARMS = ("batched", "screened", "cuts", "adaptive", "unlimited")
SELECTOR_ARMS = ("batched", "screened", "cuts", "adaptive", "selector")
COST_ARMS = (*PROMOTION_ARMS, "frozen", "cost_aware")
RECURRENCE_ARMS = ("adaptive", "cost_aware", "recurrence")
COST_CASES = {
    "few": (96, 48, 12, False, 0.02, 6),
    "crowded": (96, 48, 12, True, 0.02, 6),
    "few_shifting": (96, 48, 12, False, 0.35, 6),
    "shifting": (96, 48, 12, True, 0.35, 6),
    "few_long": (96, 48, 12, False, 0.35, 18),
    "shifting_long": (96, 48, 12, True, 0.35, 18),
    "mixed_long": (120, 52, (6, 44), True, 0.35, 18),
}
RECURRENCE_CASES = {
    "mixed_long": COST_CASES["mixed_long"],
    "mixed_three": (108, 48, (5, 16, 40), True, 0.35, 18),
    "mixed_stable": (120, 52, (6, 44), True, 0.02, 18),
    "shifting_long": COST_CASES["shifting_long"],
    "few_long": COST_CASES["few_long"],
}

# Separate test seeds and shapes from the pilot used to choose size limits.
# Each tuple gives resources, products, uncertain widths, crowded limits,
# margin spread and solve count. A tuple of widths alternates by row.
SELECTOR_CASES = {
    "small": (16, 16, 6, True, 0.35, 6),
    "few": (80, 40, 10, False, 0.02, 6),
    "crowded": (80, 40, 10, True, 0.35, 6),
    "wide_few": (100, 52, 44, False, 0.35, 6),
    "wide": (100, 52, 44, True, 0.02, 6),
    "wide_shifting": (100, 52, 44, True, 0.35, 6),
    "mixed": (120, 52, (6, 44), True, 0.35, 6),
    "single": (100, 52, 44, True, 0.0, 1),
}


def instance(seed, crowded, *, spread=0.02, m=96, n=48, widths=12, solves=6):
    rng = np.random.default_rng(seed)
    nominal = rng.uniform(0.4, 1.6, (m, n))
    # Every product consumes each resource. Only a subset is uncertain.
    counts = np.resize(widths, m)
    order = np.argsort(rng.random((m, n)), axis=1)
    i, j = np.nonzero(np.arange(n) < counts[:, None])
    ij = i, order[i, j]
    extra = np.zeros_like(nominal)
    extra[ij] = nominal[ij] * rng.uniform(0.1, 0.6, len(i))
    fraction = rng.uniform(0.65, 0.85, m)
    fraction[:3] = [0.46, 0.47, 0.48]
    if crowded:
        fraction = rng.uniform(0.455, 0.485, m)
    cap = nominal.sum(axis=1) * fraction
    price = rng.uniform(0.6, 1.4, n)
    updates = np.vstack(
        [price, price * rng.uniform(1 - spread, 1 + spread, (solves - 1, n))]
    )
    return nominal, extra, cap, updates


def trial(
    arm,
    nominal,
    extra,
    cap,
    updates,
    *,
    backend="cvxpy",
    track_promotion=False,
    track_cost=False,
    trace=None,
    incremental_highs=False,
    track_native=False,
):
    if (incremental_highs or track_native) and backend != "persistent_highs":
        raise ValueError("native promotion measurements require persistent_highs")
    track_cost = track_cost or arm in ("cost_aware", "recurrence", "frozen")
    track_promotion = (
        track_promotion or track_cost or arm in ("adaptive", "unlimited", "selector")
    )
    m, n = nominal.shape
    start = perf_counter()
    x = cp.Variable(n)
    margin = cp.Parameter(n, value=updates[0])
    base = [x >= 0, x <= 1, nominal @ x <= cap]
    if arm == "vectorized":
        i, j = np.nonzero(extra)
        sums = sparse.csr_matrix(
            (np.ones(len(i)), (i, np.arange(len(i)))), shape=(m, len(i))
        )
        beta = cp.Variable(m, nonneg=True)
        p = cp.Variable(len(i), nonneg=True)
        model = cp.Problem(
            cp.Maximize(margin @ x),
            base
            + [
                beta[i] + p >= cp.multiply(extra[i, j], x[j]),
                nominal @ x + 2.5 * beta + sums @ p <= cap,
            ],
        )
        compiled = m
    else:
        if arm == "dense":
            # Use only the uncertain coordinates in the generic affine map.
            atoms = []
            for i in range(m):
                cols = np.flatnonzero(extra[i])
                S = np.zeros((len(cols), n))
                S[np.arange(len(cols)), cols] = extra[i, cols]
                atoms.append(
                    BudgetSupportAtom(
                        str(i), 2.5, S, np.zeros(len(cols)), -nominal[i], cap[i]
                    )
                )
        else:
            atoms = [
                BudgetedLinearAtom(str(i), nominal[i], extra[i], 2.5, cap[i])
                for i in range(m)
            ]
        policy = None
        if arm == "adaptive":
            policy = BudgetPromotionPolicy(incremental_highs=incremental_highs)
        elif arm in ("unlimited", "frozen"):
            policy = BudgetPromotionPolicy(
                max_batches=None, incremental_highs=incremental_highs
            )
        elif arm in ("cost_aware", "recurrence"):
            # Keep --cost-aware on the original elapsed-time rule.
            policy = CostAwarePromotionPolicy(
                estimate_recurrence=arm == "recurrence",
                incremental_highs=incremental_highs,
            )
        compiler = ResidualCompiler(
            batch_budget=arm in COST_ARMS or arm in ("selector", "recurrence"),
            max_cone_score=0 if arm == "cuts" else None,
            budget_promotion=policy,
            strategy_selector=LPStrategySelector() if arm == "selector" else None,
            expected_resolves=len(updates),
        )
        opts = dict(
            x=x,
            objective=margin @ x,
            minimize=False,
            atoms=atoms,
            base_constraints=base,
            solver="HIGHS",
            robust_tolerance=TOLERANCE,
        )
        if arm.startswith("screened") or arm == "selector":
            opts["solve_kwargs"] = {k: v for k, v in SOLVER.items() if k != "solver"}
        compile_model = (
            compiler.compile_screened_problem
            if arm.startswith("screened")
            else compiler.compile_problem
        )
        model = compile_model(**opts)
        compiled = m - len(model.oracle_atoms)
        if arm == "selector":
            selection = model.lp_selection
            if selection.plan == "default":
                raise RuntimeError("selector unexpectedly fell back")
            initial = sum(
                atom.uncertainty_dimension + 1
                for atom, decision in zip(atoms, model.decisions, strict=True)
                if decision.strategy.value == "compile"
            )
            if initial != selection.compiled_auxiliary_variables:
                raise RuntimeError("selected LP size disagrees with emitted rows")

    objectives = []
    cuts = rounds = builds = reuses = 0
    promotions = batches = retired = 0
    later_promoted = later_batches = decisions = candidates = 0
    edits = preserved = repaired = columns = 0
    first_promotions = ""
    master_seconds = promotion_seconds = 0.0
    worst = -np.inf
    for price in updates:
        margin.value = price
        if arm == "vectorized":
            objective = model.solve(**SOLVER)
            if model.status != cp.OPTIMAL:
                raise RuntimeError(model.status)
        else:
            if arm == "frozen" and len(objectives) == 1:
                # Same intervention as promotion_audit.py, after solve one.
                model._violation_counts.clear()
            objective = model.solve(
                backend=backend, robust_tolerance=TOLERANCE, **SOLVER
            )
            report = model.solve_report
            if not report.robust_feasible or report.master_status != cp.OPTIMAL:
                raise RuntimeError(f"unverified master for {arm}")
            cuts += report.cuts_added
            rounds += report.rounds
            if track_promotion:
                promotions += len(report.promotions)
                batches += len({p.round_number for p in report.promotions})
                retired += report.cuts_retired
                if (
                    report.cut_pool_size != cuts - retired
                    or compiled + promotions != m - len(model.oracle_atoms)
                    or report.recovered_atoms
                ):
                    raise RuntimeError(f"inconsistent promotion accounting for {arm}")
            if report.highs is not None:
                builds += report.highs.builds
                reuses += report.highs.reuses
                if track_native or incremental_highs:
                    if not objectives:
                        first_promotions = " ".join(
                            f"{p.atom_id}@{p.round_number}" for p in report.promotions
                        )
                    stats = report.highs
                    edits += stats.promotion_updates
                    preserved += stats.bases_preserved
                    repaired += stats.bases_repaired
                    columns += stats.promotion_columns
                    master_seconds += report.timing.master_solve_seconds
                    promotion_seconds += report.timing.promotion_seconds
                    if incremental_highs:
                        expected = sum(
                            atoms[int(p.atom_id)].uncertainty_dimension + 1
                            for p in report.promotions
                        )
                        if (
                            stats.promotion_rows != expected
                            or stats.promotion_columns != expected
                            or stats.cuts_deleted != report.cuts_retired
                            or stats.cuts_appended != report.cuts_added
                        ):
                            raise RuntimeError("incorrect native budget edit")
            if track_cost:
                if objectives:
                    later_promoted += len(report.promotions)
                    later_batches += len({p.round_number for p in report.promotions})
                if len(report.checks) != m:
                    raise RuntimeError("missing original row verification")
                if arm in ("cost_aware", "recurrence"):
                    selected = []
                    for decision in report.promotion_decisions:
                        decisions += 1
                        candidates += len(decision.estimates)
                        if (
                            decision.remaining_solves
                            != len(updates) - len(objectives) - 1
                        ):
                            raise RuntimeError("incorrect horizon")
                        if decision.selected_atoms and not decision.remaining_solves:
                            raise RuntimeError("promotion on the final solve")
                        selected.extend(decision.selected_atoms)
                    if tuple(selected) != report.promoted_atoms:
                        raise RuntimeError(
                            "promotion decisions disagree with installed rows"
                        )
            if trace is not None:
                # All arms retain cuts. Keep the row IDs to audit future
                # activity on a common control after the timed runs.
                trace.append(
                    (
                        report.promoted_atoms,
                        tuple(c.atom_id for c in model._cuts.values()),
                    )
                )
        # Audit original rows independently of the compiler and LP dual.
        y = x.value
        top = np.sort(np.maximum(extra * y, 0), axis=1)
        residual = nominal @ y + top[:, -2:].sum(axis=1) + 0.5 * top[:, -3] - cap
        violation = max(residual.max(), -y.min(), y.max() - 1)
        if (
            not np.isfinite(violation)
            or violation > TOLERANCE
            or not np.isclose(objective, price @ y, atol=TOLERANCE, rtol=0)
        ):
            raise RuntimeError(f"unverified solution for {arm}")
        worst = max(worst, violation)
        objectives.append(objective)
        if len(objectives) == 1:
            cold = perf_counter() - start
    result = dict(
        arm=arm,
        compiled=compiled,
        cuts=cuts,
        max_violation=worst,
        cold_seconds=cold,
        total_seconds=perf_counter() - start,
    )
    if backend == "persistent_highs":
        if (
            edits != (batches if incremental_highs else 0)
            or builds != 1 + batches - edits
            or builds + reuses != rounds
        ):
            raise RuntimeError(f"unexpected persistent LP build count for {arm}")
    if track_native:
        result.update(
            first_promotions=first_promotions,
            promotion_updates=edits,
            columns_added=columns,
            bases_preserved=preserved,
            bases_repaired=repaired,
            master_seconds=master_seconds,
            promotion_seconds=promotion_seconds,
        )
    if track_promotion:
        result.update(
            promoted=promotions,
            promotion_batches=batches,
            retired=retired,
            final_cuts=cuts - retired,
        )
    if track_cost:
        if arm == "frozen" and later_promoted:
            raise RuntimeError("promotion after freeze")
        result.update(
            solves=len(updates),
            later_promoted=later_promoted,
            later_batches=later_batches,
            decisions=decisions,
            candidates=candidates,
        )
    if arm != "vectorized":
        result.update(
            backend=backend,
            rounds=rounds,
            builds=builds if backend == "persistent_highs" else None,
            reuses=reuses if backend == "persistent_highs" else None,
        )
    if arm == "selector":
        result.update(
            selected=selection.plan,
            active=selection.active_rows,
            active_aux=selection.active_auxiliary_variables,
            compiled_aux=selection.compiled_auxiliary_variables,
            screening_seconds=model.compilation_timing.nominal_solve_seconds
            + model.compilation_timing.screening_oracle_seconds,
        )
    return objectives, result


def compare_promotion():
    """Compare adaptive and fixed plans on the same persistent backend."""
    cases = {
        "few": (96, 48, 12, False, 0.02, 6),
        "crowded": (96, 48, 12, True, 0.02, 6),
        "shifting": (96, 48, 12, True, 0.35, 6),
        "few_shifting": (96, 48, 12, False, 0.35, 6),
    }
    return compare_plans(PROMOTION_ARMS, cases, 9400)


def _forecast_errors(snapshots, sizes, compiled):
    """Replay the first repeat per row and update on the one-batch path."""
    history = PromotionHistory(CostAwarePromotionPolicy(), len(snapshots))
    eligible = {
        str(i): int(size) for i, size in enumerate(sizes) if str(i) not in compiled
    }
    hits = Counter()
    forecasts = 0
    recurrence_error = empirical_error = fixed_error = 0.0
    previous = Counter()
    for i, counts in enumerate(snapshots):
        active = {name for name in counts - previous if name in eligible}
        candidates = {name: eligible[name] for name in sorted(active) if hits[name]}
        if candidates and i + 1 < len(snapshots):
            decision = history.decide(1, candidates)
            for estimate in decision.estimates:
                name = estimate.atom_id
                # Score before observing this update, excluding this solve
                # from both the history and the future outcome.
                future = sum(
                    b[name] > a[name]
                    for a, b in zip(snapshots[i:-1], snapshots[i + 1 :], strict=True)
                )
                forecasts += 1
                fixed_error += abs(future - decision.remaining_solves / 6)
                recurrence_error += abs(
                    future - decision.remaining_solves * estimate.cut_probability
                )
                empirical_error += abs(
                    future - decision.remaining_solves * hits[name] / i
                )
        history.finish_solve(active)
        hits.update(active)
        previous = counts
    return dict(
        forecasts=forecasts,
        recurrence_error=recurrence_error,
        empirical_error=empirical_error,
        fixed_error=fixed_error,
    )


def _audit_recurrence(rows, traces, extra):
    """Count later promotions whose row gets no more cuts on the control."""
    control = traces["adaptive"]
    compiled = {name for promoted, _ in control for name in promoted}
    final = Counter(control[-1][1])
    snapshots = [Counter(cuts) for _, cuts in control]
    sizes = np.count_nonzero(extra, axis=1) + 1
    errors = _forecast_errors(snapshots, sizes, compiled)
    for row in rows:
        later = [
            (i, name)
            for i, (promoted, _) in enumerate(traces[row["arm"]])
            if i
            for name in promoted
        ]
        if len(later) != row["later_promoted"]:
            raise RuntimeError("incomplete promotion trace")
        # Already compiled rows cannot yield observable future cuts.
        eligible = [(i, name) for i, name in later if name not in compiled]
        row.update(
            later_aux=sum(int(sizes[int(name)]) for _, name in later),
            observable=len(eligible),
            no_future_cuts=sum(
                final[name] == snapshots[i][name] for i, name in eligible
            ),
            **(errors if row["arm"] == "adaptive" else dict.fromkeys(errors)),
        )


def compare_plans(arms, cases, first_seed, *, cycles=1):
    results = []

    def run(arm, data, trace=None):
        options = {"track_cost": True} if "cost_aware" in arms else {}
        if trace is not None:
            options["trace"] = trace
        return trial(
            arm, *data, backend="persistent_highs", track_promotion=True, **options
        )

    for arm in arms:
        run(arm, instance(0, False))
    for case, (m, n, widths, crowded, spread, solves) in cases.items():
        for i in range(2 * len(arms) * cycles):
            seed = first_seed + i
            data = instance(
                seed, crowded, spread=spread, m=m, n=n, widths=widths, solves=solves
            )
            # Each strategy occupies each position twice per cycle.
            shift = (i // 2) % len(arms)
            order = arms[shift:] + arms[:shift]
            if i % 2:
                order = order[::-1]
            rows, values = [], []
            traces = {a: [] for a in arms} if "recurrence" in arms else {}
            for arm in order:
                objectives, row = run(arm, data, traces.get(arm))
                if "selector" in arms:
                    row.update(solves=solves)
                    for field in (
                        "selected",
                        "active",
                        "active_aux",
                        "compiled_aux",
                        "screening_seconds",
                    ):
                        row.setdefault(field, None)
                values.append(objectives)
                rows.append(dict(case=case, seed=seed, **row))
            gap = np.ptp(values, axis=0).max()
            if not np.isfinite(gap) or gap > TOLERANCE:
                raise RuntimeError(f"objective mismatch for {case} seed {seed}")
            if traces:
                _audit_recurrence(rows, traces, data[1])
            results.extend(dict(r, max_objective_spread=gap) for r in rows)
        for arm in arms:
            times = [
                r["total_seconds"]
                for r in results
                if (r["case"], r["arm"]) == (case, arm)
            ]
            print(case, arm, f"{median(times) * 1000:.2f} ms")
    return results


def compare_backends():
    """Rotate all six plan/backend pairs, including cut-intensive updates."""
    pairs = [
        (arm, backend)
        for arm in ("batched", "screened", "cuts")
        for backend in ("cvxpy", "persistent_highs")
    ]
    results = []
    for arm, backend in pairs:
        trial(arm, *instance(0, False), backend=backend)
    for case in ("few", "crowded", "shifting"):
        for i in range(len(pairs)):
            seed = 9200 + i
            data = instance(
                seed, case != "few", spread=0.35 if case == "shifting" else 0.02
            )
            values, rows = [], []
            # Rotate pairs as units and run each order in both directions.
            shift = 2 * (i // 2)
            order = pairs[shift:] + pairs[:shift]
            if i % 2:
                order.reverse()
            for arm, backend in order:
                objectives, row = trial(arm, *data, backend=backend)
                values.append(objectives)
                rows.append(dict(case=case, seed=seed, **row))
            gap = np.ptp(values, axis=0).max()
            if not np.isfinite(gap) or gap > TOLERANCE:
                raise RuntimeError(f"objective mismatch for {case} seed {seed}")
            results.extend(dict(r, max_objective_spread=gap) for r in rows)
        for arm, backend in pairs:
            times = [
                r["total_seconds"]
                for r in results
                if (r["case"], r["arm"], r["backend"]) == (case, arm, backend)
            ]
            print(case, arm, backend, f"{median(times) * 1000:.2f} ms")
    return results


def compare_batching():
    results = []
    for arm in ARMS:
        trial(arm, *instance(0, False))
    for crowded in (False, True):
        case = "crowded" if crowded else "few"
        for index in range(len(ARMS)):
            seed = 9100 + index
            data = instance(seed, crowded)
            values = []
            for arm in ARMS[index:] + ARMS[:index]:
                objectives, row = trial(arm, *data)
                values.append(objectives)
                for field in ("backend", "rounds", "builds", "reuses"):
                    row.pop(field, None)
                results.append(dict(case=case, seed=seed, **row))
            if np.ptp(values, axis=0).max() > TOLERANCE:
                raise RuntimeError(f"objective mismatch for {case} seed {seed}")
        for arm in ARMS:
            times = [
                r["total_seconds"]
                for r in results
                if r["case"] == case and r["arm"] == arm
            ]
            print(case, arm, f"{median(times) * 1000:.2f} ms")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--persistent",
        action="store_true",
        help="compare CVXPY and persistent HiGHS for three LP plans",
    )
    comparison.add_argument(
        "--promotion",
        action="store_true",
        help="compare fixed and adaptive LP plans on persistent HiGHS",
    )
    comparison.add_argument(
        "--recurrence",
        action="store_true",
        help="compare row recurrence estimates with elapsed time and one batch",
    )
    comparison.add_argument(
        "--cost-aware",
        action="store_true",
        help="compare measured promotion costs with fixed plans and freezing after solve one",
    )
    comparison.add_argument(
        "--selector",
        action="store_true",
        help="evaluate the LP selector against four fixed plans on fresh seeds",
    )
    args = parser.parse_args()
    if args.csv.exists():
        parser.error("Choose a new CSV path")
    if args.recurrence:
        results = compare_plans(RECURRENCE_ARMS, RECURRENCE_CASES, 10400, cycles=3)
    elif args.cost_aware:
        results = compare_plans(COST_ARMS, COST_CASES, 9800)
    elif args.selector:
        results = compare_plans(SELECTOR_ARMS, SELECTOR_CASES, 9600)
    elif args.promotion:
        results = compare_promotion()
    elif args.persistent:
        results = compare_backends()
    else:
        results = compare_batching()
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
