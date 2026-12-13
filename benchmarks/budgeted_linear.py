"""Compare verified six-solve product mixes against a vectorized budget LP."""

import argparse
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
    ResidualCompiler,
)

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


def instance(seed, crowded, *, spread=0.02):
    rng = np.random.default_rng(seed)
    m, n = 96, 48
    nominal = rng.uniform(0.4, 1.6, (m, n))
    # Every product consumes each resource, but only twelve product
    # coefficients in each row are uncertain.
    columns = np.argsort(rng.random((m, n)), axis=1)[:, :12]
    extra = np.zeros_like(nominal)
    ij = np.arange(m)[:, None], columns
    extra[ij] = nominal[ij] * rng.uniform(0.1, 0.6, columns.shape)
    fraction = rng.uniform(0.65, 0.85, m)
    fraction[:3] = [0.46, 0.47, 0.48]
    if crowded:
        fraction = rng.uniform(0.455, 0.485, m)
    cap = nominal.sum(axis=1) * fraction
    price = rng.uniform(0.6, 1.4, n)
    updates = np.vstack([price, price * rng.uniform(1 - spread, 1 + spread, (5, n))])
    return nominal, extra, cap, updates


def trial(arm, nominal, extra, cap, updates, *, backend="cvxpy", track_promotion=False):
    track_promotion = track_promotion or arm in ("adaptive", "unlimited")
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
            policy = BudgetPromotionPolicy()
        elif arm == "unlimited":
            policy = BudgetPromotionPolicy(max_batches=None)
        compiler = ResidualCompiler(
            batch_budget=arm in PROMOTION_ARMS,
            max_cone_score=0 if arm == "cuts" else None,
            budget_promotion=policy,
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
        if arm.startswith("screened"):
            model = compiler.compile_screened_problem(
                **opts, solve_kwargs={k: v for k, v in SOLVER.items() if k != "solver"}
            )
        else:
            model = compiler.compile_problem(**opts)
        compiled = m - len(model.oracle_atoms)

    objectives = []
    cuts = rounds = builds = reuses = 0
    promotions = batches = retired = 0
    worst = -np.inf
    for price in updates:
        margin.value = price
        if arm == "vectorized":
            objective = model.solve(**SOLVER)
            if model.status != cp.OPTIMAL:
                raise RuntimeError(model.status)
        else:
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
        if builds != 1 + batches or builds + reuses != rounds:
            raise RuntimeError(f"unexpected persistent LP build count for {arm}")
    if track_promotion:
        result.update(
            promoted=promotions,
            promotion_batches=batches,
            retired=retired,
            final_cuts=cuts - retired,
        )
    if arm != "vectorized":
        result.update(
            backend=backend,
            rounds=rounds,
            builds=builds if backend == "persistent_highs" else None,
            reuses=reuses if backend == "persistent_highs" else None,
        )
    return objectives, result


def compare_promotion():
    """Compare adaptive and fixed plans on the same persistent backend."""
    results = []

    def run(arm, data):
        return trial(arm, *data, backend="persistent_highs", track_promotion=True)

    for arm in PROMOTION_ARMS:
        run(arm, instance(0, False))
    for case, crowded, spread in (
        ("few", False, 0.02),
        ("crowded", True, 0.02),
        ("shifting", True, 0.35),
        ("few_shifting", False, 0.35),
    ):
        for i in range(2 * len(PROMOTION_ARMS)):
            seed = 9400 + i
            data = instance(seed, crowded, spread=spread)
            # Each strategy occupies each position twice, once in each direction.
            shift = i // 2
            order = PROMOTION_ARMS[shift:] + PROMOTION_ARMS[:shift]
            if i % 2:
                order = order[::-1]
            rows, values = [], []
            for arm in order:
                objectives, row = run(arm, data)
                values.append(objectives)
                rows.append(dict(case=case, seed=seed, **row))
            gap = np.ptp(values, axis=0).max()
            if not np.isfinite(gap) or gap > TOLERANCE:
                raise RuntimeError(f"objective mismatch for {case} seed {seed}")
            results.extend(dict(r, max_objective_spread=gap) for r in rows)
        for arm in PROMOTION_ARMS:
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
    args = parser.parse_args()
    if args.csv.exists():
        parser.error("Choose a new CSV path")
    if args.promotion:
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
