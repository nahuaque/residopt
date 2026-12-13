"""Compare verified six-solve product mixes against a vectorized budget LP."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import cvxpy as cp
import numpy as np
from scipy import sparse

from residopt import BudgetedLinearAtom, BudgetSupportAtom, ResidualCompiler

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


def instance(seed, crowded):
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
    updates = np.vstack([price, price * rng.uniform(0.98, 1.02, (5, n))])
    return nominal, extra, cap, updates


def trial(arm, nominal, extra, cap, updates):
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
        compiler = ResidualCompiler(batch_budget=arm in ("batched", "screened"))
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
    cuts = 0
    worst = -np.inf
    for price in updates:
        margin.value = price
        if arm == "vectorized":
            objective = model.solve(**SOLVER)
            if model.status != cp.OPTIMAL:
                raise RuntimeError(model.status)
        else:
            objective = model.solve(robust_tolerance=TOLERANCE, **SOLVER)
            cuts += model.solve_report.cuts_added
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
    return objectives, dict(
        arm=arm,
        compiled=compiled,
        cuts=cuts,
        max_violation=worst,
        cold_seconds=cold,
        total_seconds=perf_counter() - start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.csv.exists():
        parser.error("Choose a new CSV path")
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
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
