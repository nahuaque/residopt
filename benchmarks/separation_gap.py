"""Reproduce the two-row separation gap in docs/benchmark_validation/budget/separation_gap.md."""

import argparse
import csv
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np

from residopt import (
    BudgetedLinearAtom,
    BudgetPromotion,
    BudgetPromotionPolicy,
    ResidualCompiler,
    Strategy,
    StrategyDecision,
)

SIZES = (2, 5, 20, 100)
POLICIES = ("keep", "promote_a", "unlimited")
TOLERANCE = 1e-7


def defer(description, context):
    return StrategyDecision(
        Strategy.ORACLE, "common initial master", description.cost.cone_score, None
    )


def instance(m, capacity, policy):
    """Build the common prefix without knowledge of the next objective."""
    if m < 2 or capacity not in (0, 1) or policy not in POLICIES:
        raise ValueError("expected m >= 2, capacity 0 or 1 and a known policy")

    # p, q, z, a_1,...,a_m, b_1,...,b_m, s, t. Only t lies outside the simplex.
    n = 2 * m + 5
    x = cp.Variable(n, nonneg=True)
    prices = cp.Parameter(n)
    nominal = np.r_[capacity * np.ones(n - 1), 0]
    a = np.r_[np.ones(m + 3), np.zeros(m + 2)]
    # The last b has no individual deviation. Its only exposure is through t.
    b = np.r_[np.zeros(m + 3), 2 * np.ones(m - 1), 0, 0, 1]
    promotion = None
    if policy != "keep":
        promotion = BudgetPromotionPolicy(
            after_violations=2,
            max_batches=1 if policy == "promote_a" else None,
            incremental_highs=True,
        )
    model = ResidualCompiler(
        strategy_selector=defer, budget_promotion=promotion
    ).compile_problem(
        x=x,
        objective=prices @ x,
        minimize=False,
        base_constraints=[
            cp.sum(x[:-1]) <= 1,
            x[-1] == x[2] + cp.sum(x[m + 3 : -2]),
        ],
        atoms=[
            BudgetedLinearAtom("A", nominal, a, budget=1, rhs=capacity),
            BudgetedLinearAtom("B", nominal, b, budget=1, rhs=capacity),
        ],
        solver="HIGHS",
    )
    return model, prices


def solve(model, m, base_price):
    value = model.solve(
        backend="persistent_highs",
        robust_tolerance=TOLERANCE,
        recover_unbounded=False,
        max_rounds=m + 1,
    )
    report = model.solve_report
    for certificate in model.certificates:
        if certificate.strategy is Strategy.COMPILE and not (
            certificate.is_exact and certificate.certified_model == "original"
        ):
            raise RuntimeError(f"expected an exact original-row rewrite: {certificate}")
    if report.highs.promotion_updates != len(report.promotions):
        raise RuntimeError("expected incremental insertion of each promoted row")
    # All objectives have the same unique robust optimum, one unit of s.
    target = np.zeros(model.x.size)
    target[-2] = 1
    if not (
        report.robust_feasible
        and report.master_status == cp.OPTIMAL
        and {check.atom_id for check in report.checks} == {"A", "B"}
        and report.max_residual <= TOLERANCE
        and abs(value - base_price) <= TOLERANCE
        and np.allclose(model.x.value, target, atol=TOLERANCE, rtol=0)
    ):
        raise RuntimeError(f"failed to recover the analytical robust optimum: {report}")
    return report


def run(m, capacity, future, policy):
    model, prices = instance(m, capacity, policy)
    c = 1 + capacity * (m + 1) * (m + 2) // 2
    prices.value = np.r_[c + 2, c + 1, np.zeros(2 * m + 1), c, 0]
    prefix = solve(model, m, c)
    promoted = policy != "keep"
    expected = (BudgetPromotion("A", 2, 2, 1),) if promoted else ()
    if (
        prefix.rounds != 3
        or prefix.cuts_added != (1 if promoted else 2)
        or prefix.promotions != expected
    ):
        raise RuntimeError(
            f"unexpected prefix for {m=}, {capacity=}, {policy=}: {prefix}"
        )

    rewards = c + np.arange(m, 0, -1)
    if future == "A":
        prices.value = np.r_[0, 0, 0, rewards, np.zeros(m), c, 0]
        rounds, cuts = (1, 0) if promoted else (m + 1, m)
    elif future == "B":
        prices.value = np.r_[0, 0, c + m + 1, np.zeros(m), rewards, c, 0]
        rounds, cuts = {"keep": (2, 2), "promote_a": (m + 1, m), "unlimited": (3, 1)}[
            policy
        ]
    else:
        raise ValueError("expected future A or B")
    update = solve(model, m, c)
    promote_b = future == "B" and policy == "unlimited"
    expected = (BudgetPromotion("B", 2, 2, 1),) if promote_b else ()
    if (
        update.rounds != rounds
        or update.cuts_added != cuts
        or update.cuts_retained != prefix.cut_pool_size
        or update.promotions != expected
    ):
        raise RuntimeError(
            f"unexpected update for {m=}, {capacity=}, {future=}, {policy=}: {update}"
        )

    return dict(
        m=m,
        capacity=capacity,
        future=future,
        policy=policy,
        optimum=round(update.objective),
        prefix_masters=prefix.rounds,
        prefix_cuts=prefix.cuts_added,
        prefix_promotion="".join(prefix.promoted_atoms),
        retained_cuts=update.cuts_retained,
        update_masters=update.rounds,
        update_cuts=update.cuts_added,
        update_promotion="".join(update.promoted_atoms),
    )


def experiment(sizes=SIZES):
    return [
        run(m, capacity, future, policy)
        for m in sizes
        for capacity in (0, 1)
        for future in ("A", "B")
        for policy in POLICIES
    ]


def write_csv(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument(
        "--csv", type=Path, help="write to a new file instead of stdout"
    )
    args = parser.parse_args()
    rows = experiment(args.sizes)
    if args.csv:
        with args.csv.open("x", newline="") as stream:
            write_csv(rows, stream)
    else:
        write_csv(rows, sys.stdout)
