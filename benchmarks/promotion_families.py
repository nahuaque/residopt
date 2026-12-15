"""Paired test of incremental budget promotion across three additional LP families."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import cvxpy as cp
import numpy as np
from scipy import sparse

from residopt import (
    BudgetedLinearAtom,
    BudgetPromotionPolicy,
    CostAwarePromotionPolicy,
    LPStrategySelector,
    ResidualCompiler,
    Strategy,
    StrategyDecision,
)

if __package__:
    from .budgeted_linear import SOLVER, TOLERANCE
else:
    from budgeted_linear import SOLVER, TOLERANCE

ARMS = ("unlimited", "cost_aware")
GAMMA = 2.5
WIDTH = 12
SOLVES = 18
REPEATS = 4
SEEDS = 16


@dataclass(frozen=True)
class Instance:
    nominal: np.ndarray
    losses: np.ndarray
    limits: np.ndarray
    costs: np.ndarray
    upper: float
    balance: np.ndarray | None = None
    demands: np.ndarray | None = None

    def base(self, x, demand):
        constraints = [x >= 0, x <= self.upper, self.nominal @ x <= self.limits]
        if self.balance is not None:
            constraints.append(self.balance @ x == demand)
        return constraints

    def parameters(self):
        cost = cp.Parameter(self.costs.shape[1])
        demand = (
            cp.Parameter(self.balance.shape[0]) if self.balance is not None else None
        )
        return cost, demand

    def update(self, step, cost, demand):
        cost.value = self.costs[step]
        if demand is not None:
            demand.value = self.demands[step]

    def audit(self, step, y, objective):
        # Independent of the LP dual and Residopt's separation oracle.
        top = np.sort(np.maximum(self.losses * y, 0), axis=1)
        usage = self.nominal @ y + top[:, -2:].sum(axis=1) + 0.5 * top[:, -3]
        violations = [0.0, -y.min(), y.max() - self.upper, (usage - self.limits).max()]
        if self.balance is not None:
            violations.append(np.abs(self.balance @ y - self.demands[step]).max())
        error = abs(objective - self.costs[step] @ y)
        if (
            not np.isfinite([*violations, error]).all()
            or max(*violations, error) > TOLERANCE
        ):
            raise RuntimeError(f"invalid solution at update {step}")
        return max(violations)


def _prices(rng, initial, spread, solves):
    changes = rng.uniform(1 - spread, 1 + spread, (solves - 1, len(initial)))
    return np.vstack([initial, initial * changes])


def blending(rng, spread, solves, *, m=36, n=40, narrow=8):
    # A unit blend must meet minimum assays despite losses of potency.
    # The equal blend satisfies every limit, including worst-case losses.
    potency = rng.uniform(0.5, 1.5, (m, n))
    width = np.resize([narrow, n], m)
    losses = potency * rng.uniform(0.1, 0.45, (m, n))
    losses[rng.permuted(np.tile(np.arange(n), (m, 1)), axis=1) >= width[:, None]] = 0
    worst = np.sort(losses, axis=1)
    target = (potency.sum(axis=1) - worst[:, -2:].sum(axis=1) - 0.5 * worst[:, -3]) / n
    target *= rng.uniform(0.96, 0.99, m)
    costs = _prices(rng, rng.uniform(0.8, 1.2, n), spread, solves)
    return Instance(
        -potency, losses, -target, costs, 0.12, np.ones((1, n)), np.ones((solves, 1))
    )


def routing(rng, spread, solves, *, k=20, hubs=8, capacity=3.6):
    # Each commodity may split across parallel hubs. Transfer demand within
    # pairs to keep total flow fixed. Equal splitting is robustly feasible.
    routes = np.tile(np.eye(hubs), k)
    balance = np.repeat(np.eye(k), hubs, axis=1)
    losses = routes * rng.uniform(0.2, 0.6, routes.shape)
    limits = np.full(hubs, capacity)
    demand = np.ones((solves, k))
    shift = rng.uniform(-spread, spread, (solves - 1, k // 2))
    demand[1:, ::2] += shift
    demand[1:, 1::2] -= shift
    costs = np.tile(rng.uniform(0.5, 1.5, k * hubs), (solves, 1))
    return Instance(routes, losses, limits, costs, 1.3, balance, demand)


def staffing(rng, spread, solves, *, periods=24):
    # Fractional shift allocations over a repeating day with absence risk.
    hours = np.arange(periods)
    start = np.repeat(hours, 3)
    duration = np.tile([4, 6, 8], len(hours))
    active = (hours[:, None] - start) % periods < duration
    losses = active * rng.uniform(0.15, 0.55, active.shape)
    required = rng.uniform(6, 11, len(hours))
    wages = duration * rng.uniform(0.8, 1.2, len(start))
    return Instance(
        -active.astype(float),
        losses,
        -required,
        _prices(rng, wages, spread, solves),
        1.0,
    )


FAMILIES = {"blending": blending, "routing": routing, "staffing": staffing}
REGIMES = {"small": 0.02, "large": 0.30}


def reference(data):
    """Solve an independently assembled full LP without Residopt, outside timing."""
    m, n = data.nominal.shape
    x = cp.Variable(n)
    cost, demand = data.parameters()
    i, j = np.nonzero(data.losses)
    beta, p = cp.Variable(m, nonneg=True), cp.Variable(len(i), nonneg=True)
    sums = sparse.csr_matrix(
        (np.ones(len(i)), (i, np.arange(len(i)))), shape=(m, len(i))
    )
    full = cp.Problem(
        cp.Minimize(cost @ x),
        data.base(x, demand)
        + [
            beta[i] + p >= cp.multiply(data.losses[i, j], x[j]),
            data.nominal @ x + GAMMA * beta + sums @ p <= data.limits,
        ],
    )
    values = []
    for step in range(len(data.costs)):
        data.update(step, cost, demand)
        value = full.solve(**SOLVER)
        if full.status != cp.OPTIMAL:
            raise RuntimeError(f"reference LP returned {full.status}")
        data.audit(step, x.value, value)
        values.append(value)
    return values


def fixed_plan(arm):
    """Screening already defers inactive rows before invoking the callback."""

    def select(desc, context):
        width = desc.certificate.metadata["uncertainty_dimension"]
        compile_row = arm != "cuts" and (arm != "width" or width <= WIDTH)
        strategy = Strategy.COMPILE if compile_row else Strategy.ORACLE
        return StrategyDecision(strategy, arm, desc.cost.cone_score, None)

    return select


def trial(arm, data, *, trace=None, record_sizes=False, choose=None, checkpoint=None):
    """Run a fresh sequence. The unified comparison also records native LP sizes."""
    if checkpoint is not None and not 1 <= checkpoint.step < len(data.costs):
        raise ValueError("the checkpoint needs a verified prefix and a continuation")
    start = perf_counter()
    if choose is not None:
        arm = choose(data.losses)
        decision_seconds = perf_counter() - start
    policy = None
    selector = None
    if arm in ("cost_aware", "rounds"):
        policy = CostAwarePromotionPolicy(
            incremental_highs=True, estimate_master_solves=arm == "rounds"
        )
    elif arm in ("unlimited", "frozen"):
        policy = BudgetPromotionPolicy(max_batches=None, incremental_highs=True)
    elif arm == "one_batch":
        policy = BudgetPromotionPolicy(incremental_highs=True)
    elif arm == "selector":
        selector = LPStrategySelector()
    elif arm in ("full", "screened", "width", "cuts"):
        selector = fixed_plan(arm)
    else:
        raise ValueError(arm)
    m, n = data.nominal.shape
    solves = len(data.costs)
    x = cp.Variable(n)
    cost, demand = data.parameters()
    atoms = [
        BudgetedLinearAtom(
            str(i), data.nominal[i], data.losses[i], GAMMA, data.limits[i]
        )
        for i in range(m)
    ]
    compiler = ResidualCompiler(
        strategy_selector=selector,
        budget_promotion=policy,
        expected_resolves=solves,
        batch_budget=True,
    )
    compile_model = compiler.compile_problem
    options = {}
    if arm in ("screened", "selector"):
        data.update(0, cost, demand)
        if arm == "screened":
            compile_model = compiler.compile_screened_problem
        options["solve_kwargs"] = {k: v for k, v in SOLVER.items() if k != "solver"}
    model = compile_model(
        x=x,
        objective=cost @ x,
        atoms=atoms,
        base_constraints=data.base(x, demand),
        robust_tolerance=TOLERANCE,
        solver="HIGHS",
        **options,
    )
    initial = {a.atom_id for a in atoms} - {a.atom_id for a in model.oracle_atoms}
    reports, values, solutions, sizes = [], [], [], []
    completed = ()
    decision = assembly = 0.0
    for step in range(solves):
        if checkpoint is not None and step == checkpoint.step:
            prefix = perf_counter() - start
            finish = checkpoint.decide(
                data.costs[:step], None if data.demands is None else data.demands[:step]
            )
            decision = perf_counter() - start - prefix
            if finish:
                remaining = {a.atom_id for a in model.oracle_atoms}
                if remaining:
                    completed = model._install_exact(
                        promote=remaining,
                        promotion_reason="compiled remaining budget rows at the workload checkpoint",
                    )
                assembly = perf_counter() - start - prefix - decision
        if arm == "frozen" and step == 1:
            model._violation_counts.clear()
        data.update(step, cost, demand)
        values.append(
            model.solve(
                backend="persistent_highs", robust_tolerance=TOLERANCE, **SOLVER
            )
        )
        reports.append(model.solve_report)
        solutions.append(x.value.copy())
        if record_sizes:
            native = model._highs._highs
            sizes.append((native.getNumRow(), native.getNumCol()))
        if step == 0:
            cold = perf_counter() - start
    total = perf_counter() - start
    # Keep independent checks and all analysis of diagnostic records untimed.
    worst = max(data.audit(i, y, values[i]) for i, y in enumerate(solutions))
    names = {atom.atom_id for atom in atoms}
    installed = initial.copy()
    if arm == "selector":
        arm = model.lp_selection.plan
        if arm not in ("full", "screened"):
            raise RuntimeError("expected full or screened on this sample")
    if arm == "screened":
        if model.screening_status != cp.OPTIMAL or len(model.screened_atoms) != m:
            raise RuntimeError("missing nominal screen")
        expected = {a.atom_id for a in model.screened_atoms if a.active}
    elif arm == "full":
        expected = names
    elif arm == "width":
        expected = {a.atom_id for a in atoms if a.uncertainty_dimension <= WIDTH}
    else:
        expected = set()
    if initial != expected:
        raise RuntimeError("unexpected initial plan")
    retained = 0
    for step, r in enumerate(reports):
        h = r.highs
        if (
            not r.robust_feasible
            or r.master_status != cp.OPTIMAL
            or r.recovered_atoms
            or len(r.checks) != m
            or {c.atom_id for c in r.checks} != names
        ):
            raise RuntimeError("incomplete verification")
        if arm in ("cost_aware", "rounds"):
            selected = tuple(
                name for d in r.promotion_decisions for name in d.selected_atoms
            )
            if (
                selected != r.promoted_atoms
                or any(
                    d.remaining_solves != solves - step - 1
                    for d in r.promotion_decisions
                )
                or (selected and step == solves - 1)
            ):
                raise RuntimeError("inconsistent promotion decisions")
        # A between-solve installation is synchronized by the next master.
        batch = completed if checkpoint is not None and step == checkpoint.step else ()
        edits = batch + r.promoted_atoms
        added = sum(atoms[int(name)].uncertainty_dimension + 1 for name in edits)
        deleted = r.cuts_retired + (retained if batch else 0)
        retained += r.cuts_added - deleted
        if (
            h.builds != int(step == 0)
            or h.builds + h.reuses != r.rounds
            or h.promotion_columns != added
            or h.promotion_rows != added
            or h.promotion_updates
            != len({p.round_number for p in r.promotions}) + bool(batch)
            or h.bases_preserved + h.bases_repaired > h.promotion_updates
            or h.cuts_appended != r.cuts_added
            or h.cuts_deleted != deleted
            or r.cut_pool_size != retained
            or installed.intersection(edits)
            or (batch and installed.union(batch) != names)
        ):
            raise RuntimeError("inconsistent native edits")
        installed.update(edits)
    if installed != names - {a.atom_id for a in model.oracle_atoms}:
        raise RuntimeError("inconsistent final formulation")
    if trace is not None:
        trace.extend(reports)
    promoted = len(installed) - len(initial)
    later = promoted - len(reports[0].promotions)
    batches = sum(r.highs.promotion_updates for r in reports)
    if (
        (policy is None and promoted)
        or (arm == "frozen" and later)
        or (arm == "one_batch" and batches > 1)
    ):
        raise RuntimeError("unexpected promotion")
    extra = {}
    if checkpoint is not None:
        extra.update(
            prefix_seconds=prefix,
            checkpoint_seconds=decision,
            assembly_seconds=assembly,
            completed=len(completed),
            prefix_promoted=sum(len(r.promotions) for r in reports[: checkpoint.step]),
            prefix_rounds=sum(r.rounds for r in reports[: checkpoint.step]),
            prefix_cuts=sum(r.cuts_added for r in reports[: checkpoint.step]),
            prefix_events=" ".join(
                f"{i}:{p.atom_id}@{p.round_number}"
                for i, report in enumerate(reports[: checkpoint.step], 1)
                for p in report.promotions
            ),
        )
    if choose is not None:
        extra["decision_seconds"] = decision_seconds
    if record_sizes:
        timing = model.compilation_timing
        extra.update(
            compiled=len(initial),
            first_promotions=" ".join(
                f"{p.atom_id}@{p.round_number}" for p in reports[0].promotions
            ),
            screening_seconds=timing.nominal_solve_seconds
            + timing.screening_oracle_seconds,
            verification_seconds=sum(
                r.timing.final_verification_seconds for r in reports
            ),
            rows=" ".join(str(r) for r, _ in sizes),
            cols=" ".join(str(c) for _, c in sizes),
        )
    return values, dict(
        arm=arm,
        solves=solves,
        total_seconds=total,
        cold_seconds=cold,
        max_violation=worst,
        rounds=sum(r.rounds for r in reports),
        cuts=sum(r.cuts_added for r in reports),
        final_cuts=retained,
        promoted=promoted,
        later_promoted=later,
        columns=sum(r.highs.promotion_columns for r in reports),
        batches=batches,
        master_seconds=sum(r.timing.master_solve_seconds for r in reports),
        promotion_seconds=sum(r.timing.promotion_seconds for r in reports),
        **extra,
    )


def compare_one(family, regime, seed, reverse, solves=SOLVES):
    data = FAMILIES[family](np.random.default_rng(seed), REGIMES[regime], solves)
    reference_values = reference(data)
    rows, values = [], [reference_values]
    for repeat in range(REPEATS):
        order = ARMS[::-1] if (repeat + reverse) % 2 else ARMS
        for position, arm in enumerate(order):
            objectives, row = trial(arm, data)
            values.append(objectives)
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
    gap = np.ptp(values, axis=0).max()
    if not np.isfinite(gap) or gap > TOLERANCE:
        raise RuntimeError(f"objective mismatch for {family} {regime} seed {seed}")
    return [dict(row, max_objective_spread=gap) for row in rows]


def cases(index, replication=False):
    # Share the starting LP across update sizes, with disjoint seeds
    # across families. Alternate which policy goes first across seeds.
    return [
        (name, regime, (13000 if replication else 12000) + 100 * i + index)
        for i, name in enumerate(FAMILIES)
        for regime in REGIMES
    ]


def compare(replication=False):
    for generate in FAMILIES.values():
        warmup = generate(np.random.default_rng(0), REGIMES["large"], SOLVES)
        reference(warmup)
        for arm in ARMS:
            trial(arm, warmup)
    results = []
    rng = np.random.default_rng(20 if replication else 19)
    for index in range(SEEDS):
        block = cases(index, replication)
        rng.shuffle(block)
        for family, regime, seed in block:
            results.extend(compare_one(family, regime, seed, index % 2))
        print(f"Finished {index + 1}/{SEEDS} seed blocks", flush=True)
    return results


def paired_times(rows, replication=False):
    """Validate a complete sample and pair the two policy medians by input."""
    times = defaultdict(dict)
    expected = {key: i for i in range(SEEDS) for key in cases(i, replication)}
    for r in rows:
        group = r["family"], r["regime"], int(r["seed"])
        if group not in expected or int(r["solves"]) != SOLVES:
            raise ValueError("unexpected workload")
        for metric in ("max_objective_spread", "max_violation"):
            if not 0 <= float(r[metric]) <= TOLERANCE:
                raise ValueError(f"invalid {metric}")
        runs = times[group]
        repeat = int(r["repeat"])
        position = (ARMS.index(r["arm"]) + repeat + expected[group]) % 2
        if int(r["position"]) != position:
            raise ValueError("unexpected run order")
        key = r["arm"], repeat
        seconds = float(r["total_seconds"])
        if (
            key in runs
            or not np.isfinite(seconds)
            or not 0 < float(r["cold_seconds"]) < seconds
        ):
            raise ValueError("duplicate or invalid timing")
        runs[key] = seconds
    pairs = {(arm, i) for arm in ARMS for i in range(REPEATS)}
    if times.keys() != expected.keys() or any(
        set(runs) != pairs for runs in times.values()
    ):
        raise ValueError("incomplete set of paired timings")

    return {
        key: [median(runs[arm, i] for i in range(REPEATS)) for arm in ARMS]
        for key, runs in times.items()
    }


def summarize(times):
    """Bootstrap starting LPs within each family."""
    # Each row of the time array contains both regimes of the same LP.
    # Reuse the same resampled seed indices across regimes.
    rng = np.random.default_rng(99)
    groups = []
    for family in FAMILIES:
        seeds = sorted({s for f, _, s in times if f == family})

        elapsed = np.array([[times[family, r, s] for r in REGIMES] for s in seeds])
        indices = rng.integers(len(seeds), size=(10000, len(seeds)))
        for i, regime in enumerate(REGIMES):
            seconds = elapsed[:, i, :]
            ratios = seconds[:, 1] / seconds[:, 0]
            groups.append((family, regime, seconds, np.log(ratios)[indices]))
    groups.append(
        (
            "all",
            "both",
            np.vstack([g[2] for g in groups]),
            np.hstack([g[3] for g in groups]),
        )
    )
    summaries = []
    for family, regime, seconds, samples in groups:
        ratios = seconds[:, 1] / seconds[:, 0]
        low, high = np.exp(np.quantile(samples.mean(axis=1), [0.025, 0.975]))
        summaries.append(
            dict(
                family=family,
                regime=regime,
                n=len(ratios),
                wins=int((ratios < 1).sum()),
                unlimited_ms=median(seconds[:, 0]) * 1000,
                cost_aware_ms=median(seconds[:, 1]) * 1000,
                ratio=np.exp(np.log(ratios).mean()),
                low=low,
                high=high,
            )
        )
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replication",
        action="store_true",
        help="Use the second, disjoint sample of all three families",
    )
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument(
        "--csv", type=Path, help="Run the study and write new measurements"
    )
    options.add_argument(
        "--summarize", type=Path, help="Analyze a saved CSV without timing again"
    )
    options.add_argument(
        "--pooled",
        type=Path,
        nargs=2,
        metavar=("INITIAL", "REPLICATION"),
        help="Combine two saved samples",
    )
    args = parser.parse_args()
    if args.pooled and args.replication:
        parser.error("--pooled already includes the replication")
    if args.summarize or args.pooled:
        times = {}
        for index, path in enumerate(args.pooled or [args.summarize]):
            with path.open(newline="") as stream:
                times.update(
                    paired_times(csv.DictReader(stream), args.replication or index == 1)
                )
    else:
        if args.csv.exists():
            parser.error("Choose a new CSV path")
        results = compare(args.replication)
        times = paired_times(results, args.replication)
        args.csv.parent.mkdir(exist_ok=True, parents=True)
        with args.csv.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    for group in summarize(times):
        print(
            (
                "{family} {regime}  {wins}/{n} wins  unlimited {unlimited_ms:.2f} ms  "
                "cost-aware {cost_aware_ms:.2f} ms  ratio {ratio:.3f} [{low:.3f}, {high:.3f}]"
            ).format(**group)
        )
