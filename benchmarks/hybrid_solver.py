"""Measure the public verified solver, including screening, recovery and verification.

Every strategy receives fresh atoms and the same deterministic parameter workload.
Times include cold oracle preparation. Failed trials remain in the JSON output.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import time

import cvxpy as cp
import numpy as np

from residopt import (
    BudgetSupportAtom,
    CutPoolPolicy,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)
from residopt.validation import positive_integer


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    p: int
    d: int
    m: int
    seed: int
    recovery: bool = False
    tight_fraction: float = 0.5


CASES = {
    "smoke": (
        Case("ellipsoid_d8", "ellipsoid", 3, 8, 8, 101),
        Case("quadratic_d8", "quadratic", 3, 8, 8, 102),
        Case("mixed_d8", "mixed", 3, 8, 12, 103),
    ),
    "scale": (
        Case("ellipsoid_d64", "ellipsoid", 8, 64, 24, 201),
        Case("quadratic_d24", "quadratic", 6, 24, 12, 202),
        Case("mixed_d24", "mixed", 6, 24, 12, 203),
    ),
    "recovery": (Case("unbounded_nominal", "quadratic", 1, 1, 1, 301, True),),
}
STRATEGIES = ("full", "oracle", "hybrid")
KEEP_ALL = CutPoolPolicy()
CUT_POOL_STRATEGIES = {
    "oracle": KEEP_ALL,
    "oracle_latest": CutPoolPolicy(max_per_atom=1),
    "oracle_reset": CutPoolPolicy(max_retained=0),
}


def instance_data(
    case: Case, workload_size: int
) -> tuple[list[tuple[str, dict]], list[np.ndarray]]:
    positive_integer(workload_size, "workload_size")
    # Extending the objective sequence must leave the entire base problem fixed.
    target_seed, atom_seed = np.random.SeedSequence(case.seed).spawn(2)
    target_rng = np.random.default_rng(target_seed)
    rng = np.random.default_rng(atom_seed)
    target = target_rng.normal(size=case.p)
    target *= 3 / np.linalg.norm(target)
    targets = [
        target + 0.05 * target_rng.normal(size=case.p) for _ in range(workload_size)
    ]
    if case.recovery:
        return [
            (
                "quadratic",
                dict(
                    atom_id="bound",
                    C=[[2.0]],
                    rho=1.0,
                    H=[[2.0]],
                    S=[[1.0]],
                    s0=[0.0],
                    r=[0.0],
                    r0=0.0,
                    g=[0.0],
                    h=0.75,
                    oracle_calls_estimate=1,
                ),
            )
        ], [np.ones(1) for _ in targets]
    specifications = []
    for i in range(case.m):
        family = (
            ("ellipsoid", "budget", "quadratic")[i % 3]
            if case.family == "mixed"
            else case.family
        )
        B = rng.normal(size=(case.d, case.p)) / np.sqrt(case.d)
        tight = i < int(case.m * case.tight_fraction)
        fields = dict(atom_id=f"{family}_{i}", s0=np.zeros(case.d), g=np.zeros(case.p))
        if family == "budget":
            gamma = case.d / 4
            slopes = np.maximum(B @ targets[0], 0.0)
            sorted_slopes = np.sort(slopes)[::-1]
            whole = int(gamma)
            support = (
                sorted_slopes[:whole].sum() + (gamma - whole) * sorted_slopes[whole]
            )
            fields.update(
                S=B,
                Gamma=gamma,
                h=max(0.05, 0.5 * support) if tight else 10 * max(1.0, support),
            )
        else:
            C = np.diag(np.linspace(1.0, 2.0, case.d)) + 0.15 * np.triu(
                rng.normal(size=(case.d, case.d)), 1
            ) / np.sqrt(case.d)
            norm = np.linalg.norm(B @ targets[0])
            fields.update(
                C=C,
                rho=1.0,
                S=C.T @ B,
                h=max(0.05, 0.5 * norm) if tight else 10 * max(1.0, norm),
            )
            if family == "quadratic":
                R = rng.normal(size=(case.d, case.d)) / np.sqrt(case.d)
                H_ball = 0.1 * (R.T @ R)
                fields.update(H=C.T @ H_ball @ C, r=np.zeros(case.p), r0=0.0)
                fields["h"] += 0.5 * np.linalg.eigvalsh(H_ball)[-1]
        specifications.append((family, fields))
    return specifications, targets


def make_atoms(specifications, *, formulation="auto"):
    classes = dict(
        ellipsoid=EllipsoidSupportAtom,
        budget=BudgetSupportAtom,
        quadratic=partial(QuadraticEllipsoidAtom, formulation=formulation),
    )
    return [classes[family](**fields) for family, fields in specifications]


def forced_strategy(strategy):
    def select(description, context):
        return StrategyDecision(
            strategy,
            "benchmark comparison arm",
            description.cost.cone_score,
            description.oracle_cost.score,
        )

    return select


def solver_options(solver: str, tolerance: float) -> dict:
    if solver == "CLARABEL":
        return dict(
            tol_feas=tolerance / 100,
            tol_gap_abs=tolerance / 100,
            tol_gap_rel=tolerance / 100,
        )
    if solver == "SCS":
        return dict(eps=tolerance / 100, max_iters=100000)
    return {}


def run_trial(
    case: Case,
    specifications,
    targets,
    strategy: str,
    repeat: int,
    *,
    solver: str,
    tolerance: float,
    selector=None,
    formulation="auto",
    batch_spectral=True,
) -> dict:
    screened = strategy in {"hybrid", "screened_oracle", "screened_calibrated"}
    if strategy in {"calibrated", "screened_calibrated"}:
        if selector is None:
            raise ValueError("calibrated trial requires a strategy selector")
    elif selector is not None:
        raise ValueError("only calibrated trials accept a custom selector")
    elif strategy in {"full", "screened_oracle", *CUT_POOL_STRATEGIES}:
        selector = forced_strategy(
            Strategy.COMPILE if strategy == "full" else Strategy.ORACLE
        )
    elif strategy not in {"hybrid", "default"}:
        raise ValueError(f"unknown strategy {strategy!r}")
    cut_pool = CUT_POOL_STRATEGIES.get(strategy, KEEP_ALL)
    started = time.perf_counter()
    atoms = make_atoms(specifications, formulation=formulation)
    x = cp.Variable(case.p, name="x")
    target = cp.Parameter(case.p, value=targets[0])
    objective = x[0] if case.recovery else cp.sum_squares(x - target)
    compiler = ResidualCompiler(
        strategy_selector=selector,
        expected_resolves=len(targets),
        batch_spectral=batch_spectral,
    )
    options = solver_options(solver, tolerance)
    row = dict(
        case=case.name,
        family=case.family,
        formulation=formulation,
        batch_spectral=batch_spectral,
        strategy=strategy,
        cut_pool=asdict(cut_pool),
        repeat=repeat,
        seed=case.seed,
        p=case.p,
        d=case.d,
        m=case.m,
        workload_size=len(targets),
        robust_tolerance=tolerance,
        verified=False,
        error=None,
        compilation=None,
        solves=[],
        objectives=[],
        solutions=[],
        build_seconds=0.0,
        warm_seconds=None,
    )
    try:
        compile_args = dict(
            objective=objective, x=x, atoms=atoms, minimize=not case.recovery
        )
        if screened:
            model = compiler.compile_screened_problem(
                **compile_args,
                solver=solver,
                solve_kwargs=options,
                robust_tolerance=tolerance,
            )
        else:
            model = compiler.compile_problem(
                **compile_args, solver=solver, robust_tolerance=tolerance
            )
        row["build_seconds"] = time.perf_counter() - started
        row["compilation"] = asdict(model.compilation_timing)
        row["spectral_batches"] = model.spectral_batches
        row["quadratic_templates"] = [
            cert.template
            for atom, cert in zip(atoms, model.certificates, strict=True)
            if isinstance(atom, QuadraticEllipsoidAtom)
        ]
        row["screening_status"] = model.screening_status
        row["active_fraction"] = (
            model.screened_active_count / case.m if model.screened_atoms else None
        )
        row["initial_compiled"] = sum(
            c.strategy is Strategy.COMPILE for c in model.certificates
        )
        warm_started = None
        for index, value in enumerate(targets):
            if index == 1:
                warm_started = time.perf_counter()
            target.value = value
            try:
                objective_value = model.solve(
                    solver=solver,
                    robust_tolerance=tolerance,
                    max_rounds=100,
                    cut_pool=cut_pool,
                    **options,
                )
            except RobustSolveError as exc:
                row["solves"].append(asdict(exc.report))
                raise
            row["solves"].append(asdict(model.solve_report))
            row["objectives"].append(objective_value)
            row["solutions"].append(x.value.tolist())
        if warm_started is not None:
            row["warm_seconds"] = time.perf_counter() - warm_started
        row["verified"] = all(
            report["status"] == "verified" for report in row["solves"]
        )
        row["final_compiled"] = sum(
            c.strategy is Strategy.COMPILE for c in model.certificates
        )
        row["decision_reasons"] = list(dict.fromkeys(d.reason for d in model.decisions))
    except (RuntimeError, ValueError, cp.error.SolverError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        if not row["build_seconds"]:
            row["build_seconds"] = time.perf_counter() - started
    row["total_seconds"] = time.perf_counter() - started
    return row


def add_agreement_checks(rows: list[dict]) -> None:
    references = {
        (r["case"], r["repeat"]): r
        for r in rows
        if r["strategy"] == "full" and r["verified"]
    }
    for row in rows:
        reference = references.get((row["case"], row["repeat"]))
        if reference is None or not row["verified"]:
            row["max_objective_gap"] = row["max_solution_gap"] = None
            continue
        row["max_objective_gap"] = max(
            abs(a - b)
            for a, b in zip(row["objectives"], reference["objectives"], strict=True)
        )
        row["max_solution_gap"] = max(
            float(np.linalg.norm(np.asarray(a) - b))
            for a, b in zip(row["solutions"], reference["solutions"], strict=True)
        )


def summarize(rows: list[dict]) -> list[dict]:
    output = []
    for case in sorted({row["case"] for row in rows}):
        for strategy in dict.fromkeys(r["strategy"] for r in rows):
            group = [r for r in rows if r["case"] == case and r["strategy"] == strategy]
            good = [r for r in group if r["verified"]]
            if not group:
                continue
            summary = dict(
                case=case,
                strategy=strategy,
                verified_trials=len(good),
                trials=len(group),
            )
            for key in (
                "total_seconds",
                "warm_seconds",
                "build_seconds",
                "max_objective_gap",
                "max_solution_gap",
            ):
                values = [r[key] for r in good if r[key] is not None]
                summary[key] = statistics.median(values) if values else None
            for key in ("rounds", "cuts_added", "cuts_discarded", "duplicates_skipped"):
                totals = [sum(s[key] for s in r["solves"]) for r in good]
                summary[key] = statistics.median(totals) if totals else None
            peaks = [
                max(s["cuts_retained"] + s["cuts_added"] for s in r["solves"])
                for r in good
            ]
            summary["peak_cut_pool"] = statistics.median(peaks) if peaks else None
            summary["oracle_seconds"] = (
                statistics.median(
                    [
                        sum(s["timing"]["oracle_seconds"] for s in r["solves"])
                        + r["compilation"]["screening_oracle_seconds"]
                        for r in good
                    ]
                )
                if good
                else None
            )
            summary["verification_seconds"] = (
                statistics.median(
                    [
                        sum(
                            s["timing"]["final_verification_seconds"]
                            for s in r["solves"]
                        )
                        for r in good
                    ]
                )
                if good
                else None
            )
            summary["oracle_calls"] = (
                statistics.median(
                    [
                        sum(
                            stat["calls"]
                            for s in r["solves"]
                            for stat in s["oracle_stats"]
                        )
                        for r in good
                    ]
                )
                if good
                else None
            )
            output.append(summary)
    return output


def provenance() -> dict:
    source = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted((source / "src" / "residopt").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return dict(
        platform=platform.platform(),
        machine=platform.machine(),
        python=platform.python_version(),
        packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "cvxpy", "clarabel")
        },
        source_sha256=digest.hexdigest(),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        thread_environment={
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    )


def run_suite(
    cases,
    *,
    repeats=3,
    workload_size=3,
    solver="CLARABEL",
    tolerance=1e-5,
    compare_cut_pools=False,
    formulation="auto",
    batch_spectral=True,
) -> dict:
    strategies = ("full", *CUT_POOL_STRATEGIES) if compare_cut_pools else STRATEGIES
    rows = []
    for case in cases:
        specifications, targets = instance_data(case, workload_size)
        for repeat in range(repeats):
            # Rotate the execution order to reduce a fixed warmup-order advantage.
            offset = repeat % len(strategies)
            for strategy in strategies[offset:] + strategies[:offset]:
                rows.append(
                    run_trial(
                        case,
                        specifications,
                        targets,
                        strategy,
                        repeat,
                        solver=solver,
                        tolerance=tolerance,
                        formulation=formulation,
                        batch_spectral=batch_spectral,
                    )
                )
    add_agreement_checks(rows)
    return dict(
        schema_version=3,
        generator="independent-target-and-atom-streams",
        metadata=provenance(),
        solver=solver,
        rows=rows,
        summary=summarize(rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=(*CASES, "all"), default="smoke")
    parser.add_argument("--case")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--workload-size", type=int, default=3)
    parser.add_argument("--solver", default="CLARABEL")
    parser.add_argument(
        "--formulation", choices=("auto", "sdp", "socp"), default="auto"
    )
    parser.add_argument("--no-batch-spectral", action="store_true")
    parser.add_argument(
        "--compare-cut-pools",
        action="store_true",
        help="Compare all, latest per atom and zero carried cuts against full compilation",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    positive_integer(args.repeat, "repeat")
    positive_integer(args.workload_size, "workload_size")
    cases = (
        tuple(case for group in CASES.values() for case in group)
        if args.suite == "all"
        else CASES[args.suite]
    )
    cases = tuple(case for case in cases if args.case is None or args.case == case.name)
    if not cases:
        parser.error("no matching cases")
    result = run_suite(
        cases,
        repeats=args.repeat,
        workload_size=args.workload_size,
        solver=args.solver,
        compare_cut_pools=args.compare_cut_pools,
        formulation=args.formulation,
        batch_spectral=not args.no_batch_spectral,
    )
    result["tag"] = args.tag
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["summary"]:
        total, oracle = row["total_seconds"], row["oracle_seconds"]
        print(
            f"{row['case']:22s} {row['strategy']:13s} "
            f"verified={row['verified_trials']}/{row['trials']} "
            f"total={total if total is not None else float('nan'):.4f}s "
            f"oracle+screen={oracle if oracle is not None else float('nan'):.4f}s "
            f"peak_cuts={row['peak_cut_pool']}"
        )
    failures = [row for row in result["rows"] if not row["verified"]]
    for row in failures:
        print(
            f"FAILED {row['case']} {row['strategy']} repeat={row['repeat']}: {row['error']}"
        )
    if failures:
        raise SystemExit(
            "Some trials failed verification. Use --output to retain full reports."
        )


if __name__ == "__main__":
    main()
