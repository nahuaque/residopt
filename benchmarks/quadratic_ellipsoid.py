"""Benchmark S-lemma SDP compilation against trust-region cutting planes."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from residopt import QuadraticEllipsoidAtom
from residopt.oracles import quadratic_ball_maximum


# Support both direct CLI execution and importing the benchmark as a module.
if __package__:
    from . import _standalone as bench
else:
    import _standalone as bench

QuadraticInstance = bench.Instance
AmortizationResult = bench.AmortizationResult


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    seed: int
    n: int
    p: int
    m: int
    d: int
    rho: float = 0.9
    eta: float = 0.03
    curvature: float = 0.25
    tightness: float = 0.45
    target_tight_fraction: float | None = None
    robust_tolerance: float = 1e-5
    active_tolerance: float = 1e-4
    oracle_tolerance: float = 1e-9
    solver_tolerance: float = 1e-7
    max_iters: int = 35


@dataclass(frozen=True)
class OracleResult:
    value: float
    point: np.ndarray
    iterations: int


@dataclass(frozen=True)
class TrialResult:
    case: str
    family: str
    base_problem_id: str
    timing_protocol: str
    baseline: str
    cut_policy: str
    repeat: int
    n: int
    p: int
    m: int
    d: int
    tightness: float
    target_tight_fraction: float | None
    screened_active_count: int
    screened_violated_count: int
    compiled_status: str
    baseline_status: str
    compiled_total_seconds: float
    compiled_oracle_seconds: float
    compiled_core_oracle_seconds: float
    compiled_verification_seconds: float
    baseline_verification_seconds: float
    compiled_build_seconds: float
    compiled_solve_wall_seconds: float
    compiled_solver_seconds: float
    compiled_modeling_seconds: float
    baseline_total_seconds: float
    baseline_build_seconds: float
    baseline_solve_wall_seconds: float
    baseline_solver_seconds: float
    baseline_modeling_seconds: float
    baseline_oracle_seconds: float
    baseline_core_oracle_seconds: float
    uplift: float
    core_uplift: float
    baseline_iterations: int
    oracle_calls: int
    oracle_iterations: int
    cuts: int
    compiled_objective: float
    baseline_objective: float
    objective_gap_abs: float
    x_gap_l2: float
    compiled_max_residual: float
    baseline_max_residual: float
    compiled_active_count: int
    baseline_active_count: int
    baseline_final_feasible: bool
    compiled_final_feasible: bool


@dataclass(frozen=True)
class SummaryResult:
    case: str
    family: str
    base_problem_id: str
    timing_protocol: str
    baseline: str
    cut_policy: str
    repeats: int
    n: int
    p: int
    m: int
    d: int
    tightness: float
    target_tight_fraction: float | None
    screened_active_count: float
    screened_active_fraction: float
    screened_violated_count: float
    compiled_status: str
    baseline_status: str
    compiled_total_seconds: float
    compiled_total_seconds_min: float
    compiled_total_seconds_max: float
    compiled_oracle_seconds: float
    compiled_core_oracle_seconds: float
    compiled_verification_seconds: float
    baseline_verification_seconds: float
    compiled_build_seconds: float
    compiled_solve_wall_seconds: float
    compiled_solver_seconds: float
    compiled_solver_seconds_min: float
    compiled_solver_seconds_max: float
    compiled_modeling_seconds: float
    baseline_total_seconds: float
    baseline_total_seconds_min: float
    baseline_total_seconds_max: float
    baseline_build_seconds: float
    baseline_solve_wall_seconds: float
    baseline_solver_seconds: float
    baseline_modeling_seconds: float
    baseline_oracle_seconds: float
    baseline_core_oracle_seconds: float
    baseline_core_oracle_seconds_min: float
    baseline_core_oracle_seconds_max: float
    uplift: float
    uplift_min: float
    uplift_max: float
    core_uplift: float
    core_uplift_min: float
    core_uplift_max: float
    baseline_iterations: float
    oracle_calls: float
    oracle_iterations: float
    cuts: float
    objective_gap_abs: float
    x_gap_l2: float
    compiled_max_residual: float
    baseline_max_residual: float
    compiled_active_count: float
    baseline_active_count: float
    compiled_active_fraction: float
    baseline_active_fraction: float
    baseline_final_feasible_rate: float
    compiled_final_feasible_rate: float


SMOKE_CONFIGS = (
    BenchmarkConfig("q_small", seed=101, n=32, p=6, m=3, d=4),
    BenchmarkConfig("q_medium", seed=103, n=48, p=8, m=6, d=6),
)

ACTIVITY_CONFIGS = (
    BenchmarkConfig(
        "q_active_025", seed=107, n=8, p=8, m=8, d=6, target_tight_fraction=0.25
    ),
    BenchmarkConfig(
        "q_active_050", seed=107, n=8, p=8, m=8, d=6, target_tight_fraction=0.50
    ),
    BenchmarkConfig(
        "q_active_075", seed=107, n=8, p=8, m=8, d=6, target_tight_fraction=0.75
    ),
    BenchmarkConfig(
        "q_active_100", seed=107, n=8, p=8, m=8, d=6, target_tight_fraction=1.00
    ),
)

SCALE_CONFIGS = (
    BenchmarkConfig("q_m12_d8", seed=109, n=64, p=10, m=12, d=8, max_iters=25),
    BenchmarkConfig("q_m20_d12", seed=113, n=80, p=12, m=20, d=12, max_iters=20),
)

GRID_CONFIGS = tuple(
    BenchmarkConfig(
        f"q_grid_m{m}_d{d}",
        seed=1300 + 10 * m + d,
        n=max(8, d),
        p=max(8, d),
        m=m,
        d=d,
        target_tight_fraction=0.50,
        max_iters=30,
    )
    for m in (6, 12, 20, 40)
    for d in (4, 8, 12, 20)
)

AMORTIZATION_CONFIGS = (
    BenchmarkConfig(
        "q_amort_m12_d8",
        seed=1388,
        n=8,
        p=8,
        m=12,
        d=8,
        target_tight_fraction=0.50,
        max_iters=30,
    ),
)

BASELINES = ("eager", "lazy")
CUT_POLICIES = ("all", "most_violated")


def make_psd_matrix(rng: np.random.Generator, d: int, curvature: float) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    eigenvalues = curvature * (0.25 + rng.random(d))
    return q @ np.diag(eigenvalues) @ q.T


def trust_region_max(
    H: np.ndarray,
    s: np.ndarray,
    rho: float,
    *,
    tolerance: float,
    max_iters: int = 100,
) -> OracleResult:
    result = quadratic_ball_maximum(
        rho**2 * H, rho * s, tolerance=tolerance, max_iters=max_iters
    )
    return OracleResult(result.upper_bound, rho * result.point, result.iterations)


def build_instance(config: BenchmarkConfig) -> QuadraticInstance:
    if config.target_tight_fraction is not None:
        return build_controlled_active_instance(config)

    rng = np.random.default_rng(config.seed)
    A = rng.normal(size=(config.n, config.p)) / np.sqrt(config.n)
    truth = rng.normal(size=config.p)
    truth = 1.6 * truth / np.linalg.norm(truth)
    y = A @ truth + 0.02 * rng.normal(size=config.n)
    tight_count = config.m
    if config.target_tight_fraction is not None:
        tight_count = int(round(config.target_tight_fraction * config.m))

    atoms: list[QuadraticEllipsoidAtom] = []
    for index in range(config.m):
        H = make_psd_matrix(rng, config.d, config.curvature)
        S = 0.8 * rng.normal(size=(config.d, config.p)) / np.sqrt(config.p)
        s0 = np.zeros(config.d)
        r = np.zeros(config.p)
        g = np.zeros(config.p)
        base = trust_region_max(
            H, s0, config.rho, tolerance=config.oracle_tolerance
        ).value
        truth_support = trust_region_max(
            H, S @ truth + s0, config.rho, tolerance=config.oracle_tolerance
        ).value
        tight_h = base + config.tightness * max(0.0, truth_support - base)
        if index < tight_count:
            h = tight_h
        else:
            h = base + 4.0 * max(1.0, truth_support - base)
        atoms.append(
            QuadraticEllipsoidAtom(
                atom_id=f"quadratic_{index}",
                formulation="sdp",
                C=np.eye(config.d),
                rho=config.rho,
                H=H,
                S=S,
                s0=s0,
                r=r,
                r0=0.0,
                g=g,
                h=h,
            )
        )

    return QuadraticInstance(A=A, y=y, eta=config.eta, atoms=tuple(atoms))


def build_controlled_active_instance(config: BenchmarkConfig) -> QuadraticInstance:
    if config.n != config.p or config.d < 2 or config.p < 2:
        raise ValueError(
            "controlled active-fraction instances require n == p and d,p >= 2"
        )

    A = np.eye(config.p)
    y = np.zeros(config.p)
    y[0] = 3.0
    y[1] = 0.15
    target_active = int(round(config.target_tight_fraction * config.m))
    angle_span = 0.85 * np.pi
    angles = np.linspace(-angle_span / 2.0, angle_span / 2.0, max(target_active, 1))
    base = 0.5 * config.curvature * config.rho**2

    atoms: list[QuadraticEllipsoidAtom] = []
    for index in range(config.m):
        H = config.curvature * np.eye(config.d)
        S = np.zeros((config.d, config.p))
        if index < target_active:
            angle = float(angles[index])
            center = -np.array([np.cos(angle), np.sin(angle)])
            S[0, 0] = 1.0
            S[1, 1] = 1.0
            s0 = np.zeros(config.d)
            s0[:2] = -center
            h = base + config.rho
        else:
            s0 = np.zeros(config.d)
            h = base + 10.0 * config.rho
        atoms.append(
            QuadraticEllipsoidAtom(
                atom_id=f"controlled_quadratic_{index}",
                formulation="sdp",
                C=np.eye(config.d),
                rho=config.rho,
                H=H,
                S=S,
                s0=s0,
                r=np.zeros(config.p),
                r0=0.0,
                g=np.zeros(config.p),
                h=h,
            )
        )

    return QuadraticInstance(A=A, y=y, eta=0.0, atoms=tuple(atoms))


def run_trial(
    config: BenchmarkConfig,
    solver: str | None,
    *,
    repeat: int,
    baseline: str,
    cut_policy: str,
) -> TrialResult:
    instance = build_instance(config)
    screened, compiled, cutting = bench.measure_pair(
        config,
        instance,
        solver,
        repeat=repeat,
        baseline=baseline,
        cut_policy=cut_policy,
    )
    compiled_diag = compiled.diagnostics
    cutting_diag = cutting.diagnostics
    compiled_modeling = bench.modeling_seconds(
        compiled.solve_wall_seconds, compiled.solver_seconds
    )
    baseline_modeling = bench.modeling_seconds(
        cutting.solve_wall_seconds, cutting.solver_seconds
    )
    baseline_core_oracle = cutting.core_seconds
    uplift = (
        cutting.total_seconds / compiled.total_seconds
        if compiled.total_seconds > 0
        else float("inf")
    )
    core_uplift = (
        baseline_core_oracle / compiled.core_seconds
        if compiled.core_seconds > 0
        else float("inf")
    )
    return TrialResult(
        case=config.name,
        family="quadratic",
        base_problem_id=bench.base_problem_id(instance),
        timing_protocol=bench.TIMING_PROTOCOL,
        compiled_oracle_seconds=compiled.oracle_seconds,
        compiled_core_oracle_seconds=compiled.core_seconds,
        compiled_verification_seconds=compiled.verification_seconds,
        baseline_verification_seconds=cutting.verification_seconds,
        baseline=baseline,
        cut_policy=cut_policy,
        repeat=repeat,
        n=config.n,
        p=config.p,
        m=config.m,
        d=config.d,
        tightness=config.tightness,
        target_tight_fraction=config.target_tight_fraction,
        screened_active_count=screened.active_count,
        screened_violated_count=screened.violated_count,
        compiled_status=compiled.status,
        baseline_status=cutting.status,
        compiled_total_seconds=compiled.total_seconds,
        compiled_build_seconds=compiled.build_seconds,
        compiled_solve_wall_seconds=compiled.solve_wall_seconds,
        compiled_solver_seconds=compiled.solver_seconds,
        compiled_modeling_seconds=compiled_modeling,
        baseline_total_seconds=cutting.total_seconds,
        baseline_build_seconds=cutting.build_seconds,
        baseline_solve_wall_seconds=cutting.solve_wall_seconds,
        baseline_solver_seconds=cutting.solver_seconds,
        baseline_modeling_seconds=baseline_modeling,
        baseline_oracle_seconds=cutting.oracle_seconds,
        baseline_core_oracle_seconds=baseline_core_oracle,
        uplift=uplift,
        core_uplift=core_uplift,
        baseline_iterations=cutting.iterations,
        oracle_calls=cutting.oracle_calls,
        oracle_iterations=cutting.oracle_iterations,
        cuts=cutting.cuts,
        compiled_objective=compiled.objective,
        baseline_objective=cutting.objective,
        objective_gap_abs=abs(cutting.objective - compiled.objective),
        x_gap_l2=float(np.linalg.norm(cutting.x_value - compiled.x_value))
        if cutting.x_value is not None and compiled.x_value is not None
        else float("nan"),
        compiled_max_residual=compiled_diag.max_residual,
        baseline_max_residual=cutting_diag.max_residual,
        compiled_active_count=compiled_diag.active_count,
        baseline_active_count=cutting_diag.active_count,
        baseline_final_feasible=cutting.feasible,
        compiled_final_feasible=compiled.feasible,
    )


def median(values: Iterable[float]) -> float:
    return float(statistics.median(values))


def minimum(values: Iterable[float]) -> float:
    return float(min(values))


def maximum(values: Iterable[float]) -> float:
    return float(max(values))


def status_summary(values: Iterable[str]) -> str:
    unique = sorted(set(values))
    return unique[0] if len(unique) == 1 else "mixed:" + ",".join(unique)


def summarize_trials(trials: list[TrialResult]) -> list[SummaryResult]:
    grouped: dict[tuple[str, str, str, str], list[TrialResult]] = defaultdict(list)
    for trial in trials:
        grouped[
            (trial.case, trial.base_problem_id, trial.baseline, trial.cut_policy)
        ].append(trial)

    summaries: list[SummaryResult] = []
    for group in grouped.values():
        first = group[0]
        summaries.append(
            SummaryResult(
                case=first.case,
                family=first.family,
                base_problem_id=first.base_problem_id,
                timing_protocol=first.timing_protocol,
                compiled_oracle_seconds=median(
                    t.compiled_oracle_seconds for t in group
                ),
                compiled_core_oracle_seconds=median(
                    t.compiled_core_oracle_seconds for t in group
                ),
                compiled_verification_seconds=median(
                    t.compiled_verification_seconds for t in group
                ),
                baseline_verification_seconds=median(
                    t.baseline_verification_seconds for t in group
                ),
                baseline=first.baseline,
                cut_policy=first.cut_policy,
                repeats=len(group),
                n=first.n,
                p=first.p,
                m=first.m,
                d=first.d,
                tightness=first.tightness,
                target_tight_fraction=first.target_tight_fraction,
                screened_active_count=median(
                    trial.screened_active_count for trial in group
                ),
                screened_active_fraction=median(
                    trial.screened_active_count / trial.m for trial in group
                ),
                screened_violated_count=median(
                    trial.screened_violated_count for trial in group
                ),
                compiled_status=status_summary(
                    trial.compiled_status for trial in group
                ),
                baseline_status=status_summary(
                    trial.baseline_status for trial in group
                ),
                compiled_total_seconds=median(
                    trial.compiled_total_seconds for trial in group
                ),
                compiled_total_seconds_min=minimum(
                    trial.compiled_total_seconds for trial in group
                ),
                compiled_total_seconds_max=maximum(
                    trial.compiled_total_seconds for trial in group
                ),
                compiled_build_seconds=median(
                    trial.compiled_build_seconds for trial in group
                ),
                compiled_solve_wall_seconds=median(
                    trial.compiled_solve_wall_seconds for trial in group
                ),
                compiled_solver_seconds=median(
                    trial.compiled_solver_seconds for trial in group
                ),
                compiled_solver_seconds_min=minimum(
                    trial.compiled_solver_seconds for trial in group
                ),
                compiled_solver_seconds_max=maximum(
                    trial.compiled_solver_seconds for trial in group
                ),
                compiled_modeling_seconds=median(
                    trial.compiled_modeling_seconds for trial in group
                ),
                baseline_total_seconds=median(
                    trial.baseline_total_seconds for trial in group
                ),
                baseline_total_seconds_min=minimum(
                    trial.baseline_total_seconds for trial in group
                ),
                baseline_total_seconds_max=maximum(
                    trial.baseline_total_seconds for trial in group
                ),
                baseline_build_seconds=median(
                    trial.baseline_build_seconds for trial in group
                ),
                baseline_solve_wall_seconds=median(
                    trial.baseline_solve_wall_seconds for trial in group
                ),
                baseline_solver_seconds=median(
                    trial.baseline_solver_seconds for trial in group
                ),
                baseline_modeling_seconds=median(
                    trial.baseline_modeling_seconds for trial in group
                ),
                baseline_oracle_seconds=median(
                    trial.baseline_oracle_seconds for trial in group
                ),
                baseline_core_oracle_seconds=median(
                    trial.baseline_core_oracle_seconds for trial in group
                ),
                baseline_core_oracle_seconds_min=minimum(
                    trial.baseline_core_oracle_seconds for trial in group
                ),
                baseline_core_oracle_seconds_max=maximum(
                    trial.baseline_core_oracle_seconds for trial in group
                ),
                uplift=bench.relative_time(
                    group, "baseline_total_seconds", "compiled_total_seconds"
                ),
                uplift_min=minimum(trial.uplift for trial in group),
                uplift_max=maximum(trial.uplift for trial in group),
                core_uplift=bench.relative_time(
                    group,
                    "baseline_core_oracle_seconds",
                    "compiled_core_oracle_seconds",
                ),
                core_uplift_min=minimum(trial.core_uplift for trial in group),
                core_uplift_max=maximum(trial.core_uplift for trial in group),
                baseline_iterations=median(
                    trial.baseline_iterations for trial in group
                ),
                oracle_calls=median(trial.oracle_calls for trial in group),
                oracle_iterations=median(trial.oracle_iterations for trial in group),
                cuts=median(trial.cuts for trial in group),
                objective_gap_abs=median(trial.objective_gap_abs for trial in group),
                x_gap_l2=median(trial.x_gap_l2 for trial in group),
                compiled_max_residual=median(
                    trial.compiled_max_residual for trial in group
                ),
                baseline_max_residual=median(
                    trial.baseline_max_residual for trial in group
                ),
                compiled_active_count=median(
                    trial.compiled_active_count for trial in group
                ),
                baseline_active_count=median(
                    trial.baseline_active_count for trial in group
                ),
                compiled_active_fraction=median(
                    trial.compiled_active_count / trial.m for trial in group
                ),
                baseline_active_fraction=median(
                    trial.baseline_active_count / trial.m for trial in group
                ),
                compiled_final_feasible_rate=statistics.fmean(
                    trial.compiled_final_feasible for trial in group
                ),
                baseline_final_feasible_rate=statistics.fmean(
                    trial.baseline_final_feasible for trial in group
                ),
            )
        )
    return sorted(
        summaries, key=lambda result: (result.case, result.baseline, result.cut_policy)
    )


def format_optional_fraction(value: float | None) -> str:
    return "random" if value is None else f"{100 * value:.0f}%"


def print_table(results: list[SummaryResult]) -> None:
    headers = (
        "case",
        "base",
        "cutsel",
        "rep",
        "m",
        "d",
        "target",
        "screen%",
        "comp",
        "comp_core",
        "comp_oracle",
        "comp_model",
        "cut",
        "uplift",
        "core_up",
        "cut_core",
        "cut_model",
        "cut_oracle",
        "iters",
        "oracles",
        "oracle_it",
        "cuts",
        "act_c%",
        "act_b%",
        "obj_gap",
        "x_gap",
        "resid_b",
        "feas",
        "status",
    )
    rows = [
        (
            result.case,
            result.baseline,
            result.cut_policy,
            str(result.repeats),
            str(result.m),
            str(result.d),
            format_optional_fraction(result.target_tight_fraction),
            f"{100 * result.screened_active_fraction:.0f}%",
            f"{result.compiled_total_seconds:.4f}",
            f"{result.compiled_solver_seconds:.4f}",
            f"{result.compiled_oracle_seconds:.4f}",
            f"{result.compiled_modeling_seconds:.4f}",
            f"{result.baseline_total_seconds:.4f}",
            f"{result.uplift:.2f}x",
            f"{result.core_uplift:.2f}x",
            f"{result.baseline_solver_seconds:.4f}",
            f"{result.baseline_modeling_seconds:.4f}",
            f"{result.baseline_oracle_seconds:.4f}",
            f"{result.baseline_iterations:.0f}",
            f"{result.oracle_calls:.0f}",
            f"{result.oracle_iterations:.0f}",
            f"{result.cuts:.0f}",
            f"{100 * result.compiled_active_fraction:.0f}%",
            f"{100 * result.baseline_active_fraction:.0f}%",
            f"{result.objective_gap_abs:.2e}",
            f"{result.x_gap_l2:.2e}",
            f"{result.baseline_max_residual:.2e}",
            f"{100 * result.baseline_final_feasible_rate:.0f}%",
            result.baseline_status,
        )
        for result in results
    ]
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)))


def write_csv(path: Path, rows: Sequence[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[field.name for field in fields(rows[0])]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def perturbed_y_values(
    instance: QuadraticInstance,
    *,
    seed: int,
    workload_size: int,
) -> list[np.ndarray]:
    if workload_size < 1:
        raise ValueError("workload_size must be positive")
    rng = np.random.default_rng(seed + 20_000)
    norm_scale = np.linalg.norm(instance.y) / max(1.0, np.sqrt(instance.y.size))
    noise_scale = 0.01 * max(1.0, norm_scale)
    values = [instance.y]
    for _ in range(workload_size - 1):
        values.append(instance.y + noise_scale * rng.normal(size=instance.y.shape))
    return values


def run_amortization_suite(
    configs: Sequence[BenchmarkConfig],
    solver: str | None,
    *,
    workload_size: int,
    baselines: Sequence[str],
) -> list[AmortizationResult]:
    rows = []
    for config in configs:
        instance = build_instance(config)
        y_values = perturbed_y_values(
            instance, seed=config.seed, workload_size=workload_size
        )
        rows.extend(
            bench.amortization_rows(config, instance, solver, y_values, baselines)
        )
    return rows


def print_amortization_table(results: Sequence[AmortizationResult]) -> None:
    headers = (
        "case",
        "strategy",
        "N",
        "m",
        "d",
        "target",
        "screen%",
        "build",
        "solve",
        "core",
        "oracle",
        "total",
        "cold",
        "warm_med",
        "marg_med",
        "marg_min",
        "marg_max",
        "iters",
        "oracles",
        "oracle_it",
        "cuts",
        "pool",
        "feas",
    )
    rows = [
        (
            result.case,
            result.strategy,
            str(result.workload_size),
            str(result.m),
            str(result.d),
            format_optional_fraction(result.target_tight_fraction),
            f"{100 * result.screened_active_fraction:.0f}%",
            f"{result.build_seconds:.4f}",
            f"{result.solve_wall_seconds:.4f}",
            f"{result.solver_seconds:.4f}",
            f"{result.oracle_seconds:.4f}",
            f"{result.total_seconds:.4f}",
            f"{result.cold_seconds:.4f}",
            f"{result.median_warm_seconds:.4f}"
            if result.median_warm_seconds is not None
            else "-",
            f"{result.median_marginal_seconds:.4f}",
            f"{result.min_marginal_seconds:.4f}",
            f"{result.max_marginal_seconds:.4f}",
            f"{result.iterations:.1f}",
            f"{result.oracle_calls:.1f}",
            f"{result.oracle_iterations:.1f}",
            f"{result.cuts:.1f}",
            str(result.final_cut_pool),
            f"{100 * result.feasible_rate:.0f}%",
        )
        for result in results
    ]
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)))


def selected_configs(suite: str, case: str | None) -> list[BenchmarkConfig]:
    if suite == "activity":
        configs = list(ACTIVITY_CONFIGS)
    elif suite == "scale":
        configs = list(SCALE_CONFIGS)
    elif suite == "grid":
        configs = list(GRID_CONFIGS)
    elif suite == "amortization":
        configs = list(AMORTIZATION_CONFIGS)
    else:
        configs = list(SMOKE_CONFIGS)
    if case is not None:
        configs = [config for config in configs if config.name == case]
    return configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("smoke", "activity", "scale", "grid", "amortization"),
        default="smoke",
    )
    parser.add_argument("--case", help="Run one case from the selected suite.")
    parser.add_argument(
        "--repeat", type=int, default=3, help="Median repetitions per row."
    )
    parser.add_argument(
        "--baseline", choices=BASELINES, action="append", dest="baselines"
    )
    parser.add_argument(
        "--cut-policy",
        choices=CUT_POLICIES,
        default="all",
        help="Add all violated cuts per round, or only the most violated cut.",
    )
    parser.add_argument(
        "--csv", type=Path, help="Write summarized benchmark rows to CSV."
    )
    parser.add_argument("--raw-csv", type=Path, help="Write every repetition to CSV.")
    parser.add_argument(
        "--workload-size",
        type=int,
        default=50,
        help="Number of repeated solves for the amortization suite.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    solver = bench.choose_solver()
    configs = selected_configs(args.suite, args.case)
    if not configs:
        raise SystemExit(
            f"no benchmark cases match suite={args.suite!r} case={args.case!r}"
        )

    baselines = tuple(args.baselines or BASELINES)
    if args.suite == "amortization":
        amortization_baselines = tuple(args.baselines or ("lazy",))
        summaries = run_amortization_suite(
            configs,
            solver,
            workload_size=args.workload_size,
            baselines=amortization_baselines,
        )
        print(f"solver: {solver or 'default'}")
        print(f"suite: {args.suite}, workload size: {args.workload_size}")
        print_amortization_table(summaries)
        if args.csv:
            write_csv(args.csv, summaries)
            print(f"wrote {args.csv}")
        return

    trials: list[TrialResult] = []
    for repeat in range(args.repeat):
        for config in configs:
            for baseline in baselines:
                trials.append(
                    run_trial(
                        config,
                        solver,
                        repeat=repeat,
                        baseline=baseline,
                        cut_policy=args.cut_policy,
                    )
                )

    summaries = summarize_trials(trials)
    print(f"solver: {solver or 'default'}")
    print(f"suite: {args.suite}, repeats: {args.repeat}")
    print_table(summaries)
    if args.csv:
        write_csv(args.csv, summaries)
        print(f"wrote {args.csv}")
    if args.raw_csv:
        write_csv(args.raw_csv, trials)
        print(f"wrote {args.raw_csv}")


if __name__ == "__main__":
    main()
