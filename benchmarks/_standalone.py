"""Common measurement protocol for the SOCP and SDP regression benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import statistics
import time
from typing import Sequence

import cvxpy as cp
import numpy as np

from residopt import EllipsoidSupportAtom, QuadraticEllipsoidAtom, ResidualCompiler
from residopt.validation import positive_integer

TIMING_PROTOCOL = "verified-v2"
Atom = EllipsoidSupportAtom | QuadraticEllipsoidAtom
Cut = tuple[int, np.ndarray]


@dataclass(frozen=True)
class Instance:
    A: np.ndarray
    y: np.ndarray
    eta: float
    atoms: tuple[Atom, ...]

    def fresh(self) -> Instance:
        """Share regression data, rebuilding only atoms with lazy caches."""
        return replace(self, atoms=tuple(replace(atom) for atom in self.atoms))


def base_problem_id(instance: Instance) -> str:
    """Hash the unperturbed numerical problem, independent of policy and naming."""
    digest = hashlib.sha256(b"residopt-regression-v1\0")

    def add(name, value):
        array = np.asarray(value, dtype="<f8")
        digest.update(f"{name}:{array.shape}:".encode())
        digest.update(array.tobytes(order="C"))

    add("A", instance.A)
    add("y", instance.y)
    add("eta", instance.eta)
    for atom in instance.atoms:
        digest.update(type(atom).__name__.encode() + b"\0")
        for field in fields(atom):
            if field.name not in {
                "atom_id",
                "formulation",
                "oracle_calls_estimate",
                "oracle_tolerance",
            }:
                add(field.name, getattr(atom, field.name))
    return digest.hexdigest()


@dataclass(frozen=True)
class ResidualDiagnostics:
    max_residual: float
    active_count: int
    violated_count: int


@dataclass
class SolveTrace:
    status: str = "not_started"
    objective: float = float("nan")
    x_value: np.ndarray | None = None
    diagnostics: ResidualDiagnostics | None = None
    feasible: bool = False
    total_seconds: float = 0.0
    build_seconds: float = 0.0
    solve_wall_seconds: float = 0.0
    solver_seconds: float = 0.0
    oracle_seconds: float = 0.0
    verification_seconds: float = 0.0
    iterations: int = 0
    oracle_calls: int = 0
    oracle_iterations: int = 0
    cuts: int = 0

    @property
    def core_seconds(self):
        return self.solver_seconds + self.oracle_seconds


@dataclass(frozen=True)
class Arm:
    solves: list[SolveTrace]
    total_seconds: float
    final_cut_pool: int


@dataclass(frozen=True)
class AmortizationResult:
    case: str
    family: str
    base_problem_id: str
    timing_protocol: str
    strategy: str
    workload_size: int
    n: int
    p: int
    m: int
    d: int
    target_active_fraction: float | None
    target_tight_fraction: float | None
    screened_active_count: int
    screened_active_fraction: float
    screened_violated_count: int
    build_seconds: float
    solve_wall_seconds: float
    solver_seconds: float
    oracle_seconds: float
    verification_seconds: float
    total_seconds: float
    cold_seconds: float
    warm_seconds: float
    median_warm_seconds: float | None
    median_marginal_seconds: float
    min_marginal_seconds: float
    max_marginal_seconds: float
    iterations: float
    oracle_calls: float
    oracle_iterations: float
    cuts: float
    final_cut_pool: int
    feasible_rate: float


def choose_solver() -> str | None:
    installed = set(cp.installed_solvers())
    return next((s for s in ("CLARABEL", "SCS") if s in installed), None)


def solve_kwargs(solver: str | None, tolerance: float) -> dict[str, object]:
    kwargs = {"solver": solver, "warm_start": True}
    if solver == "CLARABEL":
        kwargs.update(tol_gap_abs=tolerance, tol_gap_rel=tolerance, tol_feas=tolerance)
    elif solver == "SCS":
        kwargs["eps"] = tolerance
    return kwargs


def modeling_seconds(solve_wall_seconds: float, solver_seconds: float) -> float:
    return (
        max(0.0, solve_wall_seconds - solver_seconds)
        if np.isfinite(solver_seconds)
        else float("nan")
    )


def relative_time(trials, baseline: str, compiled: str) -> float:
    """Use the same arm medians for winner labels and excess-time calculation."""
    numerator = statistics.median(getattr(t, baseline) for t in trials)
    denominator = statistics.median(getattr(t, compiled) for t in trials)
    return numerator / denominator if denominator > 0 else float("nan")


def regression_model(instance: Instance, target):
    x = cp.Variable(instance.A.shape[1], name="x")
    tau = cp.Variable(nonneg=True, name="tau")
    radius = cp.Variable(nonneg=True, name="radius")
    objective = tau + instance.eta * radius
    constraints = [
        cp.norm(instance.A @ x - target, 2) <= tau,
        cp.norm(x, 2) <= radius,
    ]
    return x, objective, constraints


def diagnostics(bounds: np.ndarray, config) -> ResidualDiagnostics:
    return ResidualDiagnostics(
        max_residual=float(np.max(bounds)),
        active_count=int(np.sum(bounds >= -config.active_tolerance)),
        violated_count=int(np.sum(bounds > config.robust_tolerance)),
    )


def run_nominal_screen(
    config, instance: Instance, solver: str | None
) -> ResidualDiagnostics:
    """Measure a pre-solve feature without preparing either timed arm."""
    screen = instance.fresh()
    x, objective, constraints = regression_model(screen, screen.y)
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(**solve_kwargs(solver, config.solver_tolerance))
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or x.value is None:
        raise RuntimeError(f"nominal screen failed: {problem.status}")
    bounds = [
        a.residual_value(x.value, tolerance=config.oracle_tolerance)
        for a in screen.atoms
    ]
    return diagnostics(np.asarray(bounds), config)


def scenario_cut(atom: Atom, x, point):
    # Precompute coefficients once per scenario, as in the original baselines.
    coefficients = atom.S.T @ point - atom.g
    rhs = atom.h - float(atom.s0 @ point)
    if isinstance(atom, QuadraticEllipsoidAtom):
        coefficients += atom.r
        rhs -= atom.r0 + 0.5 * float(point @ atom.H @ point)
    return coefficients @ x <= rhs


def _solve(trace, problem, x, solve, options):
    start = time.perf_counter()
    value = solve(**options)
    trace.solve_wall_seconds += time.perf_counter() - start
    core = getattr(problem.solver_stats, "solve_time", None)
    trace.solver_seconds += float(core) if core is not None else float("nan")
    trace.iterations += 1
    trace.status = problem.status
    trace.x_value = None
    trace.objective = float("nan") if value is None else float(value)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        return
    if (
        x.value is None
        or not np.isfinite(trace.objective)
        or not np.all(np.isfinite(x.value))
    ):
        trace.status = "invalid_solution"
        return
    trace.x_value = np.array(x.value, copy=True)


def _evaluate(trace, atoms, indices, tolerance):
    start = time.perf_counter()
    results = {
        index: atoms[index].oracle(trace.x_value, tolerance=tolerance)
        for index in indices
    }
    trace.oracle_seconds += time.perf_counter() - start
    trace.oracle_calls += len(results)
    trace.oracle_iterations += sum(r.iterations for r in results.values())
    return results


def _cutting_plane(
    config,
    instance,
    target,
    trace,
    options,
    baseline,
    cut_policy,
    inner_tolerance,
    initial_cuts,
):
    start = time.perf_counter()
    x, objective, constraints = regression_model(instance, target)
    points = list(initial_cuts)
    constraints.extend(scenario_cut(instance.atoms[i], x, point) for i, point in points)
    trace.build_seconds += time.perf_counter() - start
    indices = range(len(instance.atoms))
    active = indices
    for iteration in range(1, config.max_iters + 1):
        start = time.perf_counter()
        problem = cp.Problem(cp.Minimize(objective), list(constraints))
        trace.build_seconds += time.perf_counter() - start
        _solve(trace, problem, x, problem.solve, options)
        if trace.x_value is None:
            break

        results = _evaluate(trace, instance.atoms, active, config.oracle_tolerance)
        if len(results) < len(indices) and all(
            r.upper_bound <= inner_tolerance for r in results.values()
        ):
            remaining = [i for i in indices if i not in results]
            results.update(
                _evaluate(trace, instance.atoms, remaining, config.oracle_tolerance)
            )

        violated = [
            i for i, result in results.items() if result.upper_bound > inner_tolerance
        ]
        if not violated:
            trace.status = "verified"
            break
        # A dual upper bound alone cannot provide a violated scenario.
        violated = [i for i in violated if results[i].residual > inner_tolerance]
        if not violated:
            trace.status = "inconclusive"
            break
        if iteration == config.max_iters:
            trace.status = "iteration_limit"
            break
        if cut_policy == "most_violated":
            violated = [max(violated, key=lambda i: results[i].residual)]
        start = time.perf_counter()
        for i in violated:
            point = results[i].point
            constraints.append(scenario_cut(instance.atoms[i], x, point))
            points.append((i, point))
        trace.build_seconds += time.perf_counter() - start
        active = violated if baseline == "lazy" else indices
    trace.cuts = len(points)
    return problem, points


def _verify(config, instance, problem, trace):
    """Independently check the final candidate on both arms, inside the wall timer."""
    start = time.perf_counter()
    if trace.x_value is None:
        trace.diagnostics = ResidualDiagnostics(float("inf"), 0, len(instance.atoms))
        return set()
    indices = range(len(instance.atoms))
    checks = _evaluate(trace, instance.atoms, indices, config.oracle_tolerance)
    bounds = np.array([checks[i].upper_bound for i in indices])
    trace.diagnostics = diagnostics(bounds, config)
    violations = (np.asarray(c.violation()) for c in problem.constraints)
    master_ok = all(
        np.all(np.isfinite(v)) and np.all(v <= config.robust_tolerance)
        for v in violations
    )
    trace.feasible = (
        trace.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE, "verified"}
        and master_ok
        and trace.diagnostics.violated_count == 0
    )
    if trace.status == "verified" and not trace.feasible:
        trace.status = "inner_verified_final_infeasible"
    trace.verification_seconds = time.perf_counter() - start
    return set(np.flatnonzero(bounds >= -config.active_tolerance))


def measure_arm(
    config,
    instance: Instance,
    solver: str | None,
    *,
    baseline: str | None = None,
    cut_policy: str = "all",
    inner_tolerance: float | None = None,
    y_values: Sequence[np.ndarray] | None = None,
    warm_cuts: bool = False,
    drop_inactive_cuts: bool = False,
) -> Arm:
    """Time one uninterrupted workload. Only data generation and cloning precede it."""
    instance = instance.fresh()
    targets = [instance.y] if y_values is None else y_values
    positive_integer(len(targets), "workload_size")
    positive_integer(config.max_iters, "max_iters")
    if inner_tolerance is None:
        inner_tolerance = config.robust_tolerance
    traces = []
    pool: list[Cut] = []
    started = previous = time.perf_counter()
    options = solve_kwargs(solver, config.solver_tolerance)
    if baseline is None:
        target = (
            instance.y if y_values is None else cp.Parameter(instance.y.shape, name="y")
        )
        x, objective, constraints = regression_model(instance, target)
        compiled = ResidualCompiler().compile_problem(
            objective=objective, x=x, atoms=instance.atoms, base_constraints=constraints
        )
        if not compiled.is_fully_compiled:
            raise RuntimeError("compiled benchmark requires all atoms to be compiled")
        build_seconds = time.perf_counter() - started

    for y in targets:
        trace = SolveTrace()
        if baseline is None:
            if not traces:
                trace.build_seconds = build_seconds
            if y_values is not None:
                target.value = y
            problem = compiled.problem
            _solve(trace, problem, x, compiled.solve_master, options)
        else:
            problem, points = _cutting_plane(
                config,
                instance,
                y,
                trace,
                options,
                baseline,
                cut_policy,
                inner_tolerance,
                pool,
            )
        active = _verify(config, instance, problem, trace)
        if baseline is not None and warm_cuts:
            if drop_inactive_cuts:
                # The final pass already measured activity on every atom.
                latest = {i: p for i, p in points if i in active}
                pool = list(latest.items())
            else:
                pool = points
        traces.append(trace)
        finished = time.perf_counter()
        trace.total_seconds = finished - previous
        previous = finished
    return Arm(traces, finished - started, len(pool))


def measure_pair(
    config, instance, solver, *, repeat, baseline, cut_policy, inner_tolerance=None
):
    """Alternate arm order across repeats while keeping both preparations cold."""
    screened = run_nominal_screen(config, instance, solver)
    arms = {}
    for strategy in (None, baseline) if repeat % 2 == 0 else (baseline, None):
        arms[strategy] = measure_arm(
            config,
            instance,
            solver,
            baseline=strategy,
            cut_policy=cut_policy,
            inner_tolerance=inner_tolerance,
        ).solves[0]
    return screened, arms[None], arms[baseline]


def amortization_rows(config, instance, solver, y_values, baselines):
    screened = run_nominal_screen(config, instance, solver)
    problem_id = base_problem_id(instance)
    strategies = [("compiled_cached", {})]
    for baseline in baselines:
        for name, warm, drop in (
            ("scratch", False, False),
            ("warm", True, False),
            ("warm_drop", True, True),
        ):
            strategies.append(
                (
                    f"cut_{name}_{baseline}",
                    dict(baseline=baseline, warm_cuts=warm, drop_inactive_cuts=drop),
                )
            )
    rows = []
    for strategy, kwargs in strategies:
        arm = measure_arm(config, instance, solver, y_values=y_values, **kwargs)
        traces = arm.solves
        marginal = [t.total_seconds for t in traces]
        rows.append(
            AmortizationResult(
                case=config.name,
                family="quadratic"
                if isinstance(instance.atoms[0], QuadraticEllipsoidAtom)
                else "socp",
                base_problem_id=problem_id,
                timing_protocol=TIMING_PROTOCOL,
                strategy=strategy,
                workload_size=len(traces),
                n=config.n,
                p=config.p,
                m=config.m,
                d=config.d,
                target_active_fraction=getattr(config, "target_active_fraction", None),
                target_tight_fraction=getattr(config, "target_tight_fraction", None),
                screened_active_count=screened.active_count,
                screened_active_fraction=screened.active_count / config.m,
                screened_violated_count=screened.violated_count,
                build_seconds=sum(t.build_seconds for t in traces),
                solve_wall_seconds=sum(t.solve_wall_seconds for t in traces),
                solver_seconds=sum(t.solver_seconds for t in traces),
                oracle_seconds=sum(t.oracle_seconds for t in traces),
                verification_seconds=sum(t.verification_seconds for t in traces),
                total_seconds=arm.total_seconds,
                cold_seconds=marginal[0],
                warm_seconds=arm.total_seconds - marginal[0],
                median_warm_seconds=statistics.median(marginal[1:])
                if len(traces) > 1
                else None,
                median_marginal_seconds=statistics.median(marginal),
                min_marginal_seconds=min(marginal),
                max_marginal_seconds=max(marginal),
                iterations=statistics.fmean(t.iterations for t in traces),
                oracle_calls=statistics.fmean(t.oracle_calls for t in traces),
                oracle_iterations=statistics.fmean(t.oracle_iterations for t in traces),
                cuts=statistics.fmean(t.cuts for t in traces),
                final_cut_pool=arm.final_cut_pool,
                feasible_rate=statistics.fmean(t.feasible for t in traces),
            )
        )
    return rows
