"""Residual compilation and verified master/oracle solves."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Callable, Iterable, NoReturn

import cvxpy as cp
import numpy as np

from ._budget_batch import (
    BudgetExtension,
    BudgetVerification,
    budget_batch,
    can_batch_budget,
    can_promote_budget,
    verification_groups,
)
from ._highs import PersistentHighs, options as highs_options
from ._promotion import PromotionHistory
from .atoms import (
    AtomDescription,
    QuadraticEllipsoidAtom,
    RobustAtom,
    _SOCP_TEMPLATE,
    _spectral_batch,
)
from .certificates import CertificateLabel, ResidualCertificate, Strategy, model_name
from .cost import (
    BudgetPromotionPolicy,
    CostAwarePromotionPolicy,
    StrategyContext,
    StrategyDecision,
    choose_strategy,
    compilation_exclusion,
)
from .cut_pool import CutPoolPolicy, Scenario, ScenarioKey, select_cuts
from .diagnostics import (
    BudgetPromotion,
    CompilationTiming,
    HighsStats,
    OracleStats,
    PromotionDecision,
    SolveTiming,
)
from .lp_selector import LPSelection, LPStrategySelector
from .oracles import OracleResult, checked_result
from .validation import nonnegative_scalar, positive_integer, positive_scalar


@dataclass(frozen=True)
class ScreenedAtom:
    """Nominal-screen diagnostic for one robust atom."""

    atom_id: str
    residual: float
    active: bool
    violated: bool
    selected_for_compilation: bool


@dataclass(frozen=True)
class ResidualCheck:
    atom_id: str
    residual: float
    upper_bound: float


@dataclass(frozen=True)
class SolveReport:
    """Snapshot of the last robust solve, distinct from CVXPY's master status."""

    status: str
    master_status: str | None
    objective: float | None
    rounds: int
    cuts_added: int
    robust_tolerance: float
    checks: tuple[ResidualCheck, ...] = ()
    recovered_atoms: tuple[str, ...] = ()
    timing: SolveTiming = field(default_factory=SolveTiming)
    oracle_stats: tuple[OracleStats, ...] = ()
    compiled_models: tuple[str, ...] = ()
    cuts_retained: int = 0
    cuts_discarded: int = 0
    duplicates_skipped: int = 0
    highs: HighsStats | None = None
    promotions: tuple[BudgetPromotion, ...] = ()
    promotion_decisions: tuple[PromotionDecision, ...] = ()

    @property
    def promoted_atoms(self) -> tuple[str, ...]:
        return tuple(p.atom_id for p in self.promotions)

    @property
    def cuts_retired(self) -> int:
        return sum(p.cuts_retired for p in self.promotions)

    @property
    def cut_pool_size(self) -> int:
        """Installed scenario cuts in the final master of this solve."""
        return self.cuts_retained + self.cuts_added - self.cuts_retired

    @property
    def robust_feasible(self) -> bool:
        return self.status == "verified"

    @property
    def max_residual(self) -> float | None:
        return max((check.upper_bound for check in self.checks), default=None)


class RobustSolveError(RuntimeError):
    """The master/oracle loop could not verify a robust solution."""

    def __init__(self, message: str, report: SolveReport) -> None:
        super().__init__(message)
        self.report = report


def _can_group(atom: RobustAtom) -> bool:
    # Subclasses and overrides own their compilation and certificate contracts.
    return (
        type(atom) is QuadraticEllipsoidAtom
        and "compile" not in vars(atom)
        and "describe" not in vars(atom)
        and atom._quadratic_plan(grouped=True)[0] == _SOCP_TEMPLATE
    )


def _emit(
    plans: list[tuple[RobustAtom, AtomDescription]],
    x: cp.Variable,
    constraints: list[Any],
    variables: dict[str, cp.Expression],
    *,
    batch: bool,
    batch_budget: bool,
    extensions: list[BudgetExtension] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Emit previously authorized plans into a new or revised master."""

    def install(rows: list[Any], auxiliary: dict[str, cp.Expression]) -> None:
        if variables.keys() & auxiliary.keys():
            raise ValueError("auxiliary variable names must be unique")
        constraints.extend(rows)
        variables.update(auxiliary)

    grouped = []
    budget_rows = []
    group_budgets = batch_budget and sum(can_batch_budget(a) for a, _ in plans) > 1
    for atom, desc in plans:
        if batch and _can_group(atom) and desc.certificate.template == _SOCP_TEMPLATE:
            if atom._describe_quadratic(grouped=True) != desc:
                raise ValueError("batch must match its original description")
            grouped.append(atom)
            continue
        if group_budgets and can_batch_budget(atom):
            if atom.describe() != desc:
                raise ValueError("batch must match its original description")
            budget_rows.append(atom)
            continue
        compiled = atom.compile(x)
        if (
            compiled.certificate != desc.certificate
            or compiled.cost != desc.cost
            or compiled.oracle_cost != desc.oracle_cost
        ):
            raise ValueError("compiled atom must match its original description")
        install(compiled.constraints, compiled.variables)
        if extensions is not None:
            extensions.append(
                BudgetExtension.individual(
                    atom, compiled.constraints, compiled.variables
                )
            )
    if grouped:
        install(*_spectral_batch(grouped, x))
    if budget_rows:
        install(*budget_batch(budget_rows, x, extensions=extensions))
    return (
        tuple(a.atom_id for a in grouped) if len(grouped) > 1 else (),
        tuple(a.atom_id for a in budget_rows),
    )


@dataclass
class CompiledModel:
    """A CVXPY master, original atoms, and separate rewrite/solve audit trails."""

    problem: cp.Problem
    constraints: list[Any]
    certificates: list[ResidualCertificate]
    decisions: list[StrategyDecision]
    variables: dict[str, cp.Expression]
    oracle_atoms: list[RobustAtom]
    screened_atoms: list[ScreenedAtom] = field(default_factory=list)
    atoms: tuple[RobustAtom, ...] = ()
    x: cp.Variable | None = None
    screening_status: str | None = None
    _exact_plans: tuple[AtomDescription, ...] = field(default=(), repr=False)
    _batch: bool = field(default=False, repr=False)
    spectral_batches: tuple[tuple[str, ...], ...] = ()
    budget_batches: tuple[tuple[str, ...], ...] = ()
    _batch_budget: bool = field(default=False, repr=False)
    _budget_groups: tuple[BudgetVerification, ...] = field(default=(), repr=False)
    _budget_promotion: BudgetPromotionPolicy | None = field(default=None, repr=False)
    _promotion_history: PromotionHistory | None = field(default=None, repr=False)
    _violation_counts: dict[str, int] = field(default_factory=dict, repr=False)
    _promotion_batches: int = field(default=0, init=False, repr=False)
    # Only scenario cuts have entries. Promotion and recovery can append permanent
    # counterparts after cuts, so the pool need not be a contiguous suffix.
    _cuts: dict[int, Scenario] = field(default_factory=dict, init=False, repr=False)
    _highs: PersistentHighs | None = field(default=None, init=False, repr=False)
    solve_report: SolveReport | None = field(default=None, init=False)
    lp_selection: LPSelection | None = None
    compilation_timing: CompilationTiming = field(
        default_factory=CompilationTiming, init=False
    )

    @property
    def is_fully_compiled(self) -> bool:
        return not self.oracle_atoms

    @property
    def exact_certificates(self) -> bool:
        """Whether every atom was emitted exactly for the original model.

        This describes the formulation, not the feasibility of a solution.
        """
        return self.is_fully_compiled and all(
            certificate.is_exact
            and certificate.certified_model == "original"
            and certificate.strategy is Strategy.COMPILE
            for certificate in self.certificates
        )

    @property
    def screened_active_count(self) -> int:
        return sum(screened.active for screened in self.screened_atoms)

    @property
    def screened_violated_count(self) -> int:
        return sum(screened.violated for screened in self.screened_atoms)

    def _backend(self, backend: str, kwargs: dict) -> PersistentHighs | None:
        if backend == "cvxpy":
            self._highs = None
            return None
        if backend != "persistent_highs":
            raise ValueError("backend must be 'cvxpy' or 'persistent_highs'")
        opts, warm_start = highs_options(**kwargs)
        if self._highs is None:
            self._highs = PersistentHighs()
        self._highs.begin(opts, warm_start)
        return self._highs

    def solve_master(self, *, backend: str = "cvxpy", **kwargs: Any) -> float:
        """Solve only the current master, with no claim of robust feasibility.

        Preserves CVXPY's ordinary status and return-value behavior. Useful for
        timing or deliberately working with an incomplete relaxation.
        """
        self.solve_report = None
        highs = self._backend(backend, kwargs)
        if highs is not None:
            return float(highs.solve(self.problem, self.x, self._cuts))
        return float(self.problem.solve(**kwargs))

    def _retain_cuts(self, policy: CutPoolPolicy) -> set[ScenarioKey]:
        discard, seen = select_cuts(self._cuts, policy)
        if not discard:
            return seen  # Preserve CVXPY's cached master when nothing changed.
        constraints, cuts = self._without_cuts(discard)
        self.problem = cp.Problem(self.problem.objective, constraints)
        self.constraints = constraints
        self._cuts = cuts
        return seen

    def _without_cuts(self, discard: set[int]) -> tuple[list[Any], dict[int, Scenario]]:
        """Copy the master and reindex surviving cuts without changing it."""
        constraints = []
        cuts = {}
        for index, constraint in enumerate(self.problem.constraints):
            if index in discard:
                continue
            if index in self._cuts:
                cuts[len(constraints)] = self._cuts[index]
            constraints.append(constraint)
        return constraints, cuts

    def _install_cuts(self, pending: list[tuple[Scenario, Any]]) -> None:
        """Publish the new constraints and their positions only after CVXPY accepts them."""
        constraints = self.problem.constraints
        start = len(constraints)
        constraints.extend(cut for _, cut in pending)
        problem = cp.Problem(self.problem.objective, constraints)
        for index, (scenario, _) in enumerate(pending, start=start):
            self._cuts[index] = scenario
        self.problem = problem
        self.constraints = problem.constraints

    def _install_exact(
        self,
        *,
        promote: set[str] | None = None,
        pending: tuple[tuple[Scenario, Any], ...] = (),
        promotion_reason: str | None = None,
    ) -> tuple[str, ...]:
        """Atomically publish authorized rewrites and any other cuts in this round.

        Recovery installs every remaining eligible plan and leaves cuts intact.
        Adaptive promotion replaces only selected rows and their scenario cuts.
        A between-solve promotion can supply its actual reason instead of
        attributing it to a new violation. Both paths use the original
        exact descriptions and compiler restrictions.
        """
        atoms_by_id = {atom.atom_id: atom for atom in self.oracle_atoms}
        plans = [
            (atoms_by_id[desc.certificate.atom_id], desc)
            for desc in self._exact_plans
            if promote is None or desc.certificate.atom_id in promote
        ]
        installed = tuple(atom.atom_id for atom, _ in plans)
        ids = set(installed)
        if promote is not None and (
            ids != promote or not promote.issubset(self._violation_counts)
        ):
            raise ValueError("budget promotion requires an authorized exact rewrite")
        discard = {
            i
            for i, cut in self._cuts.items()
            if promote is not None and cut.atom_id in promote
        }
        constraints, cuts = self._without_cuts(discard)
        variables = dict(self.variables)
        extensions = None
        if (
            promote is not None
            and self._highs is not None
            and self._budget_promotion.incremental_highs
            and self.x.sparse_idx is None
            and all(can_promote_budget(a) for a, _ in plans)
            and all(c.row is not None for c in self._cuts.values())
            and all(c.row is not None for c, _ in pending)
        ):
            extensions = []
        group, budget_group = _emit(
            plans,
            self.x,
            constraints,
            variables,
            batch=self._batch,
            batch_budget=self._batch_budget,
            extensions=extensions,
        )
        for scenario, cut in pending:
            cuts[len(constraints)] = scenario
            constraints.append(cut)
        problem = cp.Problem(self.problem.objective, constraints)
        certificates = []
        decisions = []
        for certificate, decision in zip(
            self.certificates, self.decisions, strict=True
        ):
            if certificate.atom_id in ids:
                if promote is None:
                    reason = (
                        "compiled an exact counterpart to recover an unbounded master; "
                        f"initial decision: {decision.reason}"
                    )
                elif promotion_reason is not None:
                    reason = f"{promotion_reason} (initially {decision.reason})"
                else:
                    count = self._violation_counts[certificate.atom_id] + 1
                    reason = (
                        f"promoted to an exact LP after {count} violations "
                        f"(initially {decision.reason})"
                    )
                certificate = certificate.with_strategy(Strategy.COMPILE, reason)
                decision = replace(decision, strategy=Strategy.COMPILE, reason=reason)
            certificates.append(certificate)
            decisions.append(decision)

        self.problem = problem
        self.constraints = constraints
        self._cuts = cuts
        self.variables = variables
        if group:
            self.spectral_batches += (group,)
        if budget_group:
            self.budget_batches += (budget_group,)
        self.certificates = certificates
        self.decisions = decisions
        self.oracle_atoms = [
            atom for atom in self.oracle_atoms if atom.atom_id not in ids
        ]
        self._exact_plans = tuple(
            d for d in self._exact_plans if d.certificate.atom_id not in ids
        )
        for name in ids:
            self._violation_counts.pop(name, None)
        if extensions:
            self._highs.pending = tuple(extensions)
        return installed

    def _promote_budget(
        self, names: set[str], pending: list[tuple[Scenario, Any]], round_number: int
    ) -> tuple[BudgetPromotion, ...]:
        retired = Counter(cut.atom_id for cut in self._cuts.values())
        events = tuple(
            BudgetPromotion(
                atom.atom_id,
                round_number,
                self._violation_counts[atom.atom_id] + 1,
                retired[atom.atom_id],
            )
            for atom in self.oracle_atoms
            if atom.atom_id in names
        )
        self._install_exact(promote=names, pending=tuple(pending))
        self._promotion_batches += 1
        if self._promotion_batches == self._budget_promotion.max_batches:
            self._violation_counts.clear()
        return events

    def solve(
        self,
        *,
        robust_tolerance: float = 1e-5,
        oracle_tolerance: float | None = None,
        max_rounds: int = 100,
        recover_unbounded: bool = True,
        cut_pool: CutPoolPolicy = CutPoolPolicy(),
        backend: str = "cvxpy",
        **kwargs: Any,
    ) -> float:
        """Solve, add violated oracle cuts, and verify every original atom.

        Returns the objective only after verification. Failure, including an
        unbounded master or exhausted iteration budget, raises RobustSolveError.
        An unbounded master is retried after compiling eligible deferred exact
        atoms, subject to the compiler's label policy and cone-size cap. Set
        recover_unbounded=False to disable this fallback. Each solve attempt,
        including an unbounded attempt, counts toward max_rounds.

        By default all scenario cuts persist. Pass a CutPoolPolicy to limit
        carryover at entry or suppress duplicate scenarios. Only promotion
        can retire cuts during a solve.

        For continuous LPs, backend="persistent_highs" reuses a native
        HiGHS master across rounds and calls. Pass it on each solve.
        When budget promotion is enabled, permanent LPs replace the
        promoted rows' cuts and remain installed on subsequent solves.
        """
        self.solve_report = None
        robust_tolerance = positive_scalar(robust_tolerance, "robust_tolerance")
        max_rounds = positive_integer(max_rounds, "max_rounds")
        if not isinstance(recover_unbounded, bool):
            raise ValueError("recover_unbounded must be a boolean")
        if not isinstance(cut_pool, CutPoolPolicy):
            raise TypeError("cut_pool must be a CutPoolPolicy")
        inner = (
            robust_tolerance * 0.1
            if oracle_tolerance is None
            else positive_scalar(oracle_tolerance, "oracle_tolerance")
        )
        if inner > robust_tolerance:
            raise ValueError("oracle_tolerance must not exceed robust_tolerance")
        if self.x is None or len(self.atoms) != len(self.certificates):
            raise ValueError(
                "verified solve requires the original atoms and decision variable; use ResidualCompiler"
            )
        oracle_ids = {atom.atom_id for atom in self.oracle_atoms}
        duplicates_skipped = 0
        checks: list[ResidualCheck] = []
        objective: float | None = None
        recovered_atoms: tuple[str, ...] = ()
        promotions: tuple[BudgetPromotion, ...] = ()
        decisions: list[PromotionDecision] = []
        history = self._promotion_history
        cut_ids: set[str] = set()
        previous_cuts: list[str] = []
        separation_seconds = 0.0
        rebuilt = False
        cuts_added = 0
        solve_started = perf_counter()
        if history is not None:
            history.begin_solve()
        highs = self._backend(backend, kwargs)
        phases = dict.fromkeys(
            (
                "master_solve_seconds",
                "oracle_seconds",
                "cut_build_seconds",
                "recovery_seconds",
                "promotion_seconds",
                "constraint_check_seconds",
            ),
            0.0,
        )
        solver_core_seconds: float | None = 0.0
        final_verification_seconds = 0.0
        calls = dict.fromkeys((atom.atom_id for atom in self.atoms), 0)
        iterations = dict(calls)
        oracle_times = dict.fromkeys(calls, 0.0)

        @contextmanager
        def measure(phase: str):
            started = perf_counter()
            try:
                yield
            finally:
                phases[phase] += perf_counter() - started

        initial_size = len(self._cuts)
        seen: set[ScenarioKey] = set()
        if cut_pool._needs_selection(initial_size):
            with measure("cut_build_seconds"):
                seen = self._retain_cuts(cut_pool)
        cuts_retained = len(self._cuts)

        def report(status: str, round_number: int) -> SolveReport:
            self.solve_report = SolveReport(
                status,
                master_status,
                objective,
                round_number,
                cuts_added,
                robust_tolerance,
                tuple(checks),
                recovered_atoms,
                cuts_retained=cuts_retained,
                cuts_discarded=initial_size - cuts_retained,
                duplicates_skipped=duplicates_skipped,
                highs=highs.stats if highs is not None else None,
                promotions=promotions,
                promotion_decisions=tuple(decisions),
                timing=SolveTiming(
                    total_seconds=perf_counter() - solve_started,
                    solver_core_seconds=solver_core_seconds,
                    final_verification_seconds=final_verification_seconds,
                    **phases,
                ),
                oracle_stats=tuple(
                    OracleStats(
                        atom_id,
                        calls[atom_id],
                        iterations[atom_id],
                        oracle_times[atom_id],
                    )
                    for atom_id in calls
                ),
                compiled_models=tuple(
                    dict.fromkeys(
                        cert.certified_model
                        for cert in self.certificates
                        if cert.strategy is Strategy.COMPILE
                    )
                ),
            )
            return self.solve_report

        def fail(status: str, message: str, round_number: int) -> NoReturn:
            raise RobustSolveError(message, report(status, round_number))

        def evaluate(atom: RobustAtom, tolerance: float) -> OracleResult:
            started = perf_counter()
            calls[atom.atom_id] += 1
            try:
                result = checked_result(atom.oracle(self.x.value, tolerance=tolerance))
                iterations[atom.atom_id] += result.iterations
                return result
            finally:
                elapsed = perf_counter() - started
                oracle_times[atom.atom_id] += elapsed
                phases["oracle_seconds"] += elapsed

        def evaluate_budget(group: BudgetVerification) -> dict[str, OracleResult]:
            started = perf_counter()
            try:
                return group.evaluate(self.x.value, inner)
            finally:
                elapsed = perf_counter() - started
                phases["oracle_seconds"] += elapsed
                share = elapsed / len(group.atoms)
                for member in group.atoms:
                    calls[member.atom_id] += 1
                    oracle_times[member.atom_id] += share

        def make_cut(atom: RobustAtom, scenario: Scenario) -> tuple[Scenario, Any]:
            if (
                highs is not None
                and can_batch_budget(atom)
                and self.x.sparse_idx is None
            ):
                row, rhs = atom._scenario_row(scenario.point)
                return replace(scenario, row=(row, rhs)), (row @ self.x)[0] <= rhs
            return scenario, atom.scenario_cut(self.x, scenario.point)

        for round_number in range(1, max_rounds + 1):
            checks = []
            objective = None
            master_status = None
            round_oracle_start = phases["oracle_seconds"]
            round_master_start = phases["master_solve_seconds"]
            round_cut_start = phases["cut_build_seconds"]
            try:
                with measure("master_solve_seconds"):
                    if highs is None:
                        value = self.problem.solve(**kwargs)
                    else:
                        value = highs.solve(self.problem, self.x, self._cuts)
                master_status = self.problem.status
            except cp.error.SolverError as exc:
                solver_core_seconds = None
                fail("solver_error", str(exc), round_number)
            core = getattr(self.problem.solver_stats, "solve_time", None)
            if core is None or not np.isfinite(core) or core < 0:
                solver_core_seconds = None
            elif solver_core_seconds is not None:
                solver_core_seconds += float(core)
            if (
                master_status in {cp.UNBOUNDED, cp.UNBOUNDED_INACCURATE}
                and recover_unbounded
                and self._exact_plans
            ):
                if round_number == max_rounds:
                    fail(
                        "iteration_limit",
                        f"max_rounds={max_rounds} leaves no solve attempt for unbounded-master recovery",
                        round_number,
                    )
                try:
                    with measure("recovery_seconds"):
                        recovered = self._install_exact()
                except (TypeError, ValueError, RuntimeError, ArithmeticError) as exc:
                    fail(
                        "recovery_error",
                        f"unbounded-master recovery: {exc}",
                        round_number,
                    )
                if recovered:
                    recovered_atoms += recovered
                    oracle_ids = {atom.atom_id for atom in self.oracle_atoms}
                    previous_cuts = []
                    rebuilt = True
                    continue
            if master_status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                fail(
                    f"master_{master_status}",
                    f"master status {master_status!r}; robust feasibility was not verified. "
                    "For an unbounded master, recovery may be disabled, exhausted, or excluded by "
                    "the label policy or cone-size cap. An incomplete master's unboundedness "
                    "does not establish that the robust problem is unbounded.",
                    round_number,
                )
            if (
                value is None
                or not np.isfinite(value)
                or self.x.value is None
                or not np.all(np.isfinite(self.x.value))
            ):
                fail(
                    "invalid_solution",
                    "master did not return a finite objective and decision value",
                    round_number,
                )
            objective = float(value)
            if history is not None:
                master_seconds = phases["master_solve_seconds"] - round_master_start
                history.observe_master(backend, master_seconds, rebuilt=rebuilt)
                if previous_cuts:
                    history.observe_round(
                        previous_cuts,
                        separation_seconds + master_seconds,
                        master_seconds=master_seconds,
                    )
            new_cuts: list[tuple[Scenario, Any]] = []
            promote: set[str] = set()
            counted: list[str] = []
            candidates: list[tuple[RobustAtom, Scenario]] = []
            violated = False
            batched = {}
            for group in self._budget_groups:
                if all(can_batch_budget(a) for a in group.atoms):
                    try:
                        batched.update(evaluate_budget(group))
                    except (
                        TypeError,
                        ValueError,
                        RuntimeError,
                        ArithmeticError,
                    ) as exc:
                        fail(
                            "oracle_error", f"budget verification: {exc}", round_number
                        )
            for atom in self.atoms:
                try:
                    tolerance = inner
                    result = batched.get(atom.atom_id)
                    if result is None:
                        result = evaluate(atom, tolerance)
                    else:
                        checked_result(result)
                    # Refine an ambiguous oracle result rather than using a
                    # lower bound to declare convergence.
                    for _ in range(3):
                        if not (
                            result.residual <= robust_tolerance < result.upper_bound
                        ):
                            break
                        tolerance *= 0.01
                        result = evaluate(atom, tolerance)
                    checks.append(
                        ResidualCheck(atom.atom_id, result.residual, result.upper_bound)
                    )
                    if result.upper_bound <= robust_tolerance:
                        continue
                    if (
                        atom.atom_id not in oracle_ids
                        or result.residual <= robust_tolerance
                    ):
                        fail(
                            "verification_failed",
                            f"atom {atom.atom_id!r} could not be verified at tolerance {robust_tolerance:g}",
                            round_number,
                        )
                    violated = True
                    with measure("cut_build_seconds"):
                        scenario = Scenario(atom.atom_id, result.point)
                        if cut_pool.deduplicate:
                            key = scenario.key()
                            if key in seen:
                                duplicates_skipped += 1
                                continue
                            seen.add(key)
                        if round_number == max_rounds:
                            continue
                        if atom.atom_id in self._violation_counts and can_batch_budget(
                            atom
                        ):
                            count = self._violation_counts[atom.atom_id] + 1
                            if count >= self._budget_promotion.after_violations:
                                if history is None:
                                    promote.add(atom.atom_id)
                                else:
                                    candidates.append((atom, scenario))
                                continue
                            counted.append(atom.atom_id)
                        new_cuts.append(make_cut(atom, scenario))
                except RobustSolveError:
                    raise
                except (
                    TypeError,
                    ValueError,
                    RuntimeError,
                    ArithmeticError,
                    np.linalg.LinAlgError,
                ) as exc:
                    fail(
                        "oracle_error",
                        f"oracle for {atom.atom_id!r}: {exc}",
                        round_number,
                    )
            if not violated:
                # Check the master constraints too: an inaccurate solver must
                # not certify a point that violates a non-robust base constraint.
                try:
                    with measure("constraint_check_seconds"):
                        violations = [
                            np.asarray(constraint.violation(), dtype=float)
                            for constraint in self.constraints
                        ]
                        valid = all(
                            np.all(np.isfinite(v)) and np.all(v <= robust_tolerance)
                            for v in violations
                        )
                        if highs is not None:
                            valid = valid and highs.bound_violation <= robust_tolerance
                except ValueError:
                    valid = False
                final_verification_seconds = (
                    phases["oracle_seconds"]
                    - round_oracle_start
                    + phases["constraint_check_seconds"]
                )
                if not valid:
                    fail(
                        "verification_failed",
                        "master constraint violation exceeds robust_tolerance",
                        round_number,
                    )
                if history is not None:
                    # Only rows still eligible after any promotions can
                    # generate another cost decision on a later update.
                    cut_ids.intersection_update(self._violation_counts.keys())
                    history.finish_solve(cut_ids, deferred=oracle_ids)
                report("verified", round_number)
                return objective
            if round_number < max_rounds:
                if not new_cuts and not promote and not candidates:
                    fail(
                        "verification_failed",
                        "all violated scenarios already have cuts in the master",
                        round_number,
                    )
                try:
                    if candidates:
                        with measure("promotion_seconds"):
                            decision = history.decide(
                                round_number,
                                {
                                    a.atom_id: a.uncertainty_dimension + 1
                                    for a, _ in candidates
                                },
                                other_cuts=tuple(s.atom_id for s, _ in new_cuts),
                                deferred=oracle_ids,
                            )
                            decisions.append(decision)
                            promote.update(decision.selected_atoms)
                        with measure("cut_build_seconds"):
                            for atom, scenario in candidates:
                                if atom.atom_id not in promote:
                                    new_cuts.append(make_cut(atom, scenario))
                                    counted.append(atom.atom_id)
                    if promote:
                        with measure("promotion_seconds"):
                            promotions += self._promote_budget(
                                promote, new_cuts, round_number
                            )
                        oracle_ids.difference_update(promote)
                    else:
                        with measure("cut_build_seconds"):
                            self._install_cuts(new_cuts)
                except (TypeError, ValueError, RuntimeError, ArithmeticError) as exc:
                    if promote:
                        fail(
                            "promotion_error",
                            f"could not promote budget rows: {exc}",
                            round_number,
                        )
                    fail(
                        "cut_error",
                        f"could not install scenario cuts: {exc}",
                        round_number,
                    )
                cuts_added += len(new_cuts)
                if history is not None:
                    if history.policy.estimate_recurrence:
                        cut_ids.update(counted)
                    # Credit only cut-only rounds. Exclude rebuilds, retention
                    # and the terminal verification required under every plan.
                    rebuilt = bool(promote)
                    if rebuilt and history.policy.estimate_master_solves:
                        history.observe_mixed([s.atom_id for s, _ in new_cuts])
                    previous_cuts = [] if rebuilt else [s.atom_id for s, _ in new_cuts]
                    separation_seconds = (
                        phases["oracle_seconds"]
                        - round_oracle_start
                        + phases["cut_build_seconds"]
                        - round_cut_start
                    )
                # Count only committed cuts. A pruned cut remains evidence of
                # a violation, while a duplicate suppressed above does not.
                if self._violation_counts:
                    for atom_id in counted:
                        self._violation_counts[atom_id] += 1
        fail(
            "iteration_limit",
            f"robust solve reached max_rounds={max_rounds} without verification",
            max_rounds,
        )


StrategySelector = Callable[[AtomDescription, StrategyContext], StrategyDecision]


class ResidualCompiler:
    """Plan robust atoms before emitting selected CVXPY constraints."""

    def __init__(
        self,
        *,
        acceptable_labels: Iterable[CertificateLabel | str] | None = None,
        acceptable_models: Iterable[str] = ("original",),
        max_cone_score: float | None = None,
        strategy_selector: StrategySelector | LPStrategySelector | None = None,
        expected_resolves: int = 1,
        batch_spectral: bool = True,
        batch_budget: bool = True,
        budget_promotion: BudgetPromotionPolicy | None = None,
    ) -> None:
        if acceptable_labels is None:
            acceptable_labels = (
                CertificateLabel.EXACT,
                CertificateLabel.UPPER_ENVELOPE,
            )
        self.acceptable_labels = frozenset(
            CertificateLabel(label) for label in acceptable_labels
        )
        if isinstance(acceptable_models, str):
            raise TypeError("acceptable_models must be a collection of model names")
        self.acceptable_models = frozenset(
            model_name(name) for name in acceptable_models
        )
        self.max_cone_score = (
            None
            if max_cone_score is None
            else nonnegative_scalar(max_cone_score, "max_cone_score")
        )
        self.strategy_selector = strategy_selector
        if not isinstance(batch_spectral, bool):
            raise ValueError("batch_spectral must be a boolean")
        self.batch_spectral = batch_spectral
        if not isinstance(batch_budget, bool):
            raise ValueError("batch_budget must be a boolean")
        self.batch_budget = batch_budget
        if budget_promotion is not None and not isinstance(
            budget_promotion, BudgetPromotionPolicy
        ):
            raise TypeError("budget_promotion must be a BudgetPromotionPolicy or None")
        self.budget_promotion = budget_promotion
        self.expected_resolves = positive_integer(
            expected_resolves, "expected_resolves"
        )

    def _exclusion(
        self, description: AtomDescription, *, recovery: bool = False
    ) -> str | None:
        return compilation_exclusion(
            label=description.certificate.label,
            certified_model=description.certificate.certified_model,
            cost=description.cost,
            acceptable_labels=self.acceptable_labels,
            acceptable_models=self.acceptable_models,
            max_cone_score=self.max_cone_score,
            recovery=recovery,
        )

    def _choose(
        self, description: AtomDescription, context: StrategyContext
    ) -> StrategyDecision:
        if (
            self.strategy_selector is not None
            and not isinstance(self.strategy_selector, LPStrategySelector)
            and self._exclusion(description) is None
        ):
            decision = self.strategy_selector(description, context)
            if not isinstance(decision, StrategyDecision) or not isinstance(
                decision.strategy, Strategy
            ):
                raise TypeError("strategy_selector must return a StrategyDecision")
            return decision
        return choose_strategy(
            label=description.certificate.label,
            certified_model=description.certificate.certified_model,
            cost=description.cost,
            oracle_cost=description.oracle_cost,
            acceptable_labels=self.acceptable_labels,
            acceptable_models=self.acceptable_models,
            max_cone_score=self.max_cone_score,
        )

    def _prepare(
        self, x: cp.Variable, atoms: Iterable[RobustAtom]
    ) -> tuple[list[RobustAtom], list[AtomDescription]]:
        if not isinstance(x, cp.Variable) or x.ndim != 1 or not x.is_real():
            raise ValueError("x must be a real one-dimensional CVXPY Variable")
        atom_list = list(atoms)
        seen: set[str] = set()
        descriptions = []
        for atom in atom_list:
            for method in (
                "validate_x",
                "describe",
                "compile",
                "oracle",
                "scenario_cut",
            ):
                if not callable(getattr(atom, method, None)):
                    raise TypeError(f"atom must implement {method}()")
            atom.validate_x(x)
            if atom.atom_id in seen:
                raise ValueError(f"duplicate atom_id {atom.atom_id!r}")
            seen.add(atom.atom_id)
            description = atom.describe()
            if not isinstance(description, AtomDescription):
                raise TypeError("describe() must return an AtomDescription")
            if not isinstance(description.certificate, ResidualCertificate):
                raise TypeError("atom description must contain a ResidualCertificate")
            if description.certificate.atom_id != atom.atom_id:
                raise ValueError("certificate atom_id must match its atom")
            descriptions.append(description)
        if self.batch_spectral:
            candidates = [i for i, atom in enumerate(atom_list) if _can_group(atom)]
            if len(candidates) > 1:
                for i in candidates:
                    if descriptions[i].certificate.template != _SOCP_TEMPLATE:
                        descriptions[i] = atom_list[i]._describe_quadratic(grouped=True)
        return atom_list, descriptions

    def _context(
        self,
        atoms: list[RobustAtom],
        descriptions: list[AtomDescription],
        solver: str | None,
        robust_tolerance: float,
        dimension: int,
        *,
        screened: bool = False,
    ) -> StrategyContext:
        return StrategyContext(
            len(descriptions),
            None,
            self.expected_resolves,
            solver,
            robust_tolerance,
            dimension,
            batch_spectral=self.batch_spectral,
            screened=screened,
            spectral_dimensions=tuple(
                d.oracle_cost.dimension
                for atom, d in zip(atoms, descriptions, strict=True)
                if _can_group(atom)
                and d.certificate.template == _SOCP_TEMPLATE
                and d.oracle_cost is not None
                and self._exclusion(d) is None
            ),
        )

    def _assemble(
        self,
        *,
        objective: cp.Expression,
        x: cp.Variable,
        atoms: list[RobustAtom],
        descriptions: list[AtomDescription],
        base_constraints: list[Any],
        minimize: bool,
        decisions: list[StrategyDecision],
        budget_groups: tuple[BudgetVerification, ...],
        screened_atoms: list[ScreenedAtom] | None = None,
        screening_status: str | None = None,
        lp_selection: LPSelection | None = None,
    ) -> CompiledModel:
        constraints = list(base_constraints)
        variables = {x.name(): x}
        certificates = []
        oracle_atoms = []
        exact_plans = []
        counts = {}
        plans = []
        promotion = self.budget_promotion
        if lp_selection is not None and lp_selection.plan == "adaptive":
            promotion = promotion or BudgetPromotionPolicy()
        for i, (atom, description, decision) in enumerate(
            zip(atoms, descriptions, decisions, strict=True)
        ):
            adaptive = (
                promotion is not None
                and can_promote_budget(atom)
                and description.certificate.output == "LP"
                and self._exclusion(description, recovery=True) is None
            )
            # Preserve nominal screening and explicit strategy choices.
            if (
                adaptive
                and screening_status is None
                and (
                    self.strategy_selector is None
                    or (lp_selection is not None and lp_selection.plan == "default")
                )
                and decision.strategy is Strategy.COMPILE
            ):
                decision = replace(
                    decision,
                    strategy=Strategy.ORACLE,
                    reason="start with cuts for adaptive budget promotion",
                )
                decisions[i] = decision
            if decision.strategy is Strategy.COMPILE:
                plans.append((atom, description))
            else:
                oracle_atoms.append(atom)
                if self._exclusion(description, recovery=True) is None:
                    exact_plans.append(description)
                    if adaptive:
                        counts[atom.atom_id] = 0
            certificates.append(
                description.certificate.with_strategy(
                    decision.strategy, decision.reason
                )
            )
        group, budget_group = _emit(
            plans,
            x,
            constraints,
            variables,
            batch=self.batch_spectral,
            batch_budget=self.batch_budget,
        )
        sense = cp.Minimize(objective) if minimize else cp.Maximize(objective)
        problem = cp.Problem(sense, constraints)
        if not any(variable is x for variable in problem.variables()):
            # A constant objective or a master over unrelated variables leaves
            # x.value untouched. Include x and its domain without bounding it.
            constraints.append(0 * x[0] == 0)
            problem = cp.Problem(sense, constraints)
        return CompiledModel(
            problem,
            problem.constraints,
            certificates,
            decisions,
            variables,
            oracle_atoms,
            screened_atoms or [],
            tuple(atoms),
            x,
            screening_status=screening_status,
            lp_selection=lp_selection,
            _exact_plans=tuple(exact_plans),
            _batch=self.batch_spectral,
            spectral_batches=(group,) if group else (),
            budget_batches=(budget_group,) if budget_group else (),
            _batch_budget=self.batch_budget,
            _budget_groups=budget_groups,
            _budget_promotion=promotion,
            _promotion_history=(
                PromotionHistory(promotion, self.expected_resolves)
                if counts and isinstance(promotion, CostAwarePromotionPolicy)
                else None
            ),
            _violation_counts=counts,
        )

    def compile_problem(
        self,
        *,
        objective: cp.Expression,
        x: cp.Variable,
        atoms: Iterable[RobustAtom],
        base_constraints: Iterable[Any] = (),
        minimize: bool = True,
        active_tolerance: float = 1e-4,
        robust_tolerance: float = 1e-5,
        solver: str | None = None,
        solve_kwargs: dict[str, Any] | None = None,
    ) -> CompiledModel:
        """Plan without a nominal solve unless LPStrategySelector requests one.

        Solver options and active_tolerance apply only to a nominal screen.
        Pass the desired backend, solver options and tolerance again at solve time.
        """
        return self._compile(
            objective=objective,
            x=x,
            atoms=atoms,
            base_constraints=base_constraints,
            minimize=minimize,
            screened=False,
            active_tolerance=active_tolerance,
            robust_tolerance=robust_tolerance,
            solver=solver,
            solve_kwargs=solve_kwargs,
        )

    def compile_screened_problem(
        self,
        *,
        objective: cp.Expression,
        x: cp.Variable,
        atoms: Iterable[RobustAtom],
        base_constraints: Iterable[Any] = (),
        minimize: bool = True,
        active_tolerance: float = 1e-4,
        robust_tolerance: float = 1e-5,
        solver: str | None = None,
        solve_kwargs: dict[str, Any] | None = None,
    ) -> CompiledModel:
        """Plan without activity if the nominal problem is unbounded or omits x."""
        return self._compile(
            objective=objective,
            x=x,
            atoms=atoms,
            base_constraints=base_constraints,
            minimize=minimize,
            screened=True,
            active_tolerance=active_tolerance,
            robust_tolerance=robust_tolerance,
            solver=solver,
            solve_kwargs=solve_kwargs,
        )

    @staticmethod
    def _screen(
        nominal: cp.Problem,
        x: cp.Variable,
        atom_list: list[RobustAtom],
        budget_groups: tuple[BudgetVerification, ...],
        solver: str | None,
        solve_kwargs: dict[str, Any] | None,
        robust_tolerance: float,
    ) -> tuple[list[float] | None, float, float]:
        nominal_started = perf_counter()
        nominal.solve(solver=solver, **(solve_kwargs or {}))
        nominal_seconds = perf_counter() - nominal_started
        if nominal.status in {cp.UNBOUNDED, cp.UNBOUNDED_INACCURATE} or (
            nominal.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
            and not any(variable is x for variable in nominal.variables())
        ):
            return None, nominal_seconds, 0.0
        if (
            nominal.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
            or x.value is None
            or not np.all(np.isfinite(x.value))
        ):
            raise RuntimeError(
                f"nominal screen did not produce a finite optimal decision; status was {nominal.status!r}"
            )
        screening_started = perf_counter()
        tolerance = robust_tolerance * 0.1
        batched = {}
        for group in budget_groups:
            batched.update(group.evaluate(x.value, tolerance))
        residuals = [
            checked_result(
                batched[atom.atom_id]
                if atom.atom_id in batched
                else atom.oracle(x.value, tolerance=tolerance)
            ).upper_bound
            for atom in atom_list
        ]
        screening_seconds = perf_counter() - screening_started
        return residuals, nominal_seconds, screening_seconds

    def _compile(
        self,
        *,
        objective: cp.Expression,
        x: cp.Variable,
        atoms: Iterable[RobustAtom],
        base_constraints: Iterable[Any],
        minimize: bool,
        screened: bool,
        active_tolerance: float,
        robust_tolerance: float,
        solver: str | None,
        solve_kwargs: dict[str, Any] | None,
    ) -> CompiledModel:
        started = perf_counter()
        active_tolerance = nonnegative_scalar(active_tolerance, "active_tolerance")
        robust_tolerance = positive_scalar(robust_tolerance, "robust_tolerance")
        atom_list, descriptions = self._prepare(x, atoms)
        budget_groups = verification_groups(atom_list) if self.batch_budget else ()
        base = list(base_constraints)
        selector = self.strategy_selector
        selection = None
        widths = []
        if screened or isinstance(selector, LPStrategySelector):
            sense = cp.Minimize(objective) if minimize else cp.Maximize(objective)
            nominal = cp.Problem(sense, base)
        if isinstance(selector, LPStrategySelector):
            # One threshold plus one slack per uncertain coordinate. Never
            # include blocked rows in either the plan or the promotion pool.
            widths = [
                a.uncertainty_dimension + 1
                if can_promote_budget(a) and self._exclusion(d, recovery=True) is None
                else 0
                for a, d in zip(atom_list, descriptions, strict=True)
            ]
            selection = selector._initial(
                nominal=nominal,
                x=x,
                solver=solver,
                expected_resolves=self.expected_resolves,
                batch_budget=self.batch_budget,
                built_in=all(map(can_batch_budget, atom_list)),
                widths=widths,
                screened=screened,
            )
            screened = screened or selection.plan == "screened"
        context = self._context(
            atom_list, descriptions, solver, robust_tolerance, x.size, screened=screened
        )
        residuals = active = status = None
        nominal_seconds = screening_seconds = 0.0
        if screened:
            residuals, nominal_seconds, screening_seconds = self._screen(
                nominal,
                x,
                atom_list,
                budget_groups,
                solver,
                solve_kwargs,
                robust_tolerance,
            )
            status = nominal.status
            if residuals is not None:
                active = [r >= -active_tolerance for r in residuals]
                context = replace(
                    context,
                    screened_active_fraction=sum(active) / len(active)
                    if active
                    else 0.0,
                )
            if selection is not None and selection.plan == "screened":
                selection = selector._after_screen(
                    selection,
                    widths,
                    active,
                    promotion_enabled=self.budget_promotion is not None,
                )

        decisions = []
        records = []
        for i, (atom, description) in enumerate(
            zip(atom_list, descriptions, strict=True)
        ):
            if active is not None and not active[i]:
                decision = StrategyDecision(
                    Strategy.ORACLE,
                    f"screened inactive at nominal residual {residuals[i]:.2e} below active tolerance {active_tolerance:.2e}",
                    description.cost.cone_score,
                    description.oracle_cost.score if description.oracle_cost else None,
                )
            elif selection is not None and selection.plan != "default" and widths[i]:
                decision = selection._decision(description, widths[i])
            else:
                decision = self._choose(description, context)
            if screened and residuals is None:
                decision = replace(
                    decision,
                    reason=f"nominal screen {status}; no activity estimate; {decision.reason}",
                )
            decisions.append(decision)
            if active is not None:
                records.append(
                    ScreenedAtom(
                        atom.atom_id,
                        residuals[i],
                        active[i],
                        residuals[i] > robust_tolerance,
                        decision.strategy is Strategy.COMPILE,
                    )
                )
        model = self._assemble(
            objective=objective,
            x=x,
            atoms=atom_list,
            descriptions=descriptions,
            base_constraints=base,
            minimize=minimize,
            decisions=decisions,
            budget_groups=budget_groups,
            screened_atoms=records,
            screening_status=status,
            lp_selection=selection,
        )
        model.compilation_timing = CompilationTiming(
            perf_counter() - started, nominal_seconds, screening_seconds
        )
        return model
