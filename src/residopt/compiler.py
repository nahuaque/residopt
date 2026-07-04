"""Residual compiler for CVXPY master problems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import cvxpy as cp

from .certificates import CertificateLabel, ResidualCertificate, Strategy
from .cost import StrategyDecision, choose_strategy


@dataclass(frozen=True)
class ScreenedAtom:
    """Nominal-screen diagnostic for one robust atom."""

    atom_id: str
    residual: float
    active: bool
    violated: bool
    selected_for_compilation: bool


@dataclass
class CompiledModel:
    """A compiled CVXPY problem plus certificate audit trail."""

    problem: cp.Problem
    constraints: list[Any]
    certificates: list[ResidualCertificate]
    decisions: list[StrategyDecision]
    variables: dict[str, cp.Variable]
    oracle_atoms: list[Any]
    screened_atoms: list[ScreenedAtom] = field(default_factory=list)

    @property
    def is_fully_compiled(self) -> bool:
        return not self.oracle_atoms

    @property
    def exact_certificates(self) -> bool:
        return all(certificate.is_exact for certificate in self.certificates)

    @property
    def screened_active_count(self) -> int:
        return sum(screened.active for screened in self.screened_atoms)

    @property
    def screened_violated_count(self) -> int:
        return sum(screened.violated for screened in self.screened_atoms)

    def solve(self, **kwargs: Any) -> float:
        return float(self.problem.solve(**kwargs))


class ResidualCompiler:
    """Compile robust atom templates into a CVXPY master problem."""

    def __init__(
        self,
        *,
        acceptable_labels: Iterable[CertificateLabel] | None = None,
        max_cone_score: float | None = None,
    ) -> None:
        if acceptable_labels is None:
            acceptable_labels = (
                CertificateLabel.EXACT,
                CertificateLabel.UPPER_ENVELOPE,
                CertificateLabel.RELAXATION,
            )
        self.acceptable_labels = frozenset(acceptable_labels)
        self.max_cone_score = max_cone_score

    def compile_problem(
        self,
        *,
        objective: cp.Expression,
        x: cp.Variable,
        atoms: Iterable[Any],
        base_constraints: Iterable[Any] = (),
        minimize: bool = True,
    ) -> CompiledModel:
        constraints = list(base_constraints)
        certificates: list[ResidualCertificate] = []
        decisions: list[StrategyDecision] = []
        variables: dict[str, cp.Variable] = {x.name(): x}
        oracle_atoms: list[Any] = []

        for atom in atoms:
            compiled = atom.compile(x)
            decision = choose_strategy(
                label=compiled.certificate.label,
                cost=compiled.cost,
                oracle_cost=compiled.oracle_cost,
                acceptable_labels=self.acceptable_labels,
                max_cone_score=self.max_cone_score,
            )
            decisions.append(decision)
            if decision.strategy is Strategy.COMPILE:
                constraints.extend(compiled.constraints)
                variables.update(compiled.variables)
                certificates.append(
                    compiled.certificate.with_strategy(
                        Strategy.COMPILE, decision.reason
                    )
                )
            else:
                oracle_atoms.append(atom)
                certificates.append(
                    compiled.certificate.with_strategy(Strategy.ORACLE, decision.reason)
                )

        sense = cp.Minimize(objective) if minimize else cp.Maximize(objective)
        problem = cp.Problem(sense, constraints)
        return CompiledModel(
            problem, constraints, certificates, decisions, variables, oracle_atoms
        )

    def compile_screened_problem(
        self,
        *,
        objective: cp.Expression,
        x: cp.Variable,
        atoms: Iterable[Any],
        base_constraints: Iterable[Any] = (),
        minimize: bool = True,
        active_tolerance: float = 1e-4,
        robust_tolerance: float = 1e-5,
        solver: str | None = None,
        solve_kwargs: dict[str, Any] | None = None,
    ) -> CompiledModel:
        """Nominal-screen atoms, then compile only active atoms selected by cost.

        The returned model is intentionally a hybrid master: compiled atoms are
        emitted as deterministic conic constraints, while inactive or expensive
        atoms are returned in ``oracle_atoms`` with oracle certificates.
        """

        atom_list = list(atoms)
        base_constraints_list = list(base_constraints)
        nominal_sense = cp.Minimize(objective) if minimize else cp.Maximize(objective)
        nominal_problem = cp.Problem(nominal_sense, base_constraints_list)
        nominal_problem.solve(solver=solver, **(solve_kwargs or {}))
        if x.value is None:
            raise RuntimeError(
                "nominal screen did not produce a decision value for x; "
                f"status was {nominal_problem.status!r}"
            )

        constraints = list(base_constraints_list)
        certificates: list[ResidualCertificate] = []
        decisions: list[StrategyDecision] = []
        variables: dict[str, cp.Variable] = {x.name(): x}
        oracle_atoms: list[Any] = []
        screened_atoms: list[ScreenedAtom] = []
        x_value = x.value

        for atom in atom_list:
            if not hasattr(atom, "residual_value"):
                raise TypeError(
                    f"atom {atom!r} cannot be screened because it has no residual_value method"
                )
            compiled = atom.compile(x)
            residual = float(atom.residual_value(x_value))
            active = residual >= -active_tolerance
            violated = residual > robust_tolerance
            if active:
                decision = choose_strategy(
                    label=compiled.certificate.label,
                    cost=compiled.cost,
                    oracle_cost=compiled.oracle_cost,
                    acceptable_labels=self.acceptable_labels,
                    max_cone_score=self.max_cone_score,
                )
            else:
                oracle_score = (
                    compiled.oracle_cost.score
                    if compiled.oracle_cost is not None
                    else None
                )
                decision = StrategyDecision(
                    Strategy.ORACLE,
                    (
                        f"screened inactive at nominal residual {residual:.2e} "
                        f"below active tolerance {active_tolerance:.2e}"
                    ),
                    compiled.cost.cone_score,
                    oracle_score,
                )

            selected = decision.strategy is Strategy.COMPILE
            screened_atoms.append(
                ScreenedAtom(
                    atom_id=compiled.certificate.atom_id,
                    residual=residual,
                    active=active,
                    violated=violated,
                    selected_for_compilation=selected,
                )
            )
            decisions.append(decision)
            if selected:
                constraints.extend(compiled.constraints)
                variables.update(compiled.variables)
                certificates.append(
                    compiled.certificate.with_strategy(
                        Strategy.COMPILE, decision.reason
                    )
                )
            else:
                oracle_atoms.append(atom)
                certificates.append(
                    compiled.certificate.with_strategy(Strategy.ORACLE, decision.reason)
                )

        sense = cp.Minimize(objective) if minimize else cp.Maximize(objective)
        problem = cp.Problem(sense, constraints)
        return CompiledModel(
            problem,
            constraints,
            certificates,
            decisions,
            variables,
            oracle_atoms,
            screened_atoms,
        )
