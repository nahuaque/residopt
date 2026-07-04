"""Residual compiler for CVXPY master problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import cvxpy as cp

from .certificates import CertificateLabel, ResidualCertificate, Strategy
from .cost import StrategyDecision, choose_strategy


@dataclass
class CompiledModel:
    """A compiled CVXPY problem plus certificate audit trail."""

    problem: cp.Problem
    constraints: list[Any]
    certificates: list[ResidualCertificate]
    decisions: list[StrategyDecision]
    variables: dict[str, cp.Variable]
    oracle_atoms: list[Any]

    @property
    def is_fully_compiled(self) -> bool:
        return not self.oracle_atoms

    @property
    def exact_certificates(self) -> bool:
        return all(certificate.is_exact for certificate in self.certificates)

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
                certificates.append(compiled.certificate.with_strategy(Strategy.COMPILE, decision.reason))
            else:
                oracle_atoms.append(atom)
                certificates.append(compiled.certificate.with_strategy(Strategy.ORACLE, decision.reason))

        sense = cp.Minimize(objective) if minimize else cp.Maximize(objective)
        problem = cp.Problem(sense, constraints)
        return CompiledModel(problem, constraints, certificates, decisions, variables, oracle_atoms)
