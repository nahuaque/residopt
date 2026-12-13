"""Sparse LP assembly and reusable verification for built-in budget rows."""

from __future__ import annotations

from collections import defaultdict

import cvxpy as cp
import numpy as np
from scipy import sparse

from ._budget import budget_points
from .atoms import BudgetedLinearAtom, BudgetSupportAtom, RobustAtom, _affine
from .oracles import OracleResult

type BudgetAtom = BudgetedLinearAtom | BudgetSupportAtom


def can_batch_budget(atom: RobustAtom) -> bool:
    # Custom implementations own their rewrite and oracle contracts.
    return type(atom) in (BudgetedLinearAtom, BudgetSupportAtom) and not (
        vars(atom).keys() & {"describe", "compile", "oracle", "scenario_cut"}
    )


def can_promote_budget(atom: RobustAtom) -> bool:
    """Only built-in rows with actual uncertainty need adaptive enforcement."""
    if not can_batch_budget(atom):
        return False
    if isinstance(atom, BudgetedLinearAtom):
        return atom.uncertainty_dimension > 0 and atom.budget > 0
    return atom.Gamma > 0


def budget_batch(
    atoms: list[BudgetAtom], x: cp.Variable
) -> tuple[list[cp.Constraint], dict[str, cp.Expression]]:
    """One block of dual inequalities and one independent limit per row."""
    limits, rhs, slopes, offsets, budgets, sizes = [], [], [], [], [], []
    for atom in atoms:
        d = atom.uncertainty_dimension
        if isinstance(atom, BudgetedLinearAtom):
            limits.append(-atom.nominal.matrix())
            rhs.append(atom.rhs)
            if not d or not atom.budget:
                sizes.append(0)
                continue
            slopes.append(atom.deviations.exposure_matrix())
            offsets.append(np.zeros(d))
            budgets.append(min(atom.budget, d))
        else:
            limits.append(sparse.csr_matrix(atom.g))
            rhs.append(atom.h)
            slopes.append(sparse.csr_matrix(atom.S))
            offsets.append(atom.s0)
            budgets.append(atom.Gamma)
        sizes.append(d)

    limit = sparse.vstack(limits, format="csr") @ x + np.array(rhs)
    if not budgets:
        return [limit >= 0], {}
    # Each slack belongs to exactly one row. Skip deterministic rows when
    # mapping that row's multiplier to its slacks and its right hand side.
    n = sum(sizes)
    sums = sparse.csr_matrix(
        (np.ones(n), np.arange(n), np.cumsum([0, *sizes])), shape=(len(atoms), n)
    )
    active = np.flatnonzero(sizes)
    scatter = sparse.csr_matrix(
        (np.ones(len(active)), (active, np.arange(len(active)))),
        shape=(len(atoms), len(active)),
    )
    # Packing the variables themselves avoids canonicalizing a separate
    # nonnegativity domain per atom. Named views still expose the row values.
    beta = cp.Variable(len(active), nonneg=True)
    p = cp.Variable(n, nonneg=True)
    auxiliary = {}
    for j, i in enumerate(active):
        name = atoms[i].atom_id
        auxiliary[f"{name}_beta"] = beta[j]
        auxiliary[f"{name}_p"] = p[sums.indptr[i] : sums.indptr[i + 1]]
    exposures = sparse.vstack(slopes, format="csr") @ x + np.concatenate(offsets)
    return [
        sums.T @ (scatter @ beta) + p >= exposures,
        scatter @ cp.multiply(budgets, beta) + sums @ p <= limit,
    ], auxiliary


class BudgetVerification:
    """Prepare equal-width groups once, independently of the emission plan."""

    def __init__(self, atoms: list[BudgetAtom], whole: int):
        self.atoms = tuple(atoms)
        self.whole = whole
        if isinstance(atoms[0], BudgetedLinearAtom):
            self.budgets = np.array([a.budget for a in atoms])
            self.columns = np.stack([a.deviations.indices for a in atoms])
            self.coefficients = np.stack([a.deviations.data for a in atoms])
            # A zero budget is deterministic even for extreme coefficients.
            self.coefficients[self.budgets == 0] = 0
        else:
            self.budgets = np.array([a.Gamma for a in atoms])
            self.columns = None
            self.coefficients = np.vstack([a.S for a in atoms])
            self.offsets = np.concatenate([a.s0 for a in atoms])

    def evaluate(self, x: np.ndarray, tolerance: float) -> dict[str, OracleResult]:
        if self.columns is None:
            slopes = _affine(self.coefficients, x, self.offsets).reshape(
                len(self.atoms), -1
            )
        else:
            with np.errstate(over="raise", invalid="raise", under="raise"):
                slopes = self.coefficients * x[self.columns]
        points = budget_points(slopes, self.budgets, self.whole)
        supports = np.einsum("ij,ij->i", slopes, points)
        # Keep the same compensated nominal dot product and rounding guard
        # as individual verification. Each cut needs its own immutable point.
        results = {}
        for atom, point, value in zip(self.atoms, points, supports, strict=True):
            try:
                results[atom.atom_id] = atom._support_result(
                    x, point, float(value), float(value), tolerance
                )
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                raise RuntimeError(f"atom {atom.atom_id!r}: {exc}") from exc
        return results


def verification_groups(atoms: list[RobustAtom]) -> tuple[BudgetVerification, ...]:
    groups = defaultdict(list)
    for atom in atoms:
        if can_batch_budget(atom):
            budget = atom.budget if isinstance(atom, BudgetedLinearAtom) else atom.Gamma
            d = atom.uncertainty_dimension
            groups[type(atom), d, min(int(budget), d)].append(atom)
    return tuple(
        BudgetVerification(rows, whole)
        for (_, _, whole), rows in groups.items()
        if len(rows) > 1
    )
