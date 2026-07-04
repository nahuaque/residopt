"""Robust atom templates from the residual compilation paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np

from .certificates import CertificateLabel, ResidualCertificate
from .cost import CostEstimate, OracleCostEstimate


@dataclass
class CompiledAtom:
    """Cone constraints, auxiliary variables, and certificate for one atom."""

    constraints: list[Any]
    variables: dict[str, cp.Variable]
    certificate: ResidualCertificate
    cost: CostEstimate
    oracle_cost: OracleCostEstimate | None


def _as_matrix(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a matrix")
    return array


def _as_vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a vector")
    return array


def _check_square(matrix: np.ndarray, name: str) -> None:
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square")


def _check_nonsingular(matrix: np.ndarray, name: str) -> None:
    if np.linalg.matrix_rank(matrix) != matrix.shape[0]:
        raise ValueError(f"{name} must be nonsingular")


def _affine_vector(matrix: np.ndarray, variable: cp.Expression, offset: np.ndarray) -> cp.Expression:
    return matrix @ variable + offset


def _affine_scalar(coefficients: np.ndarray, variable: cp.Expression, offset: float) -> cp.Expression:
    return coefficients @ variable + float(offset)


@dataclass
class EllipsoidSupportAtom:
    """Compile sup_{||C b|| <= rho} <S x + s0, b> <= g.T x + h."""

    atom_id: str
    C: Any
    rho: float
    S: Any
    s0: Any
    g: Any
    h: float
    oracle_calls_estimate: int = 10
    oracle_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        self.C = _as_matrix(self.C, "C")
        _check_square(self.C, "C")
        _check_nonsingular(self.C, "C")
        self.S = _as_matrix(self.S, "S")
        self.s0 = _as_vector(self.s0, "s0")
        self.g = _as_vector(self.g, "g")
        if self.rho <= 0:
            raise ValueError("rho must be positive")
        d = self.C.shape[0]
        if self.S.shape[0] != d or self.s0.shape[0] != d:
            raise ValueError("S, s0, and C dimensions are inconsistent")
        if self.S.shape[1] != self.g.shape[0]:
            raise ValueError("S and g must have the same decision dimension")

    @property
    def uncertainty_dimension(self) -> int:
        return int(self.C.shape[0])

    def compile(self, x: cp.Expression) -> CompiledAtom:
        d = self.uncertainty_dimension
        q = cp.Variable(d, name=f"{self.atom_id}_q")
        s_expr = _affine_vector(self.S, x, self.s0)
        gamma_expr = _affine_scalar(self.g, x, self.h)
        constraints = [
            self.C.T @ q == s_expr,
            self.rho * cp.norm(q, 2) <= gamma_expr,
        ]
        cost = CostEstimate(linear_equalities=d, soc_cones=(d + 1,))
        certificate = ResidualCertificate(
            atom_id=self.atom_id,
            label=CertificateLabel.EXACT,
            template="ellipsoid_support_socp",
            output="SOCP",
            exactness_obligation="C nonsingular, rho > 0, affine s(x) and gamma(x)",
            metadata={
                "uncertainty_dimension": d,
                "rho": self.rho,
                "cost": cost.describe(),
            },
        )
        oracle_cost = OracleCostEstimate(
            dimension=d,
            calls_estimate=self.oracle_calls_estimate,
            tolerance=self.oracle_tolerance,
        )
        return CompiledAtom(constraints, {q.name(): q}, certificate, cost, oracle_cost)

    def residual_value(self, x_value: Any) -> float:
        x_array = _as_vector(x_value, "x_value")
        s_value = self.S @ x_array + self.s0
        gamma_value = float(self.g @ x_array + self.h)
        q_value = np.linalg.solve(self.C.T, s_value)
        return float(self.rho * np.linalg.norm(q_value, 2) - gamma_value)

    def worst_case_point(self, x_value: Any) -> np.ndarray:
        x_array = _as_vector(x_value, "x_value")
        s_value = self.S @ x_array + self.s0
        q_value = np.linalg.solve(self.C.T, s_value)
        q_norm = np.linalg.norm(q_value, 2)
        if q_norm == 0:
            return np.zeros(self.uncertainty_dimension)
        y_value = self.rho * q_value / q_norm
        return np.linalg.solve(self.C, y_value)


@dataclass
class BudgetSupportAtom:
    """Compile sup_{0 <= u <= 1, 1.T u <= Gamma} <S x + s0, u> <= g.T x + h."""

    atom_id: str
    Gamma: float
    S: Any
    s0: Any
    g: Any
    h: float
    oracle_calls_estimate: int = 10
    oracle_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        self.S = _as_matrix(self.S, "S")
        self.s0 = _as_vector(self.s0, "s0")
        self.g = _as_vector(self.g, "g")
        if self.Gamma < 0:
            raise ValueError("Gamma must be nonnegative")
        d = self.s0.shape[0]
        if self.S.shape[0] != d:
            raise ValueError("S and s0 dimensions are inconsistent")
        if self.S.shape[1] != self.g.shape[0]:
            raise ValueError("S and g must have the same decision dimension")

    @property
    def uncertainty_dimension(self) -> int:
        return int(self.s0.shape[0])

    def compile(self, x: cp.Expression) -> CompiledAtom:
        d = self.uncertainty_dimension
        beta = cp.Variable(nonneg=True, name=f"{self.atom_id}_beta")
        p = cp.Variable(d, nonneg=True, name=f"{self.atom_id}_p")
        s_expr = _affine_vector(self.S, x, self.s0)
        gamma_expr = _affine_scalar(self.g, x, self.h)
        constraints = [
            beta + p >= s_expr,
            self.Gamma * beta + cp.sum(p) <= gamma_expr,
        ]
        cost = CostEstimate(linear_inequalities=2 * d + 1)
        certificate = ResidualCertificate(
            atom_id=self.atom_id,
            label=CertificateLabel.EXACT,
            template="budget_support_lp",
            output="LP",
            exactness_obligation="LP strong duality for 0 <= u <= 1, 1.T u <= Gamma",
            metadata={
                "uncertainty_dimension": d,
                "Gamma": self.Gamma,
                "cost": cost.describe(),
            },
        )
        oracle_cost = OracleCostEstimate(
            dimension=d,
            calls_estimate=self.oracle_calls_estimate,
            tolerance=self.oracle_tolerance,
        )
        return CompiledAtom(constraints, {beta.name(): beta, p.name(): p}, certificate, cost, oracle_cost)

    def residual_value(self, x_value: Any) -> float:
        x_array = _as_vector(x_value, "x_value")
        s_value = self.S @ x_array + self.s0
        gamma_value = float(self.g @ x_array + self.h)
        remaining = float(self.Gamma)
        support = 0.0
        for slope in sorted((v for v in s_value if v > 0), reverse=True):
            if remaining <= 0:
                break
            take = min(1.0, remaining)
            support += take * float(slope)
            remaining -= take
        return float(support - gamma_value)


@dataclass
class QuadraticEllipsoidAtom:
    """Compile a single quadratic payload over an ellipsoid with the S-lemma."""

    atom_id: str
    C: Any
    rho: float
    H: Any
    S: Any
    s0: Any
    r: Any
    r0: float
    g: Any
    h: float
    oracle_calls_estimate: int = 10
    oracle_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        self.C = _as_matrix(self.C, "C")
        self.H = _as_matrix(self.H, "H")
        _check_square(self.C, "C")
        _check_nonsingular(self.C, "C")
        _check_square(self.H, "H")
        self.S = _as_matrix(self.S, "S")
        self.s0 = _as_vector(self.s0, "s0")
        self.r = _as_vector(self.r, "r")
        self.g = _as_vector(self.g, "g")
        if self.rho <= 0:
            raise ValueError("rho must be positive")
        d = self.C.shape[0]
        if self.H.shape != (d, d):
            raise ValueError("H and C dimensions are inconsistent")
        if not np.allclose(self.H, self.H.T):
            raise ValueError("H must be symmetric")
        if self.S.shape[0] != d or self.s0.shape[0] != d:
            raise ValueError("S, s0, and C dimensions are inconsistent")
        p = self.S.shape[1]
        if self.r.shape[0] != p or self.g.shape[0] != p:
            raise ValueError("S, r, and g must have the same decision dimension")

    @property
    def uncertainty_dimension(self) -> int:
        return int(self.C.shape[0])

    def compile(self, x: cp.Expression) -> CompiledAtom:
        d = self.uncertainty_dimension
        lam = cp.Variable(nonneg=True, name=f"{self.atom_id}_lambda")
        s_expr = _affine_vector(self.S, x, self.s0)
        r_expr = _affine_scalar(self.r, x, self.r0)
        gamma_expr = _affine_scalar(self.g, x, self.h)
        top_left = lam * (self.C.T @ self.C) - 0.5 * self.H
        top_right = -0.5 * cp.reshape(s_expr, (d, 1), order="C")
        bottom_left = top_right.T
        bottom_right = cp.reshape(gamma_expr - r_expr - lam * self.rho**2, (1, 1), order="C")
        lmi = cp.bmat([[top_left, top_right], [bottom_left, bottom_right]])
        constraints = [lmi >> 0]
        cost = CostEstimate(psd_blocks=(d + 1,))
        certificate = ResidualCertificate(
            atom_id=self.atom_id,
            label=CertificateLabel.EXACT,
            template="s_lemma_quadratic_ellipsoid_sdp",
            output="SDP",
            exactness_obligation="single ellipsoidal quadratic constraint with C.T C positive definite and rho > 0",
            metadata={
                "uncertainty_dimension": d,
                "rho": self.rho,
                "cost": cost.describe(),
            },
        )
        oracle_cost = OracleCostEstimate(
            dimension=d,
            calls_estimate=self.oracle_calls_estimate,
            tolerance=self.oracle_tolerance,
        )
        return CompiledAtom(constraints, {lam.name(): lam}, certificate, cost, oracle_cost)
