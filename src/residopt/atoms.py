"""Robust atom templates, inexpensive descriptions, and separation oracles."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, fields
from functools import cached_property
from math import fma, frexp, fsum, isfinite, ulp
from typing import Any, Literal, Protocol

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.blas import dnrm2

from ._budget import SparseRow, budget_point, validate_point
from .certificates import CertificateLabel, ResidualCertificate
from .cost import CostEstimate, OracleCostEstimate
from .oracles import OracleResult, PreparedQuadraticBall
from .validation import (
    decision_expression,
    decision_value,
    finite_array,
    finite_scalar,
    immutable_array,
    nonnegative_scalar,
    positive_integer,
    positive_scalar,
)


@dataclass(frozen=True)
class AtomDescription:
    """Certificate and costs available before constructing CVXPY constraints."""

    certificate: ResidualCertificate
    cost: CostEstimate
    oracle_cost: OracleCostEstimate | None


@dataclass
class CompiledAtom:
    """Cone constraints, auxiliary variables, and certificate for one atom."""

    constraints: list[Any]
    variables: dict[str, cp.Variable]
    certificate: ResidualCertificate
    cost: CostEstimate
    oracle_cost: OracleCostEstimate | None


class RobustAtom(Protocol):
    """Contract for compilation and verification against the original atom."""

    atom_id: str

    def validate_x(self, x: cp.Expression) -> None: ...
    def describe(self) -> AtomDescription: ...
    def compile(self, x: cp.Expression) -> CompiledAtom: ...
    def oracle(self, x_value: Any, *, tolerance: float = 1e-8) -> OracleResult: ...
    def scenario_cut(self, x: cp.Expression, point: Any) -> Any: ...


def _ellipsoid_shape(value: Any) -> tuple[np.ndarray, float, float]:
    matrix = finite_array(value, "C", 2)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("C must be square")
    # Keep the extreme singular values from the numerical rank check for
    # formulation planning. No second factorization is needed in describe().
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular[-1] <= singular[0] * (matrix.shape[0] * np.finfo(float).eps):
        raise ValueError("C must be nonsingular")
    return matrix, float(singular[-1]), float(singular[0])


def _dot_terms(row: np.ndarray, x: np.ndarray):
    """Include the low part of each product when summing cancelling terms."""
    if not row.any():
        return
    for a, b in zip(row, x, strict=True):
        product = float(a) * float(b)
        yield product
        yield fma(a, b, -product)


def _affine(S: np.ndarray, x: np.ndarray, s0: np.ndarray) -> np.ndarray:
    """Recompute rows with significant cancellation using compensated products."""
    with np.errstate(over="raise", invalid="raise", under="raise"):
        value = S @ x + s0
        magnitude = np.abs(S) @ np.abs(x) + np.abs(s0)
    # A small result relative to the sum of magnitudes loses significant
    # digits, even when the cancellation occurs inside the dot product.
    for i in np.flatnonzero(np.abs(value) < magnitude * 0.01):
        value[i] = fsum((*_dot_terms(S[i], x), s0[i]))
    return value


class _AtomMethods:
    def __setattr__(self, name: str, value: Any) -> None:
        if (
            self.__dict__.get("_data_frozen", False)
            and name in self.__dataclass_fields__
        ):
            raise FrozenInstanceError(
                f"atom data {name!r} is immutable; use dataclasses.replace"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in self.__dataclass_fields__:
            raise FrozenInstanceError(
                f"atom data {name!r} is immutable; use dataclasses.replace"
            )
        object.__delattr__(self, name)

    def _freeze_data(self) -> None:
        for descriptor in fields(self):
            value = getattr(self, descriptor.name)
            if isinstance(value, np.ndarray):
                object.__setattr__(self, descriptor.name, immutable_array(value))
        object.__setattr__(self, "_data_frozen", True)

    def __getstate__(self) -> dict[str, Any]:
        # Copies and serialized atoms carry source data, never prepared caches.
        return {
            descriptor.name: getattr(self, descriptor.name)
            for descriptor in fields(self)
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        # NumPy restores writable arrays; reconstruct to validate and freeze them.
        self.__init__(**state)

    def _validate_options(self) -> None:
        if not isinstance(self.atom_id, str) or not self.atom_id.strip():
            raise ValueError("atom_id must be a nonempty string")
        self.oracle_calls_estimate = positive_integer(
            self.oracle_calls_estimate, "oracle_calls_estimate"
        )
        self.oracle_tolerance = positive_scalar(
            self.oracle_tolerance, "oracle_tolerance"
        )

    def _validate_common(self) -> None:
        self._validate_options()
        self.S = finite_array(self.S, "S", 2)
        self.s0 = finite_array(self.s0, "s0", 1)
        self.g = finite_array(self.g, "g", 1)
        self.h = finite_scalar(self.h, "h")
        if (
            self.S.shape != (self.uncertainty_dimension, len(self.g))
            or len(self.s0) != self.uncertainty_dimension
        ):
            raise ValueError("S, s0, g, and uncertainty dimensions are inconsistent")

    def validate_x(self, x: cp.Expression) -> None:
        decision_expression(x, len(self.g))

    def _support_result(
        self,
        x: np.ndarray,
        point: np.ndarray,
        scenario: float,
        support: float,
        tolerance: float,
    ) -> OracleResult:
        # A rounded support can erase a violation when subtracting a large
        # limit. Allow for accumulation at the scale of the support, even
        # when the resulting residual is close to zero.
        if not isfinite(scenario) or abs(scenario - support) > tolerance:
            raise RuntimeError("scenario and support disagree beyond tolerance")
        offset = self._offset(x)
        residual = fsum((scenario, *offset))
        rounding = (self._exposure_width + len(point) + 2) * ulp(support)
        upper = fsum((support, rounding, *offset))
        if rounding > tolerance and abs(residual) <= rounding:
            raise RuntimeError("support rounding exceeds the requested tolerance")
        return OracleResult(residual, max(residual, upper), point)

    def _offset(self, x: np.ndarray) -> tuple[float, ...]:
        return (*_dot_terms(-self.g, x), -self.h)

    @property
    def _exposure_width(self) -> int:
        return len(self.g)

    def residual_value(self, x_value: Any, *, tolerance: float = 1e-8) -> float:
        """Return a numerical upper bound on the robust residual."""
        return self.oracle(x_value, tolerance=tolerance).upper_bound

    def worst_case_point(self, x_value: Any, *, tolerance: float = 1e-8) -> np.ndarray:
        return self.oracle(x_value, tolerance=tolerance).point

    def _description(
        self,
        cost: CostEstimate,
        template: str,
        output: str,
        obligation: str,
        **metadata: Any,
    ) -> AtomDescription:
        certificate = ResidualCertificate(
            atom_id=self.atom_id,
            label=CertificateLabel.EXACT,
            template=template,
            output=output,
            exactness_obligation=obligation,
            metadata={
                "uncertainty_dimension": self.uncertainty_dimension,
                "cost": cost.describe(),
                **metadata,
            },
        )
        oracle_cost = OracleCostEstimate(
            # Even a deterministic row needs one residual evaluation.
            dimension=max(1, self.uncertainty_dimension),
            calls_estimate=self.oracle_calls_estimate,
            tolerance=self.oracle_tolerance,
        )
        return AtomDescription(certificate, cost, oracle_cost)

    def _compiled(
        self, constraints: list[Any], variables: dict[str, cp.Variable]
    ) -> CompiledAtom:
        description = self.describe()
        return CompiledAtom(
            constraints,
            variables,
            description.certificate,
            description.cost,
            description.oracle_cost,
        )


class _EllipsoidMethods(_AtomMethods):
    @cached_property
    def _unit_shape(self) -> np.ndarray:
        # Work in unit-ball coordinates throughout. Scaling here avoids
        # squaring the radius or multiplying tiny coefficients by it late.
        with np.errstate(over="raise", under="raise", invalid="raise"):
            return immutable_array(self.C / self.rho)

    @cached_property
    def _ellipsoid_factor(self) -> tuple[np.ndarray, np.ndarray]:
        factor, pivots = lu_factor(self._unit_shape)
        if not np.all(np.isfinite(factor)) or np.any(factor.diagonal() == 0):
            raise ValueError("unusable ellipsoid factorization")
        return immutable_array(factor), immutable_array(pivots)

    def _ball_linear_term(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Transform a single RHS. Solving for S and s0 separately can destroy
        # significant digits before large opposing terms cancel.
        s = _affine(self.S, x, self.s0)
        q = lu_solve(self._ellipsoid_factor, s, trans=1)
        if not np.all(np.isfinite(q)) or (not q.any() and s.any()):
            raise ValueError("unrepresentable ellipsoid linear term")
        return s, q

    def _ellipsoid_point(self, point: Any) -> np.ndarray:
        point = finite_array(point, "point", 1)
        self._check_scenario(point)
        return point

    def _check_scenario(self, point: np.ndarray) -> None:
        if point.shape != (self.uncertainty_dimension,) or not (
            dnrm2(self._unit_shape @ point) <= 1 + 1e-10
        ):
            raise ValueError("point must belong to the atom's ellipsoid")

    def _scenario(self, direction: np.ndarray) -> np.ndarray:
        # Both directions come from finite, normalized ball coordinates.
        point = lu_solve(self._ellipsoid_factor, direction, check_finite=False)
        self._check_scenario(point)
        return point


@dataclass
class EllipsoidSupportAtom(_EllipsoidMethods):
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
        self.C, _, _ = _ellipsoid_shape(self.C)
        self.rho = positive_scalar(self.rho, "rho")
        self._validate_common()
        self._freeze_data()

    @property
    def uncertainty_dimension(self) -> int:
        return int(self.C.shape[0])

    def describe(self) -> AtomDescription:
        d = self.uncertainty_dimension
        return self._description(
            CostEstimate(linear_equalities=d, soc_cones=(d + 1,)),
            "ellipsoid_support_socp",
            "SOCP",
            "C nonsingular, rho > 0, affine s(x) and gamma(x)",
            rho=self.rho,
        )

    def compile(self, x: cp.Expression) -> CompiledAtom:
        self.validate_x(x)
        q = cp.Variable(self.uncertainty_dimension, name=f"{self.atom_id}_q")
        return self._compiled(
            [
                self._unit_shape.T @ q == self.S @ x + self.s0,
                cp.norm(q, 2) <= self.g @ x + self.h,
            ],
            {q.name(): q},
        )

    def oracle(self, x_value: Any, *, tolerance: float = 1e-8) -> OracleResult:
        tolerance = positive_scalar(tolerance, "tolerance")
        x = decision_value(x_value, len(self.g))
        s, q = self._ball_linear_term(x)
        support = dnrm2(q)
        if not isfinite(support):
            raise ValueError("nonfinite ellipsoid support")
        point = self._scenario(q / support) if support else np.zeros_like(q)
        return self._support_result(x, point, float(s @ point), support, tolerance)

    def scenario_cut(self, x: cp.Expression, point: Any) -> Any:
        self.validate_x(x)
        point = self._ellipsoid_point(point)
        return point @ (self.S @ x + self.s0) <= self.g @ x + self.h


@dataclass
class BudgetSupportAtom(_AtomMethods):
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
        self.Gamma = nonnegative_scalar(self.Gamma, "Gamma")
        self.s0 = finite_array(self.s0, "s0", 1)
        self._validate_common()
        self._freeze_data()

    @property
    def uncertainty_dimension(self) -> int:
        return int(self.s0.shape[0])

    def describe(self) -> AtomDescription:
        return self._description(
            CostEstimate(linear_inequalities=2 * self.uncertainty_dimension + 2),
            "budget_support_lp",
            "LP",
            "LP strong duality for 0 <= u <= 1, 1.T u <= Gamma",
            Gamma=self.Gamma,
        )

    def compile(self, x: cp.Expression) -> CompiledAtom:
        self.validate_x(x)
        beta = cp.Variable(nonneg=True, name=f"{self.atom_id}_beta")
        p = cp.Variable(
            self.uncertainty_dimension, nonneg=True, name=f"{self.atom_id}_p"
        )
        return self._compiled(
            [
                beta + p >= self.S @ x + self.s0,
                self.Gamma * beta + cp.sum(p) <= self.g @ x + self.h,
            ],
            {beta.name(): beta, p.name(): p},
        )

    def oracle(self, x_value: Any, *, tolerance: float = 1e-8) -> OracleResult:
        tolerance = positive_scalar(tolerance, "tolerance")
        x = decision_value(x_value, len(self.g))
        s = _affine(self.S, x, self.s0)
        point = budget_point(s, self.Gamma)
        support = float(s @ point)
        return self._support_result(x, point, support, support, tolerance)

    def scenario_cut(self, x: cp.Expression, point: Any) -> Any:
        self.validate_x(x)
        point = validate_point(point, self.uncertainty_dimension, self.Gamma)
        return point @ (self.S @ x + self.s0) <= self.g @ x + self.h

    def _scenario_row(self, point: np.ndarray) -> tuple[sparse.csr_matrix, float]:
        point = validate_point(point, self.uncertainty_dimension, self.Gamma)
        return sparse.csr_matrix(point @ self.S - self.g), self.h - float(
            point @ self.s0
        )


@dataclass
class BudgetedLinearAtom(_AtomMethods):
    """Enforce (nominal + deviations * u) @ x <= rhs for all budget scenarios.

    Coordinates of u correspond to the nonzero deviations in increasing
    column order. Each lies in [0, 1] and their sum is at most budget.
    """

    atom_id: str
    nominal: Any
    deviations: Any
    budget: float
    rhs: float
    oracle_calls_estimate: int = 10
    oracle_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        self._validate_options()
        self.nominal = SparseRow.from_vector(self.nominal, "nominal")
        self.deviations = SparseRow.from_vector(self.deviations, "deviations")
        if self.nominal.size != self.deviations.size:
            raise ValueError("nominal and deviations must have the same size")
        self.budget = nonnegative_scalar(self.budget, "budget")
        self.rhs = finite_scalar(self.rhs, "rhs")
        self._freeze_data()

    @property
    def uncertainty_dimension(self) -> int:
        return len(self.deviations.indices)

    def validate_x(self, x: cp.Expression) -> None:
        decision_expression(x, self.nominal.size)

    def describe(self) -> AtomDescription:
        d = self.uncertainty_dimension
        return self._description(
            CostEstimate(linear_inequalities=2 * d + 2 if d and self.budget else 1),
            "budgeted_linear_lp",
            "LP",
            "LP strong duality for one-sided coefficient deviations and a nonnegative budget",
            budget=self.budget,
            nominal_nonzeros=len(self.nominal.indices),
        )

    def compile(self, x: cp.Expression) -> CompiledAtom:
        self.validate_x(x)
        limit = self.rhs - (self.nominal.matrix() @ x)[0]
        d = self.uncertainty_dimension
        if not d or not self.budget:
            return self._compiled([limit >= 0], {})
        beta = cp.Variable(nonneg=True, name=f"{self.atom_id}_beta")
        p = cp.Variable(d, nonneg=True, name=f"{self.atom_id}_p")
        slopes = self.deviations.exposure_matrix() @ x
        return self._compiled(
            [beta + p >= slopes, min(self.budget, d) * beta + cp.sum(p) <= limit],
            {beta.name(): beta, p.name(): p},
        )

    def _offset(self, x: np.ndarray) -> tuple[float, ...]:
        row = self.nominal
        return (*_dot_terms(row.data, x[row.indices]), -self.rhs)

    @property
    def _exposure_width(self) -> int:
        # Each uncertain coefficient multiplies exactly one decision. Other
        # columns cannot contribute rounding error to the support.
        return 1

    def oracle(self, x_value: Any, *, tolerance: float = 1e-8) -> OracleResult:
        tolerance = positive_scalar(tolerance, "tolerance")
        x = decision_value(x_value, self.nominal.size)
        row = self.deviations
        with np.errstate(over="raise", invalid="raise", under="raise"):
            slopes = (
                row.data * x[row.indices] if self.budget else np.zeros(len(row.data))
            )
        point = budget_point(slopes, self.budget)
        support = float(slopes @ point)
        return self._support_result(x, point, support, support, tolerance)

    def _scenario_row(self, point: np.ndarray) -> tuple[sparse.csr_matrix, float]:
        point = validate_point(point, self.uncertainty_dimension, self.budget)
        row = self.nominal.matrix()
        if point.any():
            deviations = self.deviations
            active = np.flatnonzero(point)
            cut = sparse.csr_matrix(
                (
                    deviations.data[active] * point[active],
                    deviations.indices[active],
                    [0, len(active)],
                ),
                shape=(1, deviations.size),
            )
            row = row + cut
        return row, self.rhs

    def scenario_cut(self, x: cp.Expression, point: Any) -> Any:
        self.validate_x(x)
        row, rhs = self._scenario_row(point)
        return (row @ x)[0] <= rhs


_SDP_TEMPLATE = "s_lemma_quadratic_ellipsoid_sdp"
_BALL_SDP_TEMPLATE = "unit_ball_quadratic_ellipsoid_sdp"
_SOCP_TEMPLATE = "spectral_quadratic_ellipsoid_socp"


def _quadratic_cost(d: int, template: str) -> CostEstimate:
    if template == _SOCP_TEMPLATE:
        return CostEstimate(
            linear_equalities=d, linear_inequalities=2, soc_cones=(3,) * d
        )
    if template in (_SDP_TEMPLATE, _BALL_SDP_TEMPLATE):
        return CostEstimate(
            linear_equalities=d if template == _BALL_SDP_TEMPLATE else 0,
            linear_inequalities=1,
            psd_blocks=(d + 1,),
        )
    raise ValueError("unknown quadratic template")


@dataclass
class QuadraticEllipsoidAtom(_EllipsoidMethods):
    """Compile sup_{||C b|| <= rho} .5*b.T*H*b + (S*x+s0).T*b + r.T*x+r0 <= g.T*x+h.

    Choose the exact counterpart before applying the compile-or-oracle policy.
    Auto uses a unit-ball SDP for poorly conditioned ellipsoid geometry.
    Explicit SDP keeps the original coordinates.
    """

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
    formulation: Literal["auto", "sdp", "socp"] = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.formulation, str) or self.formulation not in (
            "auto",
            "sdp",
            "socp",
        ):
            raise ValueError("formulation must be 'auto', 'sdp' or 'socp'")
        self.C, smallest, largest = _ellipsoid_shape(self.C)
        self.rho = positive_scalar(self.rho, "rho")
        self._validate_common()
        self.H = finite_array(self.H, "H", 2)
        if self.H.shape != self.C.shape:
            raise ValueError("H and C dimensions are inconsistent")
        if not np.allclose(self.H, self.H.T):
            raise ValueError("H must be symmetric")
        self.H = 0.5 * (self.H + self.H.T)
        self.r = finite_array(self.r, "r", 1)
        self.r0 = finite_scalar(self.r0, "r0")
        if self.r.shape != self.g.shape:
            raise ValueError("S, r, and g must have the same decision dimension")
        self._template, self._reason = self._select_template(smallest, largest)
        if self.formulation == "socp" and self._template != _SOCP_TEMPLATE:
            raise ValueError(f"cannot use spectral SOCP: {self._reason}")
        if self._template == _BALL_SDP_TEMPLATE:
            self._link_shift = 1 - frexp(smallest / self.rho)[1]
        self._freeze_data()

    def _select_template(self, smallest: float, largest: float) -> tuple[str, str]:
        if self.formulation == "sdp":
            return _SDP_TEMPLATE, "explicit SDP"
        d = self.uncertainty_dimension
        # A = C/rho. Screen large amplification in the two solves for H
        # and large affine coefficients before constructing any cone model.
        # This is a conservative scale heuristic, not a feasibility check.
        scale = largest / self.rho
        inverse = self.rho / smallest
        amplification = max(scale, inverse, largest / smallest, 1.0)
        limit = 1.0 / np.sqrt(d * np.finfo(float).eps)
        if amplification * amplification > limit:
            return _BALL_SDP_TEMPLATE, "poorly scaled or ill-conditioned ellipsoid"
        if (
            max(
                float(np.max(np.abs(self.H))) * inverse * inverse,
                float(np.max(np.abs(self.S))) * max(1.0, inverse),
                float(np.max(np.abs(self.s0))) * max(1.0, inverse),
            )
            > limit
        ):
            return _SDP_TEMPLATE, "large quadratic or affine coefficients"
        return _SOCP_TEMPLATE, "spectral reduction"

    @cached_property
    def _quadratic_ball(self) -> PreparedQuadraticBall:
        left = lu_solve(self._ellipsoid_factor, self.H, trans=1)
        H_ball = lu_solve(self._ellipsoid_factor, left.T, trans=1).T
        if self.H.any() and not H_ball.any():
            raise ValueError("unrepresentable unit-ball Hessian")
        return PreparedQuadraticBall(H_ball)

    @property
    def uncertainty_dimension(self) -> int:
        return int(self.C.shape[0])

    def _quadratic_plan(self, *, grouped: bool) -> tuple[str, str]:
        if (
            self.formulation == "auto"
            and self._template == _SOCP_TEMPLATE
            and self.uncertainty_dimension < 4
        ):
            if grouped and self.uncertainty_dimension >= 2:
                return _SOCP_TEMPLATE, "grouped spectral reduction"
            return _SDP_TEMPLATE, "small uncertainty dimension"
        return self._template, self._reason

    def describe(self) -> AtomDescription:
        return self._describe_quadratic(grouped=False)

    def _describe_quadratic(self, *, grouped: bool) -> AtomDescription:
        template, reason = self._quadratic_plan(grouped=grouped)
        return self._description(
            _quadratic_cost(self.uncertainty_dimension, template),
            template,
            "SOCP" if template == _SOCP_TEMPLATE else "SDP",
            "single ellipsoidal quadratic constraint with C.T C positive definite and rho > 0",
            rho=self.rho,
            formulation=self.formulation,
            formulation_reason=reason,
        )

    def compile(self, x: cp.Expression) -> CompiledAtom:
        self.validate_x(x)
        d = self.uncertainty_dimension
        template, _ = self._quadratic_plan(grouped=False)
        if template == _SOCP_TEMPLATE:
            return self._compiled(*_spectral_batch([self], x))
        lam = cp.Variable(nonneg=True, name=f"{self.atom_id}_lambda")
        variables = {lam.name(): lam}
        constraints = []
        if template == _BALL_SDP_TEMPLATE:
            # Congruence by diag(A^-1, 1) avoids squaring the condition
            # number in A.T @ A. Keep Sx + s0 together in the link to q.
            u = cp.Variable(d, name=f"{self.atom_id}_u")
            variables[u.name()] = u
            linear, link = self._ball_link(u, x)
            constraints.append(link)
            top_left = lam * np.eye(d) - 0.5 * self._quadratic_ball.H
        else:
            with np.errstate(over="raise", under="raise", invalid="raise"):
                gram = self._unit_shape.T @ self._unit_shape
            linear = self.S @ x + self.s0
            top_left = lam * gram - 0.5 * self.H
        top_right = -0.5 * cp.reshape(linear, (d, 1), order="C")
        bottom_right = cp.reshape(
            (self.g - self.r) @ x + self.h - self.r0 - lam,
            (1, 1),
            order="C",
        )
        lmi = cp.bmat([[top_left, top_right], [top_right.T, bottom_right]])
        constraints.append(lmi >> 0)
        return self._compiled(constraints, variables)

    def _ball_link(
        self, u: cp.Variable, x: cp.Expression
    ) -> tuple[cp.Expression, cp.Constraint]:
        # A common binary shift puts the smallest singular value in [1, 2).
        # With scaled A = Q R, use q = Q u to give the solver a triangular
        # link. Only the shape changes basis, keeping Sx + s0 intact.
        with np.errstate(over="raise", under="raise", invalid="raise"):
            shape = np.ldexp(self._unit_shape, self._link_shift)
            slopes = np.ldexp(self.S, self._link_shift)
            offset = np.ldexp(self.s0, self._link_shift)
        Q, R = np.linalg.qr(shape)
        return Q @ u, R.T @ u == slopes @ x + offset

    def oracle(self, x_value: Any, *, tolerance: float = 1e-8) -> OracleResult:
        x = decision_value(x_value, len(self.g))
        s, s_ball = self._ball_linear_term(x)
        result = self._quadratic_ball.maximize(s_ball, tolerance=tolerance)
        point = self._scenario(result.point)
        scenario = fsum((0.5 * point @ self.H @ point, s @ point))
        if not isfinite(scenario) or abs(scenario - result.residual) > tolerance:
            raise RuntimeError(
                "quadratic scenario and ball residual disagree beyond tolerance"
            )
        offset = (*_dot_terms(self.r, x), *_dot_terms(-self.g, x), self.r0, -self.h)
        residual = fsum((scenario, *offset))
        return OracleResult(
            residual,
            max(residual, fsum((result.upper_bound, *offset))),
            point,
            result.iterations,
        )

    def scenario_cut(self, x: cp.Expression, point: Any) -> Any:
        self.validate_x(x)
        point = self._ellipsoid_point(point)
        return (
            0.5 * float(point @ self.H @ point)
            + point @ (self.S @ x + self.s0)
            + self.r @ x
            + self.r0
            <= self.g @ x + self.h
        )


def _spectral_batch(
    atoms: list[QuadraticEllipsoidAtom], x: cp.Expression
) -> tuple[list[Any], dict[str, cp.Variable]]:
    """Stack independent spectral lifts, including unequal uncertainty dimensions."""
    variables = {}
    multipliers, rotated, weights, links, eigenvalues = [], [], [], [], []
    for atom in atoms:
        d = atom.uncertainty_dimension
        ball = atom._quadratic_ball
        lam = cp.Variable(nonneg=True, name=f"{atom.atom_id}_lambda")
        z = cp.Variable(d, name=f"{atom.atom_id}_rotated")
        w = cp.Variable(d, name=f"{atom.atom_id}_weights")
        variables.update({v.name(): v for v in (lam, z, w)})
        if len(atoms) == 1:
            margin = lam - 0.5 * ball.eigenvalues
            return [
                (atom._unit_shape.T @ ball.basis) @ z == atom.S @ x + atom.s0,
                cp.SOC(margin + w, cp.vstack([z, margin - w]), axis=0),
                lam + cp.sum(w) <= (atom.g - atom.r) @ x + atom.h - atom.r0,
            ], variables
        multipliers.append(lam)
        rotated.append(z)
        weights.append(w)
        links.append(sparse.coo_matrix(atom._unit_shape.T @ ball.basis))
        eigenvalues.append(ball.eigenvalues)

    # Keep the original affine expression intact before changing basis.
    # Each cone enforces 4 margin_i w_i >= z_i², including zero margins.
    # Each row sums exactly one atom's weights. Its transpose repeats that
    # atom's multiplier across its own coordinates, never across groups.
    sizes = [a.uncertainty_dimension for a in atoms]
    n = sum(sizes)
    sums = sparse.csr_matrix(
        (np.ones(n), np.arange(n), np.cumsum([0, *sizes])), shape=(len(atoms), n)
    )
    lam, z, w = map(cp.hstack, (multipliers, rotated, weights))
    margin = sums.T @ lam - 0.5 * np.concatenate(eigenvalues)
    affine = np.vstack([a.S for a in atoms]) @ x + np.concatenate([a.s0 for a in atoms])
    limit = (
        np.vstack([a.g - a.r for a in atoms]) @ x
        + np.array([a.h for a in atoms])
        - np.array([a.r0 for a in atoms])
    )
    return [
        sparse.block_diag(links, format="csr") @ z == affine,
        cp.SOC(margin + w, cp.vstack([z, margin - w]), axis=0),
        lam + sums @ w <= limit,
    ], variables
