"""Pessimizing oracle results and a bounded quadratic trust-region solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

import numpy as np
from scipy.linalg.blas import dnrm2

from .validation import (
    finite_array,
    finite_scalar,
    immutable_array,
    positive_integer,
    positive_scalar,
)


@dataclass(frozen=True)
class OracleResult:
    """A feasible scenario, its residual, and a numerical upper bound on the supremum.

    Only ``upper_bound`` can certify robust feasibility. ``residual`` is a lower
    bound and can supply a violated scenario cut. Bounds are floating-point
    estimates, not interval-arithmetic certificates.
    """

    residual: float
    upper_bound: float
    point: np.ndarray
    iterations: int = 0

    def __post_init__(self) -> None:
        # A caller may reuse a zero-dimensional array as a scratch buffer.
        residual = finite_scalar(self.residual, "oracle residual")
        upper = finite_scalar(self.upper_bound, "oracle upper bound")
        if upper < residual:
            raise ValueError(
                "oracle upper bound must be at least its scenario residual"
            )
        if (
            isinstance(self.iterations, (bool, np.bool_))
            or not isinstance(self.iterations, (int, np.integer))
            or self.iterations < 0
        ):
            raise ValueError("oracle iterations must be a nonnegative integer")
        object.__setattr__(self, "residual", residual)
        object.__setattr__(self, "upper_bound", upper)
        object.__setattr__(self, "iterations", int(self.iterations))
        point = finite_array(self.point, "oracle point", 1)
        object.__setattr__(self, "point", immutable_array(point))


def checked_result(result: OracleResult) -> OracleResult:
    """Validate the bounds of a custom or built-in oracle at the point of use."""
    if not isinstance(result, OracleResult):
        raise TypeError(
            "oracle() must return an OracleResult with finite residual bounds"
        )
    if not (
        isfinite(result.residual)
        and isfinite(result.upper_bound)
        and result.residual <= result.upper_bound
    ):
        raise ValueError("oracle bounds must be finite and ordered")
    return result


@dataclass(frozen=True)
class PreparedQuadraticBall:
    """Immutable quadratic data and its reusable spectral decomposition."""

    H: np.ndarray
    eigenvalues: np.ndarray = field(init=False, repr=False)
    basis: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        H = finite_array(self.H, "H", 2)
        if H.shape[0] != H.shape[1] or not np.allclose(H, H.T):
            raise ValueError("H must be square and symmetric")
        H = immutable_array(0.5 * (H + H.T))
        eigenvalues, basis = np.linalg.eigh(H)
        object.__setattr__(self, "H", H)
        object.__setattr__(self, "eigenvalues", immutable_array(eigenvalues))
        object.__setattr__(self, "basis", immutable_array(basis))

    def maximize(
        self, s: np.ndarray, *, tolerance: float, max_iters: int = 200
    ) -> OracleResult:
        s = finite_array(s, "s", 1)
        if len(s) != len(self.H):
            raise ValueError("H and s dimensions must match")
        return _quadratic_ball_maximum(
            self.H,
            s,
            self.eigenvalues,
            self.basis,
            tolerance=tolerance,
            max_iters=max_iters,
        )


def quadratic_ball_maximum(
    H: np.ndarray,
    s: np.ndarray,
    *,
    tolerance: float,
    max_iters: int = 200,
) -> OracleResult:
    """One-shot quadratic maximization; repeated callers can prepare H once."""
    return PreparedQuadraticBall(H).maximize(
        s, tolerance=tolerance, max_iters=max_iters
    )


def _quadratic_ball_maximum(
    H: np.ndarray,
    s: np.ndarray,
    eigenvalues: np.ndarray,
    basis: np.ndarray,
    *,
    tolerance: float,
    max_iters: int = 200,
) -> OracleResult:
    """Maximize ``0.5*y.T@H@y + s.T@y`` on the unit ball.

    Minimize the scalar trust-region dual over mu >= max(0, lambda_max(H)).
    Feasible primal points and dual values bracket the answer, including
    concave interior solutions and the singular (hard) boundary case.
    """

    tolerance = positive_scalar(tolerance, "tolerance")
    max_iters = positive_integer(max_iters, "max_iters")
    coefficients = basis.T @ s
    boundary = max(0.0, float(eigenvalues[-1]))
    # BLAS nrm2 uses a scaled sum of squares. Inputs were checked on entry.
    s_norm = dnrm2(s)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))), s_norm)
    rounding = 64 * np.finfo(float).eps * scale * len(s)
    best_point = np.zeros_like(s)
    best_value = 0.0
    best_upper = float("inf")

    def consider(spectral_point: np.ndarray) -> None:
        nonlocal best_point, best_value
        point = basis @ spectral_point
        length = dnrm2(point)
        if not isfinite(length):
            raise RuntimeError("nonfinite quadratic oracle direction")
        point /= max(1.0, length)
        value = float(s @ point + 0.5 * point @ H @ point)
        if value >= best_value:
            best_point, best_value = point, value

    # A singular dual minimizer needs a component in the top eigenspace;
    # merely taking the limit of the inverse misses this hard case.
    gaps = boundary - eigenvalues
    regular = gaps > np.finfo(float).eps * scale * 8
    candidate = np.zeros_like(s)
    candidate[regular] = coefficients[regular] / gaps[regular]
    if dnrm2(candidate) <= 1.0:
        if boundary > 0:
            candidate[-1] += np.copysign(
                np.sqrt(max(0.0, 1.0 - float(candidate @ candidate))),
                coefficients[-1],
            )
        consider(candidate)
        if boundary == 0 and np.all(regular):
            # Strictly concave, with the unconstrained optimum inside the ball.
            upper = 0.5 * float(np.sum(coefficients**2 / gaps)) + rounding
            if upper - best_value <= tolerance:
                return OracleResult(best_value, max(best_value, upper), best_point)

    low = boundary
    high = boundary + max(1.0, s_norm)
    for iteration in range(1, max_iters + 1):
        mu = 0.5 * (low + high)
        if mu <= boundary:
            break
        denominators = mu - eigenvalues
        spectral_point = coefficients / denominators
        consider(spectral_point)
        upper = 0.5 * (mu + float(np.sum(coefficients**2 / denominators))) + rounding
        best_upper = min(best_upper, upper)
        if np.isfinite(best_upper) and best_upper - best_value <= tolerance:
            return OracleResult(
                best_value, max(best_value, best_upper), best_point, iteration
            )
        if dnrm2(spectral_point) > 1.0:
            low = mu
        else:
            high = mu

    raise RuntimeError(
        "quadratic oracle could not establish the requested primal-dual gap; "
        f"gap={best_upper - best_value:.3g}, tolerance={tolerance:.3g}"
    )
