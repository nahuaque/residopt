"""Shared validation at the numerical and modeling boundaries."""

from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np


def finite_scalar(value: Any, name: str) -> float:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.asarray(value, dtype=float)
    if array.ndim != 0 or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite scalar")
    return float(array)


def positive_scalar(value: Any, name: str) -> float:
    result = finite_scalar(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def nonnegative_scalar(value: Any, name: str) -> float:
    result = finite_scalar(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def positive_integer(value: Any, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def nonnegative_integer(value: Any, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def finite_array(
    value: Any, name: str, ndim: int, *, allow_empty: bool = False
) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.array(value, dtype=float, copy=True)
    if array.ndim != ndim or (not allow_empty and 0 in array.shape):
        kind = "vector" if ndim == 1 else "matrix"
        raise ValueError(f"{name} must be a nonempty {kind}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def immutable_array(array: np.ndarray) -> np.ndarray:
    """Copy into an immutable backing buffer, preserving C/Fortran layout.

    A read-only owning ndarray can have writes re-enabled. A bytes-backed view
    also prevents that, which keeps prepared numerical factors valid.
    """
    order = "F" if array.flags.f_contiguous else "C"
    return np.frombuffer(array.tobytes(order=order), dtype=array.dtype).reshape(
        array.shape, order=order
    )


def decision_expression(x: cp.Expression, dimension: int) -> None:
    if not isinstance(x, cp.Expression) or x.shape != (dimension,):
        raise ValueError(
            f"x must have shape ({dimension},); column and matrix expressions are unsupported"
        )
    if not x.is_affine() or not x.is_real():
        raise ValueError("x must be a real affine expression")


def decision_value(value: Any, dimension: int) -> np.ndarray:
    array = finite_array(value, "x_value", 1)
    if array.shape != (dimension,):
        raise ValueError(f"x_value must have shape ({dimension},)")
    return array
