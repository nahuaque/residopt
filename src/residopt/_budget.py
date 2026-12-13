"""Sparse coefficient rows and deterministic separation of budget uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .validation import finite_array, immutable_array


@dataclass(frozen=True, slots=True)
class SparseRow:
    """Immutable nonzeros of one coefficient vector, in decision-column order."""

    size: int
    indices: np.ndarray
    data: np.ndarray

    @classmethod
    def from_vector(cls, value: Any, name: str) -> SparseRow:
        if isinstance(value, cls):
            value = value.matrix()
        if sparse.issparse(value):
            if np.iscomplexobj(value):
                raise ValueError(f"{name} must be real")
            if value.ndim == 1:
                value = value.reshape((1, -1))
            if value.shape[0] != 1 or not value.shape[1]:
                raise ValueError(f"{name} must be a nonempty sparse row")
            # COO conversion can combine duplicates in the input dtype.
            # Promote first so integer coefficients cannot wrap on summation.
            row = sparse.csr_matrix(value.astype(float, copy=False), copy=True)
            row.check_format(full_check=True)
            row.sum_duplicates()
            row.eliminate_zeros()
            row.sort_indices()
            if not np.all(np.isfinite(row.data)):
                raise ValueError(f"{name} must be finite")
            size, indices, data = row.shape[1], row.indices, row.data
        else:
            dense = finite_array(value, name, 1)
            size = dense.size
            indices = np.flatnonzero(dense)
            data = dense[indices]
        return cls(size, immutable_array(indices), immutable_array(data))

    def matrix(self) -> sparse.csr_matrix:
        return sparse.csr_matrix(
            (self.data, self.indices, [0, len(self.indices)]), shape=(1, self.size)
        )

    def exposure_matrix(self) -> sparse.csr_matrix:
        """One uncertain product per row, with no dense decision-size index."""
        d = len(self.indices)
        return sparse.csr_matrix(
            (self.data, self.indices, np.arange(d + 1)), shape=(d, self.size)
        )


def budget_points(slopes: np.ndarray, budgets: np.ndarray, whole: int) -> np.ndarray:
    """Separate rows with a common integer budget part, breaking ties by index."""
    if not np.isfinite(slopes).all():
        raise ValueError("nonfinite budget exposure")
    width = slopes.shape[1]
    if whole >= width:
        return (slopes > 0).astype(float)
    if not budgets.any():
        return np.zeros_like(slopes)
    # The next largest value is the cutoff. Split its mass in stable column
    # order, even when the cutoff ties several fully selected coordinates.
    pivot = width - whole - 1
    cutoff = np.partition(slopes, pivot, axis=1)[:, pivot, None]
    above = slopes > cutoff
    tied = slopes == cutoff
    remaining = budgets[:, None] - above.sum(axis=1, keepdims=True)
    rank = tied.cumsum(axis=1) - 1
    weights = np.where(tied, np.clip(remaining - rank, 0, 1), above)
    return np.where(slopes > 0, weights, 0.0)


def budget_point(slopes: np.ndarray, budget: float) -> np.ndarray:
    return budget_points(slopes[None, :], np.array([budget]), int(budget))[0]


def validate_point(value: Any, dimension: int, budget: float) -> np.ndarray:
    point = finite_array(value, "point", 1, allow_empty=dimension == 0)
    if (
        point.shape != (dimension,)
        or np.any(point < 0)
        or np.any(point > 1)
        or point.sum() > budget + 1e-10
    ):
        raise ValueError("point must belong to the atom's budget uncertainty set")
    return point
