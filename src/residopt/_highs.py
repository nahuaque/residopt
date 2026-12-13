"""Persistent HiGHS workspace for continuous LP masters.

CVXPY owns the permanent formulation and its inverse map. Native budget cuts
follow those rows in pool order, regardless of their positions in the public
CVXPY problem (recovery can put permanent constraints after cuts).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any

import cvxpy as cp
import highspy as hp
import numpy as np
from scipy import sparse

from .cut_pool import Scenario
from .diagnostics import HighsStats

SolverError = cp.error.SolverError


def _check(status: hp.HighsStatus, action: str) -> None:
    # HiGHS can return a warning after discarding small matrix entries.
    if status != hp.HighsStatus.kOk:
        raise SolverError(f"HiGHS {action} returned {status.name}")


def options(
    *,
    solver: str | None = None,
    warm_start: bool = True,
    verbose: bool = False,
    highs_options: dict | None = None,
    **kwargs: Any,
) -> tuple[dict, bool]:
    """Normalize native options without retaining a caller's mutable dict."""
    if solver is not None and (
        not isinstance(solver, str) or solver.upper() != cp.HIGHS
    ):
        raise ValueError("persistent_highs requires solver='HIGHS' or no solver")
    if not isinstance(warm_start, bool) or not isinstance(verbose, bool):
        raise ValueError("warm_start and verbose must be booleans")
    if highs_options is not None:
        if not isinstance(highs_options, dict) or kwargs.keys() & highs_options.keys():
            raise ValueError("highs_options must be a dict without duplicate options")
        kwargs.update(highs_options)
    for k, v in kwargs.items():
        if not isinstance(k, str) or not isinstance(
            v, (str, bool, int, float, np.integer, np.floating)
        ):
            raise ValueError("HiGHS options require string names and scalar values")
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            raise ValueError(f"HiGHS option {k!r} cannot be NaN")
    return {"log_to_console": verbose, **kwargs}, warm_start


def _check_bounds(
    values: np.ndarray, limit: float, *, infinity: float | None = None
) -> None:
    valid = np.abs(values) < limit
    if infinity is not None:
        valid |= values == infinity
    if not valid.all():
        raise SolverError("bound outside the finite HiGHS range, rescale the LP")


@dataclass
class _LP:
    matrix: sparse.csr_matrix
    costs: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rhs: np.ndarray
    equalities: int
    x_start: int | None

    @classmethod
    def from_data(cls, data: dict, x: cp.Variable) -> _LP:
        if (
            "c" not in data
            or "P" in data
            or data["bool_vars_idx"]
            or data["int_vars_idx"]
        ):
            raise SolverError("persistent_highs requires a continuous linear program")
        dims = data["dims"]
        if dims.zero + dims.nonneg != data["A"].shape[0]:
            raise SolverError("persistent_highs requires linear constraints")
        # Save detached numeric values. CVXPY can reuse its parameter buffers.
        matrix = sparse.csr_matrix(data["A"], copy=True)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        costs = data["c"].copy()
        lower, upper = data["lower_bounds"], data["upper_bounds"]
        start = data["param_prob"].var_id_to_col.get(x.id)
        return cls(
            matrix,
            costs,
            np.full(costs.size, -np.inf) if lower is None else lower.copy(),
            np.full(costs.size, np.inf) if upper is None else upper.copy(),
            data["b"].copy(),
            dims.zero,
            start,
        )

    def same_matrix(self, other: _LP) -> bool:
        a, b = self.matrix, other.matrix
        return (
            self.equalities == other.equalities
            and self.x_start == other.x_start
            and a.shape == b.shape
            and np.array_equal(a.indptr, b.indptr)
            and np.array_equal(a.indices, b.indices)
            and np.array_equal(a.data, b.data)
        )


def _add_rows(
    highs: hp.Highs, matrix: sparse.csr_matrix, rhs: np.ndarray, equalities: int = 0
) -> None:
    if not len(rhs):
        return
    if not np.isfinite(matrix.data).all():
        raise SolverError("nonfinite HiGHS matrix coefficient")
    lower = np.full(len(rhs), -np.inf)
    lower[:equalities] = rhs[:equalities]
    status = highs.addRows(
        len(rhs), lower, rhs, matrix.nnz, matrix.indptr, matrix.indices, matrix.data
    )
    if status == hp.HighsStatus.kWarning:
        raise SolverError(
            "HiGHS addRows warning, check for small coefficients and rescale the LP"
        )
    _check(status, "addRows")


class PersistentHighs:
    """One native solver per compiled model. A failed edit invalidates it."""

    def __init__(self) -> None:
        self.stats = HighsStats()
        self._base: cp.Problem | None = None
        self._lp: _LP | None = None
        self._highs: hp.Highs | None = None
        self._cuts: tuple[Scenario, ...] = ()
        self._options: dict = {}
        self._mapping: tuple[Any, list] | None = None
        self.bound_violation = 0.0

    def begin(self, opts: dict, warm_start: bool) -> None:
        self.stats = HighsStats()
        # Parameters can change between calls. Within a call, separation
        # only appends rows unless the permanent master itself changes.
        self._mapping = None
        if not warm_start or opts != self._options:
            self._highs = None
        self._options = opts

    def _build(self, lp: _LP) -> None:
        highs = hp.Highs()
        for name, value in self._options.items():
            _check(highs.setOptionValue(name, value), f"setting {name!r}")
        self._bound_limit = highs.getOptionValue("infinite_bound")[1]
        self._cost_limit = highs.getOptionValue("infinite_cost")[1]
        self._time_limit = highs.getOptionValue("time_limit")[1]
        self._validate(lp)
        _check(
            highs.addCols(lp.costs.size, lp.costs, lp.lower, lp.upper, 0, [], [], []),
            "addCols",
        )
        _add_rows(highs, lp.matrix, lp.rhs, lp.equalities)
        self._cuts = ()
        self._highs = highs
        self.stats = replace(self.stats, builds=self.stats.builds + 1)

    def _validate(self, lp: _LP) -> None:
        if not (np.abs(lp.costs) < self._cost_limit).all():
            raise SolverError("cost outside the finite HiGHS range, rescale the LP")
        _check_bounds(lp.rhs, self._bound_limit)
        _check_bounds(lp.lower, self._bound_limit, infinity=-np.inf)
        _check_bounds(lp.upper, self._bound_limit, infinity=np.inf)

    def _update(self, lp: _LP) -> None:
        old, highs = self._lp, self._highs
        self._validate(lp)
        costs = np.flatnonzero(lp.costs != old.costs)
        cols = np.flatnonzero((lp.lower != old.lower) | (lp.upper != old.upper))
        rows = np.flatnonzero(lp.rhs != old.rhs)
        if costs.size:
            _check(
                highs.changeColsCost(len(costs), costs, lp.costs[costs]),
                "changeColsCost",
            )
        if cols.size:
            _check(
                highs.changeColsBounds(len(cols), cols, lp.lower[cols], lp.upper[cols]),
                "changeColsBounds",
            )
        if rows.size:
            upper = lp.rhs[rows]
            lower = np.where(rows < lp.equalities, upper, -np.inf)
            _check(
                highs.changeRowsBounds(len(rows), rows, lower, upper),
                "changeRowsBounds",
            )
        s = self.stats
        self.stats = replace(
            s,
            costs_updated=s.costs_updated + len(costs),
            row_bounds_updated=s.row_bounds_updated + len(rows),
            column_bounds_updated=s.column_bounds_updated + len(cols),
        )

    def _sync_cuts(self, cuts: tuple[Scenario, ...]) -> None:
        if cuts == self._cuts:
            return
        lp = self._lp
        keep = set(cuts)
        removed = [
            i + len(lp.rhs) for i, cut in enumerate(self._cuts) if cut not in keep
        ]
        retained = len(self._cuts) - len(removed)
        if tuple(c for c in self._cuts if c in keep) != cuts[:retained]:
            raise SolverError("unexpected change in retained scenario order")
        if removed:
            _check(self._highs.deleteRows(len(removed), removed), "deleteRows")
        new = cuts[retained:]
        if new:
            if lp.x_start is None:
                raise SolverError("cannot map native scenario cuts to decision columns")
            rows = sparse.vstack([c.row[0] for c in new], format="csr")
            # Embed the decision block without allocating zero columns.
            matrix = sparse.csr_matrix(
                (rows.data, rows.indices + lp.x_start, rows.indptr),
                shape=(len(new), len(lp.costs)),
            )
            rhs = np.array([c.row[1] for c in new])
            _check_bounds(rhs, self._bound_limit)
            _add_rows(self._highs, matrix, rhs)
        self._cuts = cuts
        self.stats = replace(
            self.stats,
            cuts_appended=self.stats.cuts_appended + len(new),
            cuts_deleted=self.stats.cuts_deleted + len(removed),
        )

    def solve(
        self, problem: cp.Problem, x: cp.Variable, pool: dict[int, Scenario]
    ) -> float:
        try:
            return self._solve(problem, x, pool)
        except BaseException as exc:
            # No partial native changes may survive a failed update or solve.
            self._highs = None
            if not isinstance(exc, Exception) or isinstance(
                exc, (SolverError, cp.error.ParameterError)
            ):
                raise
            raise SolverError(f"persistent HiGHS: {exc}") from exc

    def _solve(
        self, problem: cp.Problem, x: cp.Variable, pool: dict[int, Scenario]
    ) -> float:
        dynamic = {i: cut for i, cut in pool.items() if cut.row is not None}
        constraints = problem.constraints
        permanent = [c for i, c in enumerate(constraints) if i not in dynamic]
        # Cut pruning and insertion preserve permanent constraint identities.
        if (
            self._base is None
            or problem.objective is not self._base.objective
            or [c.id for c in permanent] != [c.id for c in self._base.constraints]
        ):
            self._base = (
                cp.Problem(problem.objective, permanent) if dynamic else problem
            )
            self._highs = None
            self._mapping = None
        if self._mapping is None:
            for param in self._base.parameters():
                if param.value is None:
                    raise cp.error.ParameterError(f"missing value for {param.name()}")
            data, chain, inverse = self._base.get_problem_data(cp.HIGHS)
            lp = _LP.from_data(data, x)
            if self._highs is not None and lp.same_matrix(self._lp):
                self._update(lp)
            else:
                self._highs = None
            self._lp = lp
            self._mapping = chain, inverse
        if self._highs is None:
            self._build(self._lp)
        else:
            self.stats = replace(self.stats, reuses=self.stats.reuses + 1)
        self._sync_cuts(tuple(dynamic.values()))
        return self._run(problem, *self._mapping, list(dynamic))

    def _run(
        self, problem: cp.Problem, chain: Any, inverse: list, dynamic: list[int]
    ) -> float:
        lp = self._lp
        highs = self._highs
        before = highs.getRunTime()
        # HiGHS compares time_limit to its cumulative run clock. Match a
        # fresh CVXPY solve by granting the requested limit to each master.
        if before and isfinite(self._time_limit):
            _check(
                highs.setOptionValue("time_limit", before + self._time_limit),
                "setting time_limit",
            )
        rc = highs.run()
        # HiGHS reports cumulative time across runs on this instance.
        elapsed = highs.getRunTime() - before
        status = highs.getModelStatus()
        if status not in (
            hp.HighsModelStatus.kOptimal,
            hp.HighsModelStatus.kInfeasible,
            hp.HighsModelStatus.kUnbounded,
            hp.HighsModelStatus.kUnboundedOrInfeasible,
        ):
            raise SolverError(f"HiGHS returned {status.name} ({rc.name})")
        _check(rc, "run")
        solution = highs.getSolution()
        result = dict(
            solution=solution,
            info=highs.getInfo(),
            model_status=status.name,
            run_time=elapsed,
        )
        if status == hp.HighsModelStatus.kInfeasible:
            result["dual_ray"] = highs.getDualRay()
        # CVXPY inverts only permanent rows. Unpack onto the public master
        # so its objective, variables, constraints and solver_stats stay current.
        if status == hp.HighsModelStatus.kOptimal:
            if (
                not solution.value_valid
                or not solution.dual_valid
                or not result["info"].valid
            ):
                raise SolverError("HiGHS did not return valid primal and dual values")
            # Variable domains need not appear in problem.constraints.
            primal = np.asarray(solution.col_value)
            if not np.all(np.isfinite(primal)):
                raise SolverError("HiGHS returned a nonfinite primal solution")
            self.bound_violation = max(
                0.0, float(np.max(lp.lower - primal)), float(np.max(primal - lp.upper))
            )
            duals = -np.asarray(solution.row_dual[len(lp.rhs) :])
        problem.unpack_results(result, chain, inverse)
        if status == hp.HighsModelStatus.kOptimal:
            constraints = problem.constraints
            for index, dual in zip(dynamic, duals, strict=True):
                constraint = constraints[index]
                constraint.save_dual_value(dual)
                problem.solution.dual_vars[constraint.id] = dual
        return problem.value
