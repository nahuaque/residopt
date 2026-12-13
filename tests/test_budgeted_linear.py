"""One-sided, coordinate-sparse uncertainty with signed nominal decisions."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import pickle
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

from residopt import BudgetedLinearAtom, BudgetSupportAtom, ResidualCompiler


@pytest.mark.parametrize("budget", [0.0, 0.3, 1, 1.5, 2.7, 4, 8])
def test_oracle_and_cut_agree_with_full_primal_lp(budget):
    rng = np.random.default_rng(42)
    a = rng.normal(size=7)
    delta = np.array([0, -2, 0, 1.5, 0.25, 0, -1.0])
    atom = BudgetedLinearAtom("machine", a, delta, budget, 0.3)
    dense = BudgetSupportAtom("dense", budget, np.diag(delta), np.zeros(7), -a, 0.3)
    assert atom.uncertainty_dimension == 4
    x = cp.Variable(7)
    for value in rng.normal(size=(5, 7)):
        ref = linprog(
            -delta * value, A_ub=np.ones((1, 7)), b_ub=[budget], bounds=(0, 1)
        )
        assert ref.success
        expected = a @ value - ref.fun - 0.3
        result = atom.oracle(value)
        assert result.residual == pytest.approx(expected, abs=1e-12)
        assert expected - 1e-13 <= result.upper_bound <= expected + 1e-12
        assert result.residual == pytest.approx(dense.oracle(value).residual)
        assert result.point.shape == (4,)
        assert np.all((0 <= result.point) & (result.point <= 1))
        assert result.point.sum() <= budget + 1e-14
        x.value = value
        assert atom.scenario_cut(x, result.point).expr.value == pytest.approx(expected)
        with pytest.raises(ValueError):
            result.point.setflags(write=True)


def test_ties_resolve_in_column_order_and_sparse_sources_are_detached():
    # Unsorted, repeated entries, a cancellation and an explicit zero.
    v = sparse.coo_matrix(
        ([1, 0, 3, -2, 2, 2, 2], ([0] * 7, [4, 0, 4, 0, 0, 3, 1])), shape=(1, 6)
    )
    nominal = sparse.csr_array([5, 0, 0, 0, 0, 0])
    a = BudgetedLinearAtom("a", nominal, v, 1.25, 5)
    v.data[:] = 0
    nominal.data[:] = 0
    np.testing.assert_array_equal(a.deviations.indices, [1, 3, 4])
    np.testing.assert_array_equal(a.deviations.data, [2, 2, 4])
    value = np.ones(6)
    for clone in (a, deepcopy(a), pickle.loads(pickle.dumps(a)), replace(a, rhs=5)):
        np.testing.assert_array_equal(clone.worst_case_point(value), [0.25, 0, 1])
        assert clone.residual_value(value) == pytest.approx(4.5)
        for row in (clone.nominal, clone.deviations):
            for array in (row.indices, row.data):
                with pytest.raises(ValueError):
                    array.setflags(write=True)
        with pytest.raises(FrozenInstanceError):
            clone.deviations.size = 3
        with pytest.raises(FrozenInstanceError):
            clone.rhs = -10
    assert replace(a, budget=2).residual_value(value) == pytest.approx(6)


def test_sparse_duplicates_are_combined_in_floating_point():
    v = sparse.coo_matrix(
        (np.array([100, 100], dtype=np.int8), ([0, 0], [1, 1])), shape=(1, 3)
    )
    a = BudgetedLinearAtom("a", v, v, 1, 0)
    assert a.oracle([0, 1, 0]).residual == 400
    assert v.nnz == 2


def test_wide_rows_do_not_densify_or_allocate_a_diagonal():
    size = 100_000
    row = sparse.csr_matrix(([1.0, -2.0], [1, size - 1], [0, 2]), shape=(1, size))
    with (
        patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError),
        patch("numpy.diag", side_effect=AssertionError),
    ):
        a = BudgetedLinearAtom("wide", row, row, 1, 1)
        x = cp.Variable(size)
        model = ResidualCompiler().compile_problem(
            x=x, objective=x[0], atoms=[a, replace(a, atom_id="second")]
        )
        assert a.uncertainty_dimension == 2
        assert model.variables["wide_p"].shape == (2,)
        assert len(model.problem.variables()) == 3
        assert a.oracle(np.ones(size)).residual == pytest.approx(-1)
    assert model.budget_batches == (("wide", "second"),)


def test_unrelated_columns_do_not_inflate_sparse_rounding_bound():
    v = sparse.csr_matrix(([1e5], [0], [0, 1]), shape=(1, 100_000))
    a = BudgetedLinearAtom("a", v, v, 1, 2e5)
    result = a.oracle(np.ones(100_000))
    assert result.residual == 0
    assert 0 < result.upper_bound < 1e-8


@pytest.mark.parametrize("budget,deviations", [(2, [0.0, 0.0]), (0, [1.0, 2.0])])
@pytest.mark.parametrize("cap", [None, 0])
def test_deterministic_rows_still_checked_and_cut(budget, deviations, cap):
    a = BudgetedLinearAtom("upper", [1, 0], deviations, budget, 1)
    b = replace(a, atom_id="other", nominal=[0, 1], rhs=2)
    assert a.describe().cost.cone_score == 1
    assert not a.compile(cp.Variable(2)).variables
    x = cp.Variable(2)
    model = ResidualCompiler(max_cone_score=cap).compile_problem(
        x=x, objective=-cp.sum(x), atoms=[a, b], base_constraints=[x <= 3]
    )
    assert len(model.variables) == 1
    assert model.solve(solver="HIGHS") == pytest.approx(-3)
    assert model.solve_report.cuts_added == (2 if cap == 0 else 0)
    assert model.solve_report.robust_feasible
    assert model.solve_report.max_residual <= 1e-6


@pytest.mark.parametrize(
    "change",
    [
        dict(atom_id=""),
        dict(budget=-1),
        dict(budget=np.inf),
        dict(rhs=np.nan),
        dict(deviations=[2]),
        dict(deviations=[np.inf, 0]),
        dict(nominal=[0j, 1]),
        dict(nominal=sparse.csr_matrix([[1, np.nan]])),
        dict(nominal=sparse.csr_matrix([[1j, 0]])),
        dict(deviations=sparse.csr_matrix([[1], [0]])),
        dict(deviations=np.zeros((1, 2))),
        dict(nominal=[]),
        dict(oracle_calls_estimate=0),
        dict(oracle_tolerance=0),
    ],
)
def test_invalid_coefficients_and_options(change):
    with pytest.raises(ValueError):
        replace(BudgetedLinearAtom("a", [0, 0], [1, 1], 1, 1), **change)


def test_cut_and_decision_validation():
    a = BudgetedLinearAtom("a", [1, 2, 3], [1, 0, 3], 0.5, 4)
    for point in ([-1, 0], [1.1, 0], [0.5, 0.1], [0, 0, 0], [np.nan, 0], []):
        with pytest.raises(ValueError):
            a.scenario_cut(cp.Variable(3), point)
    for value in ([1, 2], [1, 2, np.nan], np.ones((3, 1))):
        with pytest.raises(ValueError):
            a.oracle(value)
    with pytest.raises(ValueError):
        a.compile(cp.Variable((3, 1)))
    with pytest.raises(ValueError):
        a.compile(cp.square(cp.Variable(3)))
    with pytest.raises(ValueError):
        a.oracle([1, 1, 1], tolerance=-1)
