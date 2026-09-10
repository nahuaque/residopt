from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, fields, replace
import pickle
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import BudgetSupportAtom, EllipsoidSupportAtom, QuadraticEllipsoidAtom
import residopt.atoms as atom_module


def atom_for(kind):
    fields = dict(
        atom_id="cached", S=np.eye(2), s0=np.array([0.2, -0.1]), g=np.zeros(2), h=0.0
    )
    if kind == "budget":
        return BudgetSupportAtom(Gamma=1.0, **fields)
    fields.update(C=np.array([[2.0, 0.5], [0.0, 1.0]]), rho=1.0)
    if kind == "quadratic":
        return QuadraticEllipsoidAtom(
            H=np.diag([1.0, -1.0]), r=np.zeros(2), r0=0.0, **fields
        )
    return EllipsoidSupportAtom(**fields)


@pytest.mark.parametrize("kind", ["ellipsoid", "quadratic"])
def test_preparation_is_lazy_and_reused_for_distinct_queries(kind):
    with (
        patch.object(atom_module, "lu_factor", wraps=atom_module.lu_factor) as factor,
        patch.object(np.linalg, "eigh", wraps=np.linalg.eigh) as eigen,
    ):
        atom = atom_for(kind)
        atom.describe()
        atom.compile(cp.Variable(2))
        assert factor.call_count == eigen.call_count == 0
        for x in ([0.0, 0.0], [0.1, -0.2], [1.0, 2.0]):
            result = atom.oracle(x)
            assert np.linalg.norm(atom.C @ result.point) <= atom.rho + 1e-12
            assert result.upper_bound - result.residual <= 1e-8
        assert factor.call_count == 1
        assert eigen.call_count == (1 if kind == "quadratic" else 0)


@pytest.mark.parametrize("kind", ["ellipsoid", "quadratic", "budget"])
def test_all_atom_data_is_immutable(kind):
    atom = atom_for(kind)
    atom.oracle([0.1, 0.2])
    with pytest.raises(FrozenInstanceError, match="dataclasses.replace"):
        atom.h = 1.0
    with pytest.raises(FrozenInstanceError):
        del atom.S
    for descriptor in fields(atom):
        value = getattr(atom, descriptor.name)
        if isinstance(value, np.ndarray):
            with pytest.raises(ValueError):
                value.flat[0] = 999.0
            with pytest.raises(ValueError):
                value.setflags(write=True)


@pytest.mark.parametrize("kind", ["ellipsoid", "quadratic", "budget"])
def test_replace_is_validated_and_does_not_reuse_stale_preparation(kind):
    atom = atom_for(kind)
    x = np.array([0.1, 0.2])
    original = atom.oracle(x)
    changed = replace(atom, S=3 * atom.S, s0=np.array([0.7, 0.4]), h=2.0)
    fresh = replace(atom_for(kind), S=3 * atom.S, s0=np.array([0.7, 0.4]), h=2.0)
    with patch.object(atom_module, "lu_factor", wraps=atom_module.lu_factor) as factor:
        new_result = changed.oracle(x)
        assert factor.call_count == (0 if kind == "budget" else 1)
    expected = fresh.oracle(x)
    assert new_result.residual == pytest.approx(expected.residual, abs=1e-12)
    assert new_result.upper_bound == pytest.approx(expected.upper_bound, abs=1e-12)
    assert atom.oracle(x).residual == original.residual
    with pytest.raises(ValueError, match="finite"):
        replace(atom, S=np.full((2, 2), np.nan))


def test_caller_owned_arrays_cannot_change_a_prepared_atom():
    C = np.eye(2)
    S = np.eye(2)
    atom = EllipsoidSupportAtom("e", C, 1.0, S, np.zeros(2), np.zeros(2), 0.0)
    expected = atom.oracle([3.0, 4.0])
    C[:] = 2.0
    S[:] = 0.0
    assert atom.oracle([3.0, 4.0]).residual == expected.residual == 5.0


@pytest.mark.parametrize("kind", ["ellipsoid", "quadratic", "budget"])
@pytest.mark.parametrize(
    "clone", [copy, deepcopy, lambda atom: pickle.loads(pickle.dumps(atom))]
)
def test_copies_and_serialized_atoms_keep_immutable_data_without_stale_caches(
    kind, clone
):
    atom = atom_for(kind)
    expected = atom.oracle([0.1, 0.2])
    restored = clone(atom)
    assert restored is not atom
    assert "_ellipsoid_factor" not in restored.__dict__
    assert "_quadratic_ball" not in restored.__dict__
    assert "_support_affine" not in restored.__dict__
    with pytest.raises(ValueError):
        restored.S[0, 0] = 2.0
    with pytest.raises(ValueError):
        restored.S.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        restored.h = 2.0
    actual = restored.oracle([0.1, 0.2])
    assert actual.residual == expected.residual
    assert actual.upper_bound == expected.upper_bound


def test_replacing_quadratic_geometry_recomputes_factors_and_spectrum():
    atom = atom_for("quadratic")
    x = [0.2, 0.5]
    original = atom.oracle(x)
    changed = replace(atom, C=np.diag([0.5, 2.0]), H=np.eye(2), rho=2.0)
    with (
        patch.object(atom_module, "lu_factor", wraps=atom_module.lu_factor) as factor,
        patch.object(np.linalg, "eigh", wraps=np.linalg.eigh) as eigen,
    ):
        result = changed.oracle(x)
        assert factor.call_count == eigen.call_count == 1
    from residopt.oracles import quadratic_ball_maximum

    transformed_H = (
        changed.rho**2
        * np.linalg.solve(changed.C.T, np.linalg.solve(changed.C.T, changed.H).T).T
    )
    transformed_s = changed.rho * np.linalg.solve(
        changed.C.T, changed.S @ x + changed.s0
    )
    expected = quadratic_ball_maximum(transformed_H, transformed_s, tolerance=1e-8)
    assert result.residual == pytest.approx(expected.residual, abs=1e-10)
    assert result.upper_bound == pytest.approx(expected.upper_bound, abs=1e-10)
    assert atom.oracle(x).residual == original.residual


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_prepared_quadratic_preserves_scaled_ellipsoid_support(scale):
    C = np.diag([scale, 1 / scale])
    atom = QuadraticEllipsoidAtom(
        "q", C, 1.0, 2 * C.T @ C, C.T, np.zeros(2), np.zeros(2), 0.0, np.zeros(2), 0.0
    )
    for x in ([0.0, 0.0], [3.0, 4.0], [-0.3, 0.2]):
        result = atom.oracle(x)
        expected = 1 + np.linalg.norm(x)
        assert result.residual == pytest.approx(expected, abs=1e-8)
        assert result.upper_bound >= expected - 1e-12
        assert result.upper_bound - result.residual <= 1e-8
        assert np.linalg.norm(C @ result.point) <= 1 + 1e-12
