import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    BudgetSupportAtom,
    CertificateLabel,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
    ResidualCertificate,
    ResidualCompiler,
    required_inner_tolerance,
)


def make_atom(kind="ellipsoid", **changes):
    fields = dict(atom_id="a", S=np.eye(2), s0=np.zeros(2), g=np.zeros(2), h=1.0)
    if kind == "budget":
        fields["Gamma"] = 1.0
        cls = BudgetSupportAtom
    else:
        fields.update(C=np.eye(2), rho=1.0)
        cls = EllipsoidSupportAtom
        if kind == "quadratic":
            cls = QuadraticEllipsoidAtom
            fields.update(H=np.eye(2), r=np.zeros(2), r0=0.0)
    fields.update(changes)
    return cls(**fields)


@pytest.mark.parametrize("kind", ["ellipsoid", "budget", "quadratic"])
@pytest.mark.parametrize("field", ["S", "s0", "g", "h"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_atom_inputs_are_rejected(kind, field, bad):
    shapes = {"S": (2, 2), "s0": (2,), "g": (2,), "h": ()}
    with pytest.raises(ValueError, match="finite"):
        make_atom(kind, **{field: np.full(shapes[field], bad)})


@pytest.mark.parametrize(
    "kind,field",
    [
        ("ellipsoid", "rho"),
        ("budget", "Gamma"),
        ("quadratic", "r0"),
        ("quadratic", "H"),
        ("quadratic", "r"),
        ("ellipsoid", "C"),
    ],
)
def test_other_nonfinite_fields_are_rejected(kind, field):
    shapes = {"C": (2, 2), "H": (2, 2), "r": (2,)}
    with pytest.raises(ValueError, match="finite"):
        make_atom(kind, **{field: np.full(shapes.get(field, ()), np.nan)})


@pytest.mark.parametrize("kind", ["ellipsoid", "budget", "quadratic"])
@pytest.mark.parametrize("shape", [(2, 1), (1, 2), (3,), ()])
def test_compilation_rejects_broadcasting_and_wrong_decision_dimensions(kind, shape):
    atom = make_atom(kind)
    with pytest.raises(ValueError, match="shape"):
        atom.compile(cp.Variable(shape))
    with pytest.raises(ValueError):
        ResidualCompiler(max_cone_score=0).compile_problem(
            objective=0.0, x=cp.Variable(shape), atoms=[atom]
        )


@pytest.mark.parametrize("bad", [[np.nan, 0.0], [[0.0], [0.0]], [0.0]])
def test_oracle_decision_values_are_validated(bad):
    with pytest.raises(ValueError):
        make_atom().oracle(bad)


def test_nonlinear_decision_expression_is_rejected():
    with pytest.raises(ValueError, match="affine"):
        make_atom().compile(cp.square(cp.Variable(2)))


def test_duplicate_atom_ids_are_rejected():
    x = cp.Variable(2)
    with pytest.raises(ValueError, match="duplicate atom_id"):
        ResidualCompiler().compile_problem(
            objective=cp.sum_squares(x), x=x, atoms=[make_atom(), make_atom()]
        )


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_invalid_tolerances_are_rejected(bad):
    with pytest.raises(ValueError):
        required_inner_tolerance(bad)
    with pytest.raises(ValueError):
        make_atom(oracle_tolerance=bad)


def test_tolerance_safety_factor_cannot_loosen_the_bound():
    with pytest.raises(ValueError, match="at least 1"):
        required_inner_tolerance(1e-5, safety_factor=0.5)


def test_relaxation_requires_a_named_model_and_is_not_original_conservativeness():
    args = dict(
        atom_id="r",
        label=CertificateLabel.RELAXATION,
        template="custom",
        output="LP",
        exactness_obligation="exact for a smaller uncertainty set",
    )
    with pytest.raises(ValueError, match="modified"):
        ResidualCertificate(**args)
    certificate = ResidualCertificate(**args, certified_model="smaller uncertainty set")
    assert not certificate.is_conservative
    assert CertificateLabel.RELAXATION not in ResidualCompiler().acceptable_labels
