"""The two exact counterparts must enforce the same original inequality."""

from dataclasses import replace
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    CertificateLabel,
    CostEstimate,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)


def bound(d=4, **changes):
    # The worst case is |x|, independently of the dimension.
    return replace(
        QuadraticEllipsoidAtom(
            "q",
            np.eye(d),
            1,
            np.zeros((d, d)),
            np.eye(d, 1),
            np.zeros(d),
            [0],
            0,
            [0],
            1,
        ),
        **changes,
    )


def minimum(atom, formulation):
    atom = replace(atom, formulation=formulation)
    x = cp.Variable(len(atom.g))
    model = ResidualCompiler().compile_problem(x=x, objective=x[-1], atoms=[atom])
    value = model.solve(
        solver="CLARABEL",
        robust_tolerance=1e-6,
        tol_gap_abs=1e-9,
        tol_gap_rel=1e-9,
        tol_feas=1e-9,
    )
    assert model.exact_certificates and model.solve_report.robust_feasible
    assert model.solve_report.master_status == cp.OPTIMAL
    assert model.solve_report.checks[0].upper_bound == pytest.approx(0, abs=1e-6)
    return value


@pytest.mark.parametrize(
    "diagonal,linear,expected",
    [
        ([2, 8], [2, 0], 4 + 1 / 3),
        ([2, 8, 8], [2, 0, 0], 4 + 1 / 3),
        ([-2, -2], [1, 0], 0.25),
        ([-2, 0], [1, 0], 0.25),
        ([-2, -2], [0, 0], 0),
        ([0, 0], [3, 4], 5),
        ([-2, 2], [0, 0], 1),
        ([0, 0], [0, 0], 0),
    ],
)
def test_singular_boundaries_repeated_eigenvalues_and_interior_maxima(
    diagonal, linear, expected
):
    d = len(diagonal)
    atom = bound(
        d,
        H=np.diag(diagonal),
        S=np.zeros((d, 1)),
        s0=linear,
        r=[0.1],
        r0=0.3,
        g=[1.1],
        h=0.1,
    )
    for formulation in ("sdp", "socp"):
        assert minimum(atom, formulation) == pytest.approx(expected + 0.2, abs=1e-6)


@pytest.mark.parametrize("scale", [1e-160, 1, 1e160])
def test_general_affine_terms_and_scaled_nondiagonal_ellipsoid(scale):
    rng = np.random.default_rng(42)
    d = 6
    C = np.eye(d) + 0.15 * rng.normal(size=(d, d))
    H = rng.normal(size=(d, d))
    # Minimize a free epigraph coordinate over two other decision coordinates.
    atom = bound(
        d,
        C=C * scale,
        rho=0.7 * scale,
        H=(H + H.T) / 2,
        S=np.column_stack([rng.normal(size=(d, 2)), np.zeros(d)]),
        s0=rng.normal(size=d),
        r=[0.02, -0.01, 0.1],
        r0=0.3,
        g=[0, 0.1, 1.1],
        h=0.1,
    )
    assert atom.describe().certificate.output == "SOCP"
    assert minimum(atom, "auto") == pytest.approx(minimum(atom, "sdp"), abs=1e-6)


def test_description_matches_emission_and_eigenpairs_are_shared_with_verification():
    with patch.object(np.linalg, "eigh", wraps=np.linalg.eigh) as eigen:
        atom = bound()
        desc = atom.describe()
        assert eigen.call_count == 0
        assert desc.cost == CostEstimate(
            linear_equalities=4, linear_inequalities=2, soc_cones=(3,) * 4
        )
        assert desc.cost.cone_score == 42
        assert desc.certificate.template == "spectral_quadratic_ellipsoid_socp"
        assert desc.certificate.label is CertificateLabel.EXACT
        x = cp.Variable(1)
        compiled = atom.compile(x)
        assert compiled.certificate == desc.certificate
        assert set(compiled.variables) == {"q_lambda", "q_rotated", "q_weights"}
        problem = cp.Problem(cp.Minimize(x[0]), compiled.constraints)
        dims = problem.get_problem_data("CLARABEL")[0]["dims"]
        assert (dims.zero, dims.nonneg, dims.psd, dims.soc) == (4, 2, [], [3] * 4)
        atom.oracle([0.25])
        atom.compile(x)
        assert eigen.call_count == 1


def test_formulation_choice_precedes_policy_and_coexists_with_sdp():
    small = bound(2)
    assert small.describe().certificate.output == "SDP"
    assert replace(small, formulation="socp").describe().certificate.output == "SOCP"
    atom = bound()
    sdp = replace(atom, atom_id="s", formulation="sdp")
    assert sdp.describe().cost.cone_score == 126
    x = cp.Variable(1)
    model = ResidualCompiler(max_cone_score=42).compile_problem(
        x=x, objective=cp.sum_squares(x - 2), atoms=[atom, sdp]
    )
    assert [c.strategy for c in model.certificates] == [
        Strategy.COMPILE,
        Strategy.ORACLE,
    ]
    assert "_quadratic_ball" not in vars(sdp)
    assert model.solve(solver="CLARABEL") == pytest.approx(1, abs=1e-6)
    assert len(model.solve_report.checks) == 2
    with pytest.raises(ValueError, match="formulation"):
        replace(atom, formulation="unsafe")


@pytest.mark.parametrize("cap", [41, 42])
def test_unbounded_recovery_keeps_the_planned_spectral_formulation_and_cap(cap):
    def defer(desc, context):
        return StrategyDecision(Strategy.ORACLE, "defer", desc.cost.cone_score, None)

    x = cp.Variable(1)
    atom = bound()
    model = ResidualCompiler(
        strategy_selector=defer, max_cone_score=cap
    ).compile_problem(x=x, objective=-x[0], atoms=[atom])
    assert "_quadratic_ball" not in vars(atom)
    if cap < 42:
        with pytest.raises(RobustSolveError) as exc:
            model.solve(solver="CLARABEL")
        assert exc.value.report.status == "master_unbounded"
        assert not exc.value.report.recovered_atoms
    else:
        assert model.solve(solver="CLARABEL") == pytest.approx(-1, abs=1e-6)
        assert model.solve_report.recovered_atoms == ("q",)
        assert model.certificates[0].output == "SOCP"
        assert model.decisions[0].cone_score == 42
        assert model.solve_report.checks[0].upper_bound <= 1e-5


def test_unsafe_scaling_falls_back_and_explicit_spectral_fails_closed():
    cancellation = bound(
        C=3 * np.eye(4),
        H=-9 * np.eye(4),
        S=1e16 * np.eye(4, 1),
        s0=[-9999999999999998.0, 0, 0, 0],
        h=0.215,
    )
    # Transforming S and s0 separately gives 0.5 instead of 2/3 and
    # incorrectly makes x=1 feasible.
    assert cancellation.oracle([1]).residual == pytest.approx(2 / 9 - 0.215)
    for atom in (
        cancellation,
        bound(C=np.diag([1e-7, 1, 1, 1])),
        bound(H=np.eye(4) * 1e10),
    ):
        cert = atom.describe().certificate
        assert cert.output == "SDP" and cert.metadata["formulation_reason"]
        assert atom.compile(cp.Variable(1)).certificate == cert
        with pytest.raises(ValueError, match="cannot use spectral SOCP"):
            replace(atom, formulation="socp")
