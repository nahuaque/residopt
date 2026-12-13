"""Numerical checks across geometry, cone representations and solvers."""

from dataclasses import replace

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    CalibratedSelector,
    CostEstimate,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)


SOLVERS = [
    ("CLARABEL", dict(tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)),
    ("SCS", dict(eps=1e-8)),
]


def epigraph(shape):
    # In y = shape @ b coordinates the maximum is
    # max_{||y|| <= 1} 0.5 ||y||² + y[1] = 1.5.
    d = len(shape)
    return QuadraticEllipsoidAtom(
        "q",
        2 * shape,
        2,
        shape.T @ shape,
        np.zeros((d, 1)),
        shape[1],
        [0],
        0,
        [1],
        0,
    )


def rotated(scale):
    shape = np.eye(8)
    shape[:2, :2] = [[0.6 * scale, 0.8 * scale], [-0.8, 0.6]]
    return epigraph(shape)


@pytest.mark.parametrize("scale", [4870, 4872, 5000])
@pytest.mark.parametrize("solver,options", SOLVERS)
def test_rotated_ellipsoid_across_scale_guard(scale, solver, options):
    atom = rotated(scale)
    x = cp.Variable(1)
    model = ResidualCompiler().compile_problem(x=x, objective=x[0], atoms=[atom])
    assert model.exact_certificates
    assert model.certificates[0].output == ("SOCP" if scale == 4870 else "SDP")
    assert model.solve(
        solver=solver, robust_tolerance=1e-6, **options
    ) == pytest.approx(1.5, abs=1e-6)
    assert model.solve_report.master_status == cp.OPTIMAL
    assert model.solve_report.max_residual <= 1e-6


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_unit_ball_link_scales_the_full_affine_expression(scale):
    shape = scale * np.eye(4)
    atom = replace(epigraph(shape), S=shape[0, :, None], g=[0], h=3)
    # .5 + ||(x, 1)|| <= 3
    x = cp.Variable(1)
    model = ResidualCompiler().compile_problem(x=x, objective=-x[0], atoms=[atom])
    assert model.solve(solver="CLARABEL") == pytest.approx(-np.sqrt(5.25), abs=1e-6)
    assert model.solve_report.robust_feasible


@pytest.mark.parametrize("scale", [1e-4, 1e4])
def test_rotated_unit_ball_sdp_with_indefinite_hessian_and_variable_slope(scale):
    rng = np.random.default_rng(42)
    left, right = (np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(2))
    A = left @ np.diag(np.geomspace(scale, 1, 4)) @ right.T
    atom = replace(
        epigraph(A),
        H=A.T @ np.diag([-2, 2, 2, 2]) @ A,
        S=np.column_stack([A[0], np.zeros(4)]),
        s0=np.zeros(4),
        r=[0, 0],
        g=[0, 1],
    )
    # On the unit sphere the payload is 1 - 2 y₁² + x₀ y₁. Evaluating
    # at y₁ = 1/4 bounds the objective below by 7/8, attained at x₀ = 1.
    x = cp.Variable(2)
    model = ResidualCompiler().compile_problem(
        x=x, objective=x[1] - 0.25 * x[0], atoms=[atom]
    )
    assert model.certificates[0].template == "unit_ball_quadratic_ellipsoid_sdp"
    assert model.solve(solver="CLARABEL") == pytest.approx(7 / 8, abs=1e-6)
    assert model.solve_report.robust_feasible


def test_geometry_fallback_is_distinct_from_pinned_sdp_and_retains_guard():
    atom = rotated(5000)
    plan = atom.describe()
    assert plan.certificate.template == "unit_ball_quadratic_ellipsoid_sdp"
    assert plan.cost == CostEstimate(
        linear_equalities=8, linear_inequalities=1, psd_blocks=(9,)
    )
    assert plan.cost.cone_score == 738
    assert "_quadratic_ball" not in vars(atom)
    with pytest.raises(ValueError, match="ill-conditioned"):
        replace(atom, formulation="socp")
    pinned = replace(atom, formulation="sdp")
    assert pinned.describe().cost.cone_score == 730
    assert pinned.describe().certificate.template == "s_lemma_quadratic_ellipsoid_sdp"
    assert len(pinned.compile(cp.Variable(1)).constraints) == 1
    x = cp.Variable(1)
    compiler = ResidualCompiler(
        strategy_selector=CalibratedSelector(), expected_resolves=3
    )
    model = compiler.compile_problem(
        x=x, objective=x[0], atoms=[atom], solver="CLARABEL"
    )
    assert model.decisions[0].workload_estimate is None
    assert model.decisions[0].cone_score == plan.cost.cone_score
    assert model.certificates[0].template == plan.certificate.template
    dims = model.problem.get_problem_data("CLARABEL")[0]["dims"]
    assert (dims.zero, dims.nonneg, dims.psd, dims.soc) == (8, 1, [9], [])


@pytest.mark.parametrize("cap", [737, 738])
def test_unit_ball_sdp_recovery_respects_full_score(cap):
    def defer(desc, context):
        return StrategyDecision(Strategy.ORACLE, "defer", desc.cost.cone_score, None)

    x = cp.Variable(1)
    atom = rotated(5000)
    model = ResidualCompiler(
        max_cone_score=cap, strategy_selector=defer
    ).compile_problem(x=x, objective=x[0], atoms=[atom])
    assert "_quadratic_ball" not in vars(atom)
    if cap == 737:
        with pytest.raises(RobustSolveError) as exc:
            model.solve(solver="CLARABEL")
        assert exc.value.report.status == "master_unbounded"
        assert not exc.value.report.recovered_atoms
        assert "_quadratic_ball" not in vars(atom)
    else:
        assert model.solve(solver="CLARABEL") == pytest.approx(1.5, abs=1e-6)
        assert model.solve_report.recovered_atoms == ("q",)
        assert model.exact_certificates and not model.spectral_batches
        assert model.variables["q_u"].shape == (8,)


def test_unrepresentable_transformed_hessian_fails_explicitly():
    atom = replace(epigraph(np.eye(4)), C=1e200 * np.eye(4))
    with pytest.raises(ValueError, match="unrepresentable unit-ball Hessian"):
        atom.compile(cp.Variable(1))


def random_atoms(seed):
    rng = np.random.default_rng(seed)
    for i, d in enumerate((2, 3, 4 + seed % 5)):
        # Rotate both sides of the ellipsoid independently. Include negative,
        # repeated and zero eigenvalues of the unit-ball Hessian.
        left, right, basis = (
            np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(3)
        )
        A = left @ np.diag(np.geomspace(0.1, 2, d)) @ right.T
        D = np.diag(rng.choice([-2, 0, 1, 1, 2], size=d))
        H = basis.T @ D @ basis
        S = A.T @ rng.normal(size=(d, 2))
        yield QuadraticEllipsoidAtom(
            f"group{i}",
            A,
            1,
            A.T @ H @ A,
            np.column_stack([S, np.zeros((d, 3))]),
            A.T @ rng.normal(size=d),
            np.r_[rng.normal(size=2), 0, 0, 0],
            0.1,
            np.r_[0, 0, np.eye(3)[i]],
            0.2,
        )


@pytest.mark.parametrize("seed", range(24))
def test_random_mixed_dimensions_against_original_sdp(seed):
    atoms = list(random_atoms(seed))

    def solve(formulation, batch, solver, options):
        x = cp.Variable(5)
        model = ResidualCompiler(batch_spectral=batch).compile_problem(
            x=x,
            objective=cp.sum_squares(x[:2]) + cp.sum(x[2:]),
            atoms=[replace(a, formulation=formulation) for a in atoms],
        )
        assert model.exact_certificates
        assert [c.output for c in model.certificates] == [
            "SDP" if formulation == "sdp" else "SOCP"
        ] * 3
        assert bool(model.spectral_batches) == batch
        value = model.solve(solver=solver, robust_tolerance=1e-5, **options)
        report = model.solve_report
        assert report.robust_feasible and report.master_status == cp.OPTIMAL
        assert len(report.checks) == 3 and report.max_residual <= 1e-5
        return value

    reference = solve("sdp", False, *SOLVERS[0])
    candidates = [
        solve("socp", False, *SOLVERS[0]),
        *(solve("auto", True, *solver) for solver in SOLVERS),
    ]
    np.testing.assert_allclose(candidates, reference, rtol=0, atol=1e-6)
