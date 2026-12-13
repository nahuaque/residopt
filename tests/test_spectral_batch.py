"""Batching changes CVXPY assembly while keeping per-atom contracts."""

from dataclasses import replace
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    CalibratedSelector,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    RobustSolveError,
    SpectralProfile,
    Strategy,
    StrategyDecision,
    WorkloadEstimate,
)


def bound(name, d, p=1, **changes):
    atom = QuadraticEllipsoidAtom(
        name,
        np.eye(d),
        1,
        np.zeros((d, d)),
        np.eye(d, p),
        np.zeros(d),
        np.zeros(p),
        0,
        np.zeros(p),
        1,
    )
    return replace(atom, **changes)


def test_independent_spectral_blocks_with_different_sizes_and_singular_margins():
    # Distinct epigraph variables expose any cross-subsidy between groups.
    atoms = []
    for i, (diag, linear) in enumerate(
        (([2, 8, 8], [2, 0, 0]), ([-2, -2], [1, 0]), ([0] * 5, [3, 4, 0, 0, 0]))
    ):
        d = len(diag)
        C = np.eye(d) + 0.1 * np.triu(np.ones((d, d)), 1)
        atoms.append(
            bound(
                f"q{i}",
                d,
                3,
                C=2 * C,
                rho=2,
                H=C.T @ np.diag(diag) @ C,
                S=np.zeros((d, 3)),
                s0=C.T @ linear,
                g=np.eye(3)[i],
                r0=0.1 * i,
                h=0.01 * i,
            )
        )
    x = cp.Variable(3)
    model = ResidualCompiler().compile_problem(x=x, objective=cp.sum(x), atoms=atoms)
    assert model.spectral_batches == (("q0", "q1", "q2"),)
    assert len(model.constraints) == 3
    assert [d.cone_score for d in model.decisions] == [32, 22, 52]
    dims = model.problem.get_problem_data("CLARABEL")[0]["dims"]
    assert (dims.zero, dims.nonneg, dims.soc, dims.psd) == (10, 6, [3] * 10, [])
    model.solve(solver="CLARABEL")
    np.testing.assert_allclose(x.value, [4 + 1 / 3, 0.34, 5.18], atol=1e-6)
    assert model.exact_certificates
    assert [c.atom_id for c in model.solve_report.checks] == ["q0", "q1", "q2"]
    assert len(model.variables) == 10
    for a in atoms:
        assert model.variables[a.atom_id + "_rotated"].shape == (
            a.uncertainty_dimension,
        )
    reference = ResidualCompiler(batch_spectral=False).compile_problem(
        x=x, objective=cp.sum(x), atoms=atoms
    )
    assert not reference.spectral_batches
    assert [c.output for c in reference.certificates] == ["SDP", "SDP", "SOCP"]
    assert reference.solve(solver="CLARABEL") == pytest.approx(
        model.problem.value, abs=1e-6
    )


def test_batch_filters_by_policy_and_preserves_overrides_and_fallbacks():
    class Custom(QuadraticEllipsoidAtom):
        pass

    custom = Custom(**bound("custom", 4).__getstate__())
    atoms = [
        bound("a", 2),
        bound("pinned", 2, formulation="sdp"),
        custom,
        bound("large", 8),
        bound("guarded", 2, H=np.eye(2) * 1e9),
        bound("b", 4),
    ]
    x = cp.Variable(1)
    with patch.object(custom, "compile", wraps=custom.compile) as compile_custom:
        model = ResidualCompiler(max_cone_score=42).compile_problem(
            x=x, objective=cp.sum_squares(x), atoms=atoms
        )
    compile_custom.assert_called_once_with(x)
    assert model.spectral_batches == (("a", "b"),)
    assert [c.output for c in model.certificates] == [
        "SOCP",
        "SDP",
        "SOCP",
        "SOCP",
        "SDP",
        "SOCP",
    ]
    assert model.oracle_atoms == [atoms[3]]
    assert "_quadratic_ball" not in vars(atoms[3])
    assert "_quadratic_ball" not in vars(atoms[4])
    with pytest.raises(ValueError, match="unique"):
        xx = cp.Variable(1, name="a_rotated")
        ResidualCompiler().compile_problem(x=xx, objective=xx[0], atoms=atoms)
    with pytest.raises(ValueError, match="batch_spectral"):
        ResidualCompiler(batch_spectral=1)


def test_screened_single_survivor_keeps_planned_cones_and_verifies_inactive_atom():
    x = cp.Variable(1)
    target = cp.Parameter(value=2.0)
    atoms = [bound("a", 2), bound("b", 3, S=-np.eye(3, 1), s0=[2, 0, 0], h=1.5)]
    model = ResidualCompiler().compile_screened_problem(
        x=x, objective=cp.sum_squares(x - target), atoms=atoms, solver="CLARABEL"
    )
    assert not model.spectral_batches
    assert [c.output for c in model.certificates] == ["SOCP", "SOCP"]
    assert model.oracle_atoms == [atoms[1]]
    assert model.solve(solver="CLARABEL") == pytest.approx(1, abs=1e-6)
    target.value = -2
    assert model.solve(solver="CLARABEL") == pytest.approx(6.25, abs=1e-5)
    assert model.solve_report.cuts_added and len(model.solve_report.checks) == 2


def test_recovery_batches_only_permitted_atoms_and_publishes_atomically():
    def defer(desc, context):
        return StrategyDecision(Strategy.ORACLE, "defer", desc.cost.cone_score, None)

    x = cp.Variable(1)
    atoms = [bound("a", 2), bound("b", 4), bound("over", 8, h=3)]
    model = ResidualCompiler(
        strategy_selector=defer, max_cone_score=42
    ).compile_problem(x=x, objective=-x[0], atoms=atoms)
    assert all("_quadratic_ball" not in vars(a) for a in atoms)
    original = model.problem
    with patch(
        "residopt.compiler._spectral_batch", side_effect=ValueError("broken batch")
    ):
        with pytest.raises(RobustSolveError, match="broken batch"):
            model.solve(solver="CLARABEL")
    assert model.problem is original and not model.spectral_batches
    assert len(model.variables) == 1
    assert model.solve(solver="CLARABEL") == pytest.approx(-1, abs=1e-6)
    assert model.spectral_batches == (("a", "b"),)
    assert model.solve_report.recovered_atoms == ("a", "b")
    assert model.oracle_atoms == [atoms[-1]]
    assert len(model.solve_report.checks) == 3


PROFILE = SpectralProfile(
    solver="CLARABEL",
    robust_tolerance=1e-6,
    decision_dimension=1,
    spectral_dimensions=(2, 3),
    timings=WorkloadEstimate(30, 0.02, 0.013, 0.04, 0.003),
)


@pytest.mark.parametrize(
    "solves, later, expected",
    [
        (2, 0.003, Strategy.COMPILE),
        (30, 0.003, Strategy.ORACLE),
        (30, 0.012, Strategy.COMPILE),
    ],
)
def test_local_costs_charge_startup_once_and_reflect_update_costs(
    solves, later, expected
):
    x = cp.Variable(1)
    target = cp.Parameter(value=2.0)
    profile = replace(PROFILE, timings=replace(PROFILE.timings, oracle_later=later))
    compiler = ResidualCompiler(
        strategy_selector=CalibratedSelector(spectral_profile=profile),
        expected_resolves=solves,
    )
    model = compiler.compile_problem(
        x=x,
        objective=cp.sum_squares(x - target),
        atoms=[bound("a", 2), bound("b", 3, h=1.5)],
        solver="CLARABEL",
        robust_tolerance=1e-6,
    )
    for d in model.decisions:
        assert d.strategy is expected and "local spectral profile" in d.reason
        assert d.workload_estimate == replace(profile.timings, expected_resolves=solves)
    for value in (2, 2.01):
        target.value = value
        model.solve(solver="CLARABEL", robust_tolerance=1e-6)
        assert (
            model.solve_report.robust_feasible and len(model.solve_report.checks) == 2
        )
    assert bool(model.solve_report.cuts_retained) == (expected is Strategy.ORACLE)


@pytest.mark.parametrize(
    "changes",
    [
        {"solver": "SCS"},
        {"robust_tolerance": 1e-5},
        {"decision_dimension": 2},
        {"spectral_dimensions": (3, 2)},
        {"spectral_dimensions": (2,)},
        {"timings": replace(PROFILE.timings, expected_resolves=29)},
    ],
)
def test_mismatched_profiles_fall_back(changes):
    selector = CalibratedSelector(spectral_profile=replace(PROFILE, **changes))
    x = cp.Variable(1)
    model = ResidualCompiler(
        strategy_selector=selector, expected_resolves=30
    ).compile_problem(
        x=x,
        objective=x[0],
        atoms=[bound("a", 2), bound("b", 3)],
        solver="CLARABEL",
        robust_tolerance=1e-6,
    )
    assert all(d.workload_estimate is None for d in model.decisions)


@pytest.mark.parametrize("mode", ["screened", "unbounded", "individual", "cap", "sdp"])
def test_whole_workload_profile_requires_every_atom_and_no_screening(mode):
    x = cp.Variable(1)
    compiler = ResidualCompiler(
        strategy_selector=CalibratedSelector(spectral_profile=PROFILE),
        expected_resolves=30,
        batch_spectral=mode != "individual",
        max_cone_score=22 if mode == "cap" else None,
    )
    compile_model = (
        compiler.compile_screened_problem
        if mode in ("screened", "unbounded")
        else compiler.compile_problem
    )
    model = compile_model(
        x=x,
        objective=-x[0] if mode == "unbounded" else cp.sum_squares(x - 2),
        atoms=[
            bound("a", 2, formulation="socp"),
            bound("b", 3, formulation="sdp" if mode == "sdp" else "socp"),
        ],
        solver="CLARABEL",
        robust_tolerance=1e-6,
    )
    assert all(d.workload_estimate is None for d in model.decisions)
    assert model.decisions[0].strategy is Strategy.COMPILE
    assert model.is_fully_compiled == (mode != "cap")


def test_profile_aggregates_only_equal_horizons():
    def profile(*trials):
        return SpectralProfile.from_trials(
            solver=PROFILE.solver,
            decision_dimension=PROFILE.decision_dimension,
            spectral_dimensions=PROFILE.spectral_dimensions,
            robust_tolerance=PROFILE.robust_tolerance,
            trials=trials,
        )

    sample = PROFILE.timings
    assert profile(sample, sample, replace(sample, compiled_first=1)) == PROFILE
    with pytest.raises(ValueError, match="same length"):
        profile(sample, replace(sample, expected_resolves=20))
    with pytest.raises(ValueError, match="same length"):
        profile()


@pytest.mark.parametrize(
    "changes",
    [
        {"solver": ""},
        {"spectral_dimensions": ()},
        {"spectral_dimensions": (0, 2)},
        {"decision_dimension": False},
        {"robust_tolerance": 0},
        {"timings": replace(PROFILE.timings, expected_resolves=1)},
        {"timings": replace(PROFILE.timings, oracle_later=np.nan)},
        {"timings": replace(PROFILE.timings, compiled_first=-1)},
    ],
)
def test_invalid_local_profiles_are_rejected(changes):
    with pytest.raises(ValueError):
        replace(PROFILE, **changes)
