from __future__ import annotations

import unittest

import cvxpy as cp
import numpy as np

from residopt import (
    BudgetSupportAtom,
    CertificateLabel,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    Strategy,
    compose_labels,
    required_inner_tolerance,
)


class ResidualAtomTests(unittest.TestCase):
    def test_ellipsoid_support_residual_matches_closed_form(self) -> None:
        atom = EllipsoidSupportAtom(
            atom_id="e",
            C=np.diag([2.0, 4.0]),
            rho=3.0,
            S=np.array([[1.0, 0.0], [0.0, -2.0]]),
            s0=np.array([0.5, -0.25]),
            g=np.array([0.25, -0.5]),
            h=1.2,
        )
        x_value = np.array([0.3, -0.4])
        s_value = atom.S @ x_value + atom.s0
        gamma_value = float(atom.g @ x_value + atom.h)
        expected = (
            3.0 * np.linalg.norm(np.linalg.solve(atom.C.T, s_value)) - gamma_value
        )
        self.assertAlmostEqual(atom.residual_value(x_value), expected)

        x = cp.Variable(2, name="x")
        compiled = atom.compile(x)
        self.assertEqual(compiled.certificate.label, CertificateLabel.EXACT)
        self.assertEqual(compiled.certificate.output, "SOCP")
        self.assertEqual(len(compiled.constraints), 2)

    def test_budget_support_residual_uses_lp_dual_value(self) -> None:
        atom = BudgetSupportAtom(
            atom_id="b",
            Gamma=1.5,
            S=np.zeros((3, 2)),
            s0=np.array([2.0, 1.0, -3.0]),
            g=np.zeros(2),
            h=0.0,
        )
        self.assertAlmostEqual(atom.residual_value(np.zeros(2)), 2.5)

        x = cp.Variable(2, name="x")
        compiled = atom.compile(x)
        self.assertEqual(compiled.certificate.output, "LP")
        self.assertEqual(compiled.certificate.label, CertificateLabel.EXACT)

    def test_quadratic_ellipsoid_compiles_s_lemma_lmi(self) -> None:
        atom = QuadraticEllipsoidAtom(
            atom_id="q",
            C=np.eye(2),
            rho=1.0,
            H=-np.eye(2),
            S=np.zeros((2, 1)),
            s0=np.array([0.2, -0.1]),
            r=np.zeros(1),
            r0=0.0,
            g=np.zeros(1),
            h=1.0,
        )
        x = cp.Variable(1, name="x")
        compiled = atom.compile(x)
        self.assertEqual(compiled.certificate.output, "SDP")
        self.assertEqual(compiled.cost.psd_blocks, (3,))
        self.assertEqual(len(compiled.constraints), 1)

    def test_singular_ellipsoid_shape_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "nonsingular"):
            EllipsoidSupportAtom(
                atom_id="bad",
                C=np.array([[1.0, 0.0], [0.0, 0.0]]),
                rho=1.0,
                S=np.eye(2),
                s0=np.zeros(2),
                g=np.zeros(2),
                h=1.0,
            )

    def test_compiler_solves_small_socp_master(self) -> None:
        x = cp.Variable(2, name="x")
        tau = cp.Variable(nonneg=True, name="tau")
        radius = cp.Variable(nonneg=True, name="radius")
        A = np.eye(2)
        y = np.array([0.4, -0.1])
        atom = EllipsoidSupportAtom(
            atom_id="safe",
            C=np.eye(2),
            rho=0.5,
            S=0.1 * np.eye(2),
            s0=np.zeros(2),
            g=np.zeros(2),
            h=1.0,
        )
        compiled = ResidualCompiler().compile_problem(
            objective=tau + 0.1 * radius,
            x=x,
            atoms=[atom],
            base_constraints=[
                cp.norm(A @ x - y, 2) <= tau,
                cp.norm(x, 2) <= radius,
            ],
        )
        solver = "CLARABEL" if "CLARABEL" in cp.installed_solvers() else None
        value = compiled.solve(solver=solver)
        self.assertLess(value, 0.5)
        self.assertTrue(compiled.is_fully_compiled)
        self.assertEqual(compiled.certificates[0].strategy, Strategy.COMPILE)

    def test_screened_compiler_compiles_only_nominally_active_atoms(self) -> None:
        x = cp.Variable(1, name="x")
        active_atom = EllipsoidSupportAtom(
            atom_id="active",
            C=np.eye(1),
            rho=1.0,
            S=np.zeros((1, 1)),
            s0=np.array([1.0]),
            g=np.zeros(1),
            h=0.5,
        )
        inactive_atom = EllipsoidSupportAtom(
            atom_id="inactive",
            C=np.eye(1),
            rho=1.0,
            S=np.zeros((1, 1)),
            s0=np.zeros(1),
            g=np.zeros(1),
            h=10.0,
        )
        solver = "CLARABEL" if "CLARABEL" in cp.installed_solvers() else None
        compiled = ResidualCompiler().compile_screened_problem(
            objective=cp.sum_squares(x),
            x=x,
            atoms=[active_atom, inactive_atom],
            active_tolerance=1e-4,
            robust_tolerance=1e-5,
            solver=solver,
        )

        self.assertFalse(compiled.is_fully_compiled)
        self.assertEqual(compiled.screened_active_count, 1)
        self.assertEqual(compiled.screened_violated_count, 1)
        self.assertEqual(compiled.certificates[0].strategy, Strategy.COMPILE)
        self.assertEqual(compiled.certificates[1].strategy, Strategy.ORACLE)
        self.assertEqual(compiled.screened_atoms[0].atom_id, "active")
        self.assertTrue(compiled.screened_atoms[0].selected_for_compilation)
        self.assertEqual(compiled.screened_atoms[1].atom_id, "inactive")
        self.assertFalse(compiled.screened_atoms[1].active)

    def test_label_composition(self) -> None:
        self.assertEqual(
            compose_labels([CertificateLabel.EXACT, CertificateLabel.UPPER_ENVELOPE]),
            CertificateLabel.UPPER_ENVELOPE,
        )
        self.assertEqual(
            compose_labels([CertificateLabel.EXACT, CertificateLabel.RELAXATION]),
            CertificateLabel.RELAXATION,
        )

    def test_required_inner_tolerance_tracks_robust_tolerance(self) -> None:
        self.assertEqual(required_inner_tolerance(1e-5), 1e-5)
        self.assertAlmostEqual(required_inner_tolerance(1e-5, safety_factor=10.0), 1e-6)
        with self.assertRaisesRegex(ValueError, "robust_tolerance"):
            required_inner_tolerance(0.0)


if __name__ == "__main__":
    unittest.main()
