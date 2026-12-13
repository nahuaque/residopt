"""Use earlier verified sequences to plan new solves with similar updates."""

from time import perf_counter

import cvxpy as cp
import numpy as np

from residopt import (
    CalibratedSelector,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    SpectralProfile,
    WorkloadEstimate,
)


OPTIONS = dict(solver="CLARABEL", robust_tolerance=1e-6)
WIDTHS = (32, 32)


def run(targets, **policy):
    start = perf_counter()
    x = cp.Variable(2)
    target = cp.Parameter(2)
    atoms = [
        QuadraticEllipsoidAtom(
            f"bound{i}",
            np.eye(d),
            1,
            np.eye(d),
            np.eye(d, 2),
            np.zeros(d),
            np.zeros(2),
            0,
            np.zeros(2),
            1.5 + 0.1 * i,
        )
        for i, d in enumerate(WIDTHS)
    ]
    model = ResidualCompiler(expected_resolves=len(targets), **policy).compile_problem(
        x=x, objective=cp.sum_squares(x - target), atoms=atoms, **OPTIONS
    )
    values = []
    for i, value in enumerate(targets):
        target.value = value
        values.append(model.solve(**OPTIONS))
        if model.solve_report.recovered_atoms:
            raise RuntimeError("The measured strategy changed during recovery")
        if i == 0:
            first = perf_counter()
    later = (perf_counter() - first) / (len(targets) - 1)
    return model, values, (first - start, later)


def measure(targets, reverse):
    samples = {}
    for cap in (0, None) if reverse else (None, 0):
        model, values, timing = run(targets, max_cone_score=cap)
        if model.is_fully_compiled != (cap is None):
            raise RuntimeError("Unexpected calibration plan")
        if cap is None and model.spectral_batches != (("bound0", "bound1"),):
            raise RuntimeError("Expected one spectral batch")
        if cap == 0 and not model.solve_report.cuts_retained:
            raise RuntimeError("Expected retained scenario cuts")
        samples[cap] = values, timing
    np.testing.assert_allclose(samples[None][0], samples[0][0], atol=1e-5, rtol=0)
    return WorkloadEstimate(len(targets), *samples[None][1], *samples[0][1])


def targets(angle):
    angles = angle + np.arange(20) * 1e-5
    return 2 * np.column_stack((np.cos(angles), np.sin(angles)))


def main():
    # Each trial starts with fresh atoms. Use only past sequences for calibration.
    trials = [
        measure(targets(angle), i % 2) for i, angle in enumerate((0.2, 0.4, 0.6, 0.8))
    ]
    profile = SpectralProfile.from_trials(
        **OPTIONS, decision_dimension=2, spectral_dimensions=WIDTHS, trials=trials
    )
    selector = CalibratedSelector(spectral_profile=profile)
    for count in (2, 20):
        model, values, _ = run(targets(1.0)[:count], strategy_selector=selector)
        np.testing.assert_allclose(values, 1, atol=1e-5, rtol=0)
        if any(d.workload_estimate is None for d in model.decisions):
            raise RuntimeError("The local timing profile did not match")
        print(model.decisions[0].reason)
        print("Selected", model.decisions[0].strategy.value)


if __name__ == "__main__":
    main()
