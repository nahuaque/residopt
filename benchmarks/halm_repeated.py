"""Compare spectral batching and measured policies on unseen Halm networks."""

import argparse
import csv
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from residopt import (
    CalibratedSelector,
    QuadraticEllipsoidAtom,
    ResidualCompiler,
    SpectralProfile,
    WorkloadEstimate,
)


def profile_from_rows(rows, case, tolerance):
    """Use only the two pure strategies on previously measured networks."""
    pairs = {}
    for row in rows:
        seed, method = int(row["seed"]), row["method"]
        pair = pairs.setdefault(seed, {})
        if (
            seed not in range(200, 203)
            or method not in ("batch", "cuts")
            or method in pair
            or int(row["fits"]) != case.fits
            or float(row["step"]) != case.step
            or not 0 <= float(row["max_case_gap"]) <= 2 * len(case.widths) * tolerance
        ):
            raise ValueError("invalid calibration row")
        pair[method] = row
    if len(pairs) != 3 or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("incomplete calibration pairs")
    return SpectralProfile.from_trials(
        solver="CLARABEL",
        robust_tolerance=tolerance,
        decision_dimension=2 * case.stations * len(case.widths) + 1 + len(case.widths),
        spectral_dimensions=case.widths,
        trials=[
            WorkloadEstimate(
                case.fits,
                *(
                    float(pair[method][key]) / 1000
                    for method in ("batch", "cuts")
                    for key in ("first_ms", "later_ms")
                ),
            )
            for pair in pairs.values()
        ],
    )


def run_case(halm, robust_linear, name, seeds, methods, profile=None):
    case = halm.CASES[name]
    original = halm.run
    plans = []

    class Compiler(ResidualCompiler):
        def compile_problem(self, **kwargs):
            model = super().compile_problem(
                **kwargs, solver="CLARABEL", robust_tolerance=halm.TOL
            )
            plans.append(model)
            return model

    def run(data, method, shifts):
        plans.clear()
        selector = (
            CalibratedSelector(spectral_profile=profile)
            if method == "selected"
            else None
        )
        compiler = partial(
            Compiler,
            batch_spectral=method not in ("previous", "individual"),
            expected_resolves=len(shifts),
            strategy_selector=selector,
        )
        constructor = partial(
            QuadraticEllipsoidAtom,
            formulation="socp" if method == "individual" else "auto",
        )
        with (
            patch.object(halm, "ResidualCompiler", compiler),
            patch.object(robust_linear, "QuadraticEllipsoidAtom", constructor),
        ):
            result = original(data, "cuts" if method == "cuts" else "default", shifts)
        (model,) = plans
        if method == "selected" and not all(
            "local spectral profile" in d.reason for d in model.decisions
        ):
            raise ValueError("local profile was not applied")
        if method != "selected" and len(model.oracle_atoms) != (
            len(case.widths) if method == "cuts" else 0
        ):
            raise ValueError("incorrect reference plan")
        compiled = model.is_fully_compiled
        if compiled != (result["rounds"] == len(shifts) and not result["cuts"]):
            raise ValueError("unexpected recovery or missing cuts")
        if bool(model.spectral_batches) != (
            compiled and method in ("batch", "selected")
        ):
            raise ValueError("incorrect batch plan")
        return result

    rows = []
    start = seeds.start
    chain = halm.chain

    # Halm rotates methods over seeds starting at 100. Shift its data seeds
    # so the calibration and test sets never share a network.
    def shifted(stations, widths, seed):
        return chain(stations, widths, seed - 100 + start)

    with patch.object(halm, "run", run), patch.object(halm, "chain", shifted):
        result = halm.benchmark(
            replace(case, methods=methods), seeds=len(seeds), repeat=3
        )
    for method, samples in result["by_seed"].items():
        for seed, sample in zip(seeds, samples, strict=True):
            rows.append(
                dict(
                    case=name,
                    seed=seed,
                    step=case.step,
                    fits=case.fits,
                    method=method,
                    repeats=3,
                    max_case_gap=result["max_gap"],
                    **sample,
                )
            )
    print(
        name,
        start,
        {m: round(v["total_ms"], 2) for m, v in result["summary"].items()},
        flush=True,
    )
    return rows


def main():
    from examples import calibration_benchmark as halm, robust_linear

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    warm = halm.chain(2, (4, 4), 0)
    for method in ("default", "cuts"):
        halm.run(warm, method, np.array([0, 0.01]))
    rows, profiles = [], {}
    for name in ("reuse", "movement"):
        training = run_case(
            halm, robust_linear, name, range(200, 203), ("batch", "cuts")
        )
        profiles[name] = profile_from_rows(training, halm.CASES[name], halm.TOL)
        rows.extend(training)
    profiles["startup"] = profiles["reuse"]
    for name in ("local", "mixed", "startup", "reuse", "movement"):
        methods = (
            ("previous", "individual", "batch")
            if name not in profiles
            else ("individual", "batch", "cuts", "selected")
        )
        rows.extend(
            run_case(
                halm, robust_linear, name, range(300, 305), methods, profiles.get(name)
            )
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
