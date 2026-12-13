"""Optional comparison using the sibling Halm calibration benchmark at 2df64aa.

Run with PYTHONPATH=../halm:../halm/src. Halm generates and audits the
networks, rotates the methods and computes per-network trial medians.
"""

import argparse
import csv
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

from residopt import QuadraticEllipsoidAtom, ResidualCompiler


def main():
    from examples import calibration_benchmark as halm, robust_linear

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = halm.run

    def run(data, method, shifts):
        if method in ("residopt_sdp", "residopt_socp"):
            constructor = partial(
                QuadraticEllipsoidAtom, formulation=method.removeprefix("residopt_")
            )
            # Only change the atom constructor for this timed arm. Keep
            # Halm's default build, solve, timing and independent audit.
            with patch.object(robust_linear, "QuadraticEllipsoidAtom", constructor):
                return original(data, "default", shifts)
        return original(data, method, shifts)

    warm = halm.chain(2, (2,), 0)
    for method in (
        "socp",
        "oracle",
        "default",
        "residopt_sdp",
        "residopt_socp",
        "cuts",
    ):
        run(warm, method, [0, 0.01])

    rows = []
    for name, case in halm.CASES.items():
        methods = ["socp", "oracle", "default", "cuts"]
        if name not in ("reuse", "movement"):
            methods.append("residopt_sdp")
        if min(case.widths) < 4:
            methods.append("residopt_socp")
        print(f"Running {name}", flush=True)
        with (
            patch.object(halm, "run", run),
            patch.object(
                halm,
                "ResidualCompiler",
                partial(ResidualCompiler, batch_spectral=False),
            ),
        ):
            result = halm.benchmark(
                replace(case, methods=tuple(methods)), seeds=5, repeat=3
            )
        for method, samples in result["by_seed"].items():
            for seed, sample in enumerate(samples, 100):
                rows.append(
                    dict(
                        case=name,
                        seed=seed,
                        method=method,
                        fits=case.fits,
                        repeats=3,
                        max_case_gap=result["max_gap"],
                        **sample,
                    )
                )
        print(
            {m: round(v["total_ms"], 2) for m, v in result["summary"].items()},
            flush=True,
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
