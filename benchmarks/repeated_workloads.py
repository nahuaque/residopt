"""Measure repeated workload policies for wall-time calibration and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

if __package__:
    from . import ellipsoid_support as socp, quadratic_ellipsoid as sdp
else:
    import ellipsoid_support as socp
    import quadratic_ellipsoid as sdp


# Distinct seeds and dimensions for calibration and the independent check.
# A fraction requests a controlled instance with that target activity.
# Each entry specifies n, p, m, d, target fraction and workload size.
CALIBRATION = {
    "socp": [
        (48, 8, 12, 4, None, 5),
        (80, 12, 32, 8, None, 16),
        (96, 16, 48, 16, None, 8),
        (128, 16, 96, 24, None, 24),
        (144, 20, 128, 32, None, 12),
        (180, 24, 160, 48, None, 32),
        (128, 16, 80, 56, None, 10),
        (160, 20, 180, 20, None, 8),
        (16, 16, 16, 4, 0.25, 8),
        (40, 40, 40, 8, 0.5, 24),
        (64, 64, 64, 12, 0.75, 12),
        (80, 80, 80, 16, 0.25, 32),
    ],
    "quadratic": [
        (36, 6, 4, 4, None, 5),
        (64, 8, 8, 8, None, 16),
        (72, 10, 12, 12, None, 8),
        (80, 12, 16, 16, None, 12),
        (8, 8, 8, 4, 0.25, 8),
        (10, 10, 12, 8, 0.75, 24),
        (12, 12, 16, 12, 0.5, 12),
        (16, 16, 24, 16, 0.5, 16),
    ],
}

HOLDOUT = {
    "socp": [
        (64, 10, 20, 6, None, 6),
        (112, 16, 64, 20, None, 20),
        (160, 20, 144, 36, None, 12),
        (192, 24, 192, 52, None, 48),
        (32, 32, 32, 8, 0.25, 12),
        (72, 72, 72, 12, 0.5, 36),
    ],
    "quadratic": [
        (48, 8, 6, 6, None, 10),
        (72, 10, 14, 14, None, 16),
        (10, 10, 10, 8, 0.5, 32),
        (16, 16, 20, 16, 0.75, 8),
    ],
}


def cases(split):
    if split == "calibration":
        grid, seed = CALIBRATION, 4100
    elif split == "holdout":
        grid, seed = HOLDOUT, 5100
    else:
        raise ValueError(f"unknown split: {split}")
    for family, specs in grid.items():
        for n, p, m, d, fraction, size in specs:
            seed += 1
            name = f"{family}_{seed}_m{m}_d{d}"
            if family == "socp":
                config = socp.BenchmarkConfig(
                    name, seed, n, p, m, d, target_active_fraction=fraction
                )
                yield socp, config, size
            else:
                config = sdp.BenchmarkConfig(
                    name, seed, n, p, m, d, target_tight_fraction=fraction
                )
                yield sdp, config, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calibration", "holdout"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for module, config, size in cases(args.split):
        print(f"Measuring {config.name}, {size} solves", flush=True)
        rows.extend(
            module.run_amortization_suite(
                [config], "CLARABEL", workload_size=size, baselines=["lazy"]
            )
        )
    socp.write_csv(args.out, rows)
    failed = [r for r in rows if r.feasible_rate != 1]
    if failed:
        raise SystemExit(
            f"{len(failed)} strategies failed final verification. See {args.out}"
        )
    print(f"Wrote {len(rows)} verified strategies to {args.out}")


if __name__ == "__main__":
    main()
