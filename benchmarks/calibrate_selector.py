"""Measure and validate the opt-in selector with the public verified solver."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from residopt import CalibratedSelector, StrategyContext
from residopt.atoms import _SDP_TEMPLATE, _SOCP_TEMPLATE
from residopt.calibrated import _estimate, _features, _in_profile

if __package__:
    from . import hybrid_solver as bench
else:
    import hybrid_solver as bench

# p, d, m, nominal tight fraction, number of solves. Reserve different
# numerical problems for evaluation, including mixed-template workloads.
TRAIN = {
    "quadratic": (
        (2, 4, 4, 0.5, 4),
        (5, 4, 12, 0.75, 12),
        (3, 6, 8, 0.25, 6),
        (6, 6, 12, 0.5, 8),
        (3, 8, 8, 0.5, 12),
        (5, 8, 12, 0.75, 4),
        (4, 10, 8, 0.5, 5),
        (6, 10, 16, 0.25, 10),
        (3, 12, 8, 0.75, 8),
        (6, 12, 12, 0.5, 5),
        (4, 14, 8, 0.5, 6),
        (8, 14, 16, 0.5, 8),
        (6, 16, 12, 0.75, 5),
        (4, 16, 8, 0.25, 6),
        (5, 20, 8, 0.5, 5),
        (6, 24, 12, 0.5, 4),
        (3, 6, 8, 0.5, 50),
        (4, 8, 12, 0.25, 24),
        (5, 10, 12, 0.5, 16),
        (4, 12, 8, 0.5, 20),
        (5, 16, 8, 0.5, 12),
        (6, 20, 12, 0.5, 3),
        (3, 8, 8, 0.5, 2),
        (6, 24, 12, 0.5, 3),
        (6, 12, 12, 0.75, 3),
        (3, 4, 8, 0.5, 3),
        (5, 10, 8, 0.5, 3),
        (4, 14, 8, 0.5, 3),
        (1, 4, 1, 1.0, 12),
        (1, 8, 1, 1.0, 4),
        (1, 24, 1, 1.0, 4),
        (2, 12, 3, 1.0, 8),
        (3, 16, 4, 1.0, 6),
        (5, 8, 8, 1.0, 6),
        (6, 12, 12, 1.0, 5),
        (6, 20, 8, 1.0, 4),
    ),
}
HOLDOUT = {
    "quadratic": (
        (3, 5, 8, 0.5, 5),
        (4, 8, 8, 0.5, 8),
        (5, 11, 12, 0.75, 10),
        (6, 14, 12, 0.5, 6),
        (5, 18, 8, 0.5, 8),
        (6, 24, 12, 0.5, 5),
        (3, 8, 8, 0.5, 16),
        (4, 12, 8, 0.25, 24),
        (5, 16, 8, 0.5, 3),
        (2, 10, 4, 1.0, 5),
    ),
    "ellipsoid": (
        (3, 6, 8, 0.5, 6),
        (4, 12, 12, 0.5, 8),
        (6, 20, 16, 0.75, 10),
        (6, 36, 16, 0.5, 8),
        (8, 56, 20, 0.5, 5),
    ),
    "mixed": ((3, 8, 12, 0.5, 6), (6, 20, 12, 0.5, 5)),
}
ARMS = (
    ("default", "oracle", "calibrated"),
    ("hybrid", "screened_oracle", "screened_calibrated"),
)
TOLERANCES = (1e-5, 1e-6)
TEMPLATES = {"sdp": _SDP_TEMPLATE, "socp": _SOCP_TEMPLATE}


def cases(split):
    if split == "calibration":
        grid, seed = TRAIN, 8100
    elif split == "holdout":
        grid, seed = HOLDOUT, 9100
    else:
        raise ValueError(f"unknown split {split!r}")
    for family, specs in grid.items():
        for p, d, m, fraction, size in specs:
            seed += 1
            yield (
                bench.Case(
                    f"{family}_{seed}", family, p, d, m, seed, tight_fraction=fraction
                ),
                size,
            )


def problem_id(specs, targets):
    """Fingerprint the atom data and first target independent of arm and horizon."""
    digest = hashlib.sha256()

    def add(key, value):
        array = np.asarray(value, dtype="<f8")
        digest.update(f"{key}:{array.shape}:".encode())
        digest.update(array.tobytes())

    add("target", targets[0])
    for family, data in specs:
        digest.update(family.encode())
        for key in sorted(data.keys() - {"atom_id"}):
            add(key, data[key])
    return digest.hexdigest()


def check_splits():
    """Keep every horizon, tolerance and planning path of a problem together."""
    seen = set()
    for split in ("calibration", "holdout"):
        for case, _ in cases(split):
            fingerprint = problem_id(*bench.instance_data(case, 1))
            if fingerprint in seen:
                raise ValueError(f"repeated base problem in {split}")
            seen.add(fingerprint)


def measure(split, tolerance, formulation="sdp", *, batch_spectral=False):
    selector = CalibratedSelector() if split == "holdout" else None
    rows = []
    for case, size in cases(split):
        specs, targets = bench.instance_data(case, size)
        fingerprint = problem_id(specs, targets)
        print(f"{case.name} d={case.d}, {size} solves", flush=True)
        for group in ARMS:
            arms = group[:2] if selector is None else group
            for repeat in range(len(arms)):
                for strategy in arms[repeat:] + arms[:repeat]:
                    row = bench.run_trial(
                        case,
                        specs,
                        targets,
                        strategy,
                        repeat,
                        solver="CLARABEL",
                        tolerance=tolerance,
                        selector=selector if strategy == group[2] else None,
                        formulation=formulation,
                        batch_spectral=batch_spectral,
                    )
                    row.update(base_problem_id=fingerprint, solver="CLARABEL")
                    rows.append(row)
                    if not row["verified"]:
                        print(f"{strategy} failed: {row['error']}", flush=True)
    return rows


def _verify(row):
    size, tol = row["workload_size"], row["robust_tolerance"]
    if (
        not row["verified"]
        or row["error"]
        or len(row["solves"]) != size
        or len(row["objectives"]) != size
        or not all(math.isfinite(x) for x in row["objectives"])
        or row["cut_pool"]
        != {"max_per_atom": None, "max_retained": None, "deduplicate": False}
        or row["warm_seconds"] is None
        or not 0 < row["warm_seconds"] < row["total_seconds"] < math.inf
    ):
        raise ValueError(f"unverified or incomplete trial for {row['case']}")
    for solve in row["solves"]:
        if (
            solve["status"] != "verified"
            or solve["robust_tolerance"] != tol
            or solve["recovered_atoms"]
            or len(solve["checks"]) != row["m"]
            or len({c["atom_id"] for c in solve["checks"]}) != row["m"]
            or not all(
                -math.inf < c["residual"] <= c["upper_bound"] <= tol
                for c in solve["checks"]
            )
        ):
            raise ValueError("invalid verification or changed formulation")


def _summarize_arm(runs, name, compiled_count, split):
    counts = {r["initial_compiled"] for r in runs}
    if len(counts) != 1:
        raise ValueError("inconsistent decisions across repeats")
    count = counts.pop()
    result = {}
    if name == "selected":
        result["selected_compiled"] = count
    elif count != (compiled_count if name == "compiled" else 0):
        raise ValueError("reference arm did not follow its strategy")
    result[name + "_seconds"] = median(r["total_seconds"] for r in runs)
    if split == "calibration":
        result[name + "_first"] = median(
            r["total_seconds"] - r["warm_seconds"] for r in runs
        )
        result[name + "_later"] = median(r["warm_seconds"] for r in runs) / (
            runs[0]["workload_size"] - 1
        )
    return result


def paired_rows(rows, split):
    """Match complete, verified trials before computing any timing labels."""
    formulation = _single_formulation(rows)
    batched = rows[0]["batch_spectral"]
    groups = defaultdict(dict)
    for row in rows:
        key = (row["case"], row["robust_tolerance"])
        index = (row["strategy"], row["repeat"])
        if index in groups[key]:
            raise ValueError("duplicate trial")
        groups[key][index] = row
    paired = []
    for case, size in cases(split):
        specifications, targets = bench.instance_data(case, size)
        fingerprint = problem_id(specifications, targets)
        count = sum(f == "quadratic" for f, _ in specifications)
        for tolerance in TOLERANCES:
            trials = groups.pop((case.name, tolerance), {})
            reference = trials.get(("default", 0))
            for screened, group in enumerate(ARMS):
                arms = group[:2] if split == "calibration" else group
                repeats = len(arms)
                if not all((a, i) in trials for a in arms for i in range(repeats)):
                    raise ValueError(f"incomplete comparison for {case.name}")
                active = trials[arms[0], 0]["active_fraction"]
                compiled_count = (
                    round(active * case.m) if active is not None else case.m
                )
                if bool(screened) != (active is not None):
                    raise ValueError("missing or unexpected nominal activity")
                workload = dict(
                    case=case.name,
                    formulation=formulation,
                    batch_spectral=batched,
                    base_problem_id=fingerprint,
                    family=case.family,
                    solver="CLARABEL",
                    robust_tolerance=tolerance,
                    p=case.p,
                    m=case.m,
                    d=case.d,
                    workload_size=size,
                    active_fraction=active,
                )
                result = dict(
                    **workload,
                    repeats=repeats,
                    verified_solves=size * repeats * len(arms),
                )
                matched = []
                for arm, name in zip(arms, ("compiled", "oracle", "selected")):
                    runs = [trials.pop((arm, i)) for i in range(repeats)]
                    for row in runs:
                        _verify(row)
                        if (
                            row["quadratic_templates"]
                            != [TEMPLATES[formulation]] * count
                        ):
                            raise ValueError("unexpected quadratic template")
                        if case.family == "quadratic":
                            grouped = (
                                batched
                                and formulation == "socp"
                                and row["initial_compiled"] > 1
                            )
                            batches = row["spectral_batches"]
                            if [len(group) for group in batches] != (
                                [row["initial_compiled"]] if grouped else []
                            ):
                                raise ValueError("unexpected spectral batch")
                        if any(row[k] != v for k, v in workload.items()):
                            raise ValueError("inconsistent workload data")
                    result.update(_summarize_arm(runs, name, compiled_count, split))
                    matched.extend(runs)
                result["max_upper_bound"] = max(
                    c["upper_bound"]
                    for r in matched
                    for s in r["solves"]
                    for c in s["checks"]
                )
                result["max_objective_gap"] = max(
                    abs(x - y)
                    for r in matched
                    for x, y in zip(
                        r["objectives"], reference["objectives"], strict=True
                    )
                )
                if not result["max_objective_gap"] <= 10 * tolerance:
                    raise ValueError("objective disagreement with compiled reference")
                paired.append(result)
            if trials:
                raise ValueError("unexpected trial")
    if groups:
        raise ValueError("unexpected case or tolerance")
    return paired


def context(row):
    return StrategyContext(
        int(row["m"]),
        float(row["active_fraction"])
        if row["active_fraction"] not in (None, "")
        else None,
        int(row["workload_size"]),
        row["solver"],
        float(row["robust_tolerance"]),
        int(row["p"]),
        batch_spectral=str(row.get("batch_spectral", False)) == "True",
        screened=row["active_fraction"] not in (None, ""),
    )


def _single_formulation(rows):
    # Historical 0.2.0 data predates the formulation column and used only SDP.
    names = {row.get("formulation", "sdp") for row in rows}
    if len(names) != 1 or not names.issubset(TEMPLATES):
        raise ValueError("expected measurements for a single quadratic formulation")
    modes = {str(r.get("batch_spectral", False)) for r in rows}
    if len(modes) != 1 or not modes.issubset({"True", "False"}):
        raise ValueError("expected a single batching policy")
    return names.pop()


def fit(rows):
    """Fit standardized log-time ridge models with an unpenalized intercept."""
    _single_formulation(rows)
    inputs, times = [], []
    keys = set()
    for r in rows:
        ctx = context(r)
        key = (
            r["base_problem_id"],
            ctx.robust_tolerance,
            ctx.screened_active_fraction is not None,
        )
        if key in keys:
            raise ValueError("duplicate training workload")
        keys.add(key)
        if (
            r["family"] != "quadratic"
            or not _in_profile(int(r["d"]), ctx)
            or int(r["repeats"]) != 2
            or not r["base_problem_id"]
            or int(r["verified_solves"])
            != 2 * int(r["repeats"]) * ctx.expected_resolves
            or not -math.inf < float(r["max_upper_bound"]) <= ctx.robust_tolerance
            or not 0 <= float(r["max_objective_gap"]) <= 10 * ctx.robust_tolerance
        ):
            raise ValueError("expected verified training comparisons")
        inputs.append(_features(int(r["d"]), ctx))
        labels = []
        for arm in ("compiled", "oracle"):
            first, later, total = (
                float(r[f"{arm}_{k}"]) for k in ("first", "later", "seconds")
            )
            if not all(
                0 < t < math.inf for t in (first, later, total)
            ) or not math.isclose(first + (ctx.expected_resolves - 1) * later, total):
                raise ValueError("invalid cold/warm timing breakdown")
            labels.extend((first, later))
        times.append(labels)
    if not inputs:
        raise ValueError("empty calibration data")
    coefficients = []
    design = np.asarray(inputs)[:, 1:]
    for i, y in enumerate(np.log(times).T):
        # The horizon affects mean warm cut cost as the master grows.
        x = design if i == 3 else design[:, :-1]
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        z = (x - x.mean(axis=0)) / scale
        slopes = (
            np.linalg.solve(z.T @ z + np.eye(x.shape[1]), z.T @ (y - y.mean())) / scale
        )
        coefficients.append(
            tuple(round(float(v), 10) for v in (y.mean() - x.mean(0) @ slopes, *slopes))
        )
    return tuple(coefficients)


def cross_validate(rows, minimum_speedup=1.5):
    """Hold out both screening modes and all tolerances of each numerical problem."""
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["base_problem_id"]].append(r)
    correct = 0
    excess = 0.0
    for key, test in by_id.items():
        coefficients = fit([r for r in rows if r["base_problem_id"] != key])
        for r in test:
            estimate = _estimate(int(r["d"]), context(r), coefficients)
            compiled, oracle = float(r["compiled_seconds"]), float(r["oracle_seconds"])
            selected = (
                oracle
                if estimate.compiled_seconds > minimum_speedup * estimate.oracle_seconds
                else compiled
            )
            correct += selected == min(compiled, oracle)
            excess += selected - min(compiled, oracle)
    return correct, excess


def holdout_metrics(rows):
    """Time the real selector and score unambiguous binary choices separately."""
    totals = {
        name: sum(float(r[name + "_seconds"]) for r in rows)
        for name in ("compiled", "oracle", "selected")
    }
    quadratic = [r for r in rows if r["family"] == "quadratic"]
    correct = 0
    excess = default_excess = 0.0
    for r in quadratic:
        compiled, oracle = float(r["compiled_seconds"]), float(r["oracle_seconds"])
        chosen = compiled if int(r["selected_compiled"]) else oracle
        fastest = min(compiled, oracle)
        correct += chosen == fastest
        excess += chosen - fastest
        default_excess += compiled - fastest
    return dict(
        wall_seconds=totals,
        quadratic_choices=len(quadratic),
        correct=correct,
        excess_seconds=excess,
        default_excess_seconds=default_excess,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calibration", "holdout"), required=True)
    parser.add_argument("--formulation", choices=tuple(TEMPLATES), default="sdp")
    parser.add_argument("--batch-spectral", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Paired measurements (.csv) with raw JSON alongside",
    )
    args = parser.parse_args()
    if args.output.suffix != ".csv":
        parser.error("--output must end in .csv")
    check_splits()
    rows = []
    for tolerance in TOLERANCES:
        rows.extend(
            measure(
                args.split,
                tolerance,
                args.formulation,
                batch_spectral=args.batch_spectral,
            )
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                metadata=bench.provenance(),
                split=args.split,
                selector_benchmark_sha256=hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                rows=rows,
            ),
            allow_nan=False,
        )
    )
    pairs = paired_rows(rows, args.split)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    if args.split == "calibration":
        print(f"Coefficients {fit(pairs)}")
        print(f"Grouped correct and excess seconds {cross_validate(pairs)}")
    else:
        print(holdout_metrics(pairs))


if __name__ == "__main__":
    main()
