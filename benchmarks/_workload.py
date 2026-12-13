"""Estimate wall time from one cold solve and the expected cost of later solves."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Workload:
    """The predictor's entire pre-solve input, without identifiers or timings."""

    family: str
    n: int
    p: int
    m: int
    d: int
    active: float
    size: int

    def __post_init__(self):
        if self.family not in {"socp", "quadratic"} or not 0 <= self.active <= 1:
            raise ValueError("expected a known family and screened activity in [0, 1]")
        if any(
            type(x) is not int or x < 1
            for x in (self.n, self.p, self.m, self.d, self.size)
        ):
            raise ValueError("workload dimensions and size must be positive integers")
        if self.size < 2:
            raise ValueError("workload prediction requires at least two solves")

    def structure(self):
        quadratic = float(self.family == "quadratic")
        m, d = math.log(self.m), math.log(self.d)
        return [
            quadratic,
            m,
            d,
            self.active,
            math.log(self.p),
            math.log(self.n),
            quadratic * d,
            quadratic * m,
            self.active * d,
            self.active * m,
            self.m,
            self.d,
        ]

    def cut_features(self, policy: str, *, warm: bool):
        match policy.split("_"):
            case ["cut", "scratch", mode]:
                retain, drop = 0, 0
            case ["cut", "warm", mode]:
                retain, drop = 1, 0
            case ["cut", "warm", "drop", mode]:
                retain, drop = 1, 1
            case _:
                raise ValueError(f"unknown cut policy {policy!r}")
        if mode not in {"lazy", "eager"}:
            raise ValueError(f"unknown cut policy {policy!r}")
        features = [*self.structure(), float(mode == "lazy")]
        if warm:
            # Only retaining every cut permits unbounded growth across solves.
            growth = (retain - drop) * (self.size - 1) * self.m * self.active
            features.extend(
                [retain, drop, growth, retain * self.active, drop * self.active]
            )
        return features


def phase_times(row, prefix, size):
    """Labels for training only. Warm time is the sum over all later solves."""
    try:
        cold, warm, total = (
            float(row[f"{prefix}_{name}_seconds"]) for name in ("cold", "warm", "total")
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"missing {prefix} cold/warm timing breakdown") from exc
    if not all(
        math.isfinite(t) and t > 0 for t in (cold, warm, total)
    ) or not math.isclose(cold + warm, total):
        raise ValueError(f"invalid {prefix} cold/warm timing breakdown")
    return cold, warm / (size - 1)


def best_strategy(scores: dict[str, float]) -> str:
    """Prefer compilation on an exact tie and break cut ties by policy name."""
    if not all(math.isfinite(score) for score in scores.values()):
        raise ValueError("nonfinite predicted wall-time ratio")
    return min(
        scores, key=lambda policy: (scores[policy], policy != "compiled_cached", policy)
    )


@dataclass
class WorkloadPredictor:
    compiled: Pipeline
    cut_cold: Pipeline
    cut_warm: Pipeline

    @classmethod
    def fit(cls, examples, penalty):
        """Fit separate log-time models using verified training workloads."""
        references = {}
        policies = set()
        cold_features, warm_features, cut_times = [], [], []
        for key, workload, row in examples:
            if (key, row["baseline"]) in policies:
                raise ValueError("duplicate cut policy for one training workload")
            policies.add((key, row["baseline"]))
            reference = (
                workload.structure(),
                phase_times(row, "compiled", workload.size),
            )
            if references.setdefault(key, reference) != reference:
                raise ValueError("inconsistent compiled reference within a workload")
            cold_features.append(workload.cut_features(row["baseline"], warm=False))
            warm_features.append(workload.cut_features(row["baseline"], warm=True))
            cut_times.append(phase_times(row, "baseline", workload.size))

        def fit(features, times):
            model = make_pipeline(StandardScaler(), Ridge(alpha=penalty))
            return model.fit(features, np.log(times))

        # Compiled measurements are shared by all cut comparisons. Fit once per
        # workload so adding another cut policy cannot reweight compilation.
        if not references:
            raise ValueError("workload prediction needs repeated training workloads")
        features, times = zip(*references.values(), strict=True)
        cold, warm = zip(*cut_times, strict=True)
        return cls(
            fit(features, times), fit(cold_features, cold), fit(warm_features, warm)
        )

    def predict_log_uplift(self, workload: Workload, policy: str) -> float:
        """Log of estimated total cut time divided by total compiled time."""

        def log_total(cold, warm):
            return np.logaddexp(cold, math.log(workload.size - 1) + warm)

        compiled = self.compiled.predict([workload.structure()])[0]
        cold = self.cut_cold.predict([workload.cut_features(policy, warm=False)])[0]
        warm = self.cut_warm.predict([workload.cut_features(policy, warm=True)])[0]
        value = float(log_total(cold, warm) - log_total(*compiled))
        if not math.isfinite(value):
            raise ValueError("nonfinite predicted wall-time ratio")
        return value

    def choose(self, workload: Workload, policies: list[str]) -> str:
        """Rank available policies against the common compiled reference."""
        scores = {"compiled_cached": 0.0}
        for policy in policies:
            scores[policy] = self.predict_log_uplift(workload, policy)
        return best_strategy(scores)
