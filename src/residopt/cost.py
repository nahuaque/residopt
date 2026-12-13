"""Simple cost accounting for compile-or-oracle decisions."""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from numbers import Real

from .certificates import CertificateLabel, Strategy
from .validation import nonnegative_scalar, positive_integer, positive_scalar


@dataclass(frozen=True, kw_only=True)
class BudgetPromotionPolicy:
    """Promote repeatedly violated budget rows to permanent exact LPs.

    The threshold includes the current violation. Earlier installed cuts
    count even after pruning. The batch limit is per compiled model, across
    all solves. Use None for unlimited batches. With persistent_highs,
    incremental_highs enables in-place insertion of eligible LP blocks.
    """

    after_violations: int = 2
    max_batches: int | None = 1
    incremental_highs: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.incremental_highs, bool):
            raise ValueError("incremental_highs must be a boolean")
        threshold = positive_integer(self.after_violations, "after_violations")
        if threshold < 2:
            raise ValueError("after_violations must be at least 2")
        object.__setattr__(self, "after_violations", threshold)
        if self.max_batches is not None:
            object.__setattr__(
                self, "max_batches", positive_integer(self.max_batches, "max_batches")
            )


@dataclass(frozen=True, kw_only=True)
class CostAwarePromotionPolicy(BudgetPromotionPolicy):
    """Require estimated savings over future solves to pay for promotion.

    All rates are in seconds. By default the model measures the shared
    cost of solving a revised master locally. With incremental_highs,
    rebuild_seconds also applies to an in-place update.
    The per-auxiliary rates are tunable heuristics
    for emitting the counterpart and carrying it in subsequent solves.
    Set estimate_recurrence=False to extrapolate elapsed time directly.
    Set estimate_master_solves=True to price the expected reduction in
    shared separation rounds using the row recurrence estimates.
    """

    max_batches: int | None = None
    rebuild_seconds: float | None = None
    setup_seconds_per_auxiliary: float = 5e-6
    solve_seconds_per_auxiliary: float = 1e-6
    estimate_recurrence: bool = True
    estimate_master_solves: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.estimate_recurrence, bool):
            raise ValueError("estimate_recurrence must be a boolean")
        if not isinstance(self.estimate_master_solves, bool):
            raise ValueError("estimate_master_solves must be a boolean")
        if self.estimate_master_solves and not self.estimate_recurrence:
            raise ValueError("estimate_master_solves requires estimate_recurrence")
        for name in (
            "rebuild_seconds",
            "setup_seconds_per_auxiliary",
            "solve_seconds_per_auxiliary",
        ):
            value = getattr(self, name)
            if name == "rebuild_seconds" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a nonnegative real number")
            object.__setattr__(self, name, nonnegative_scalar(value, name))


@dataclass(frozen=True)
class CostEstimate:
    """Approximate emitted cone-model size."""

    linear_equalities: int = 0
    linear_inequalities: int = 0
    soc_cones: tuple[int, ...] = ()
    psd_blocks: tuple[int, ...] = ()
    exp_cones: int = 0

    @property
    def cone_score(self) -> float:
        linear_score = self.linear_equalities + self.linear_inequalities
        soc_score = sum(dim * dim for dim in self.soc_cones)
        psd_score = sum(dim**3 for dim in self.psd_blocks)
        exp_score = 25 * self.exp_cones
        return float(linear_score + soc_score + psd_score + exp_score)

    def describe(self) -> str:
        parts: list[str] = []
        if self.linear_equalities:
            parts.append(f"{self.linear_equalities} linear equalities")
        if self.linear_inequalities:
            parts.append(f"{self.linear_inequalities} linear inequalities")
        if self.soc_cones:
            parts.append(f"SOC blocks {list(self.soc_cones)}")
        if self.psd_blocks:
            parts.append(f"PSD blocks {list(self.psd_blocks)}")
        if self.exp_cones:
            parts.append(f"{self.exp_cones} exponential cones")
        return ", ".join(parts) if parts else "no emitted cone constraints"


@dataclass(frozen=True)
class OracleCostEstimate:
    """Modeled cost for a pessimizing oracle layer."""

    dimension: int
    calls_estimate: int = 10
    exponent: float = 2.5
    tolerance: float = 1e-3

    def __post_init__(self) -> None:
        positive_integer(self.dimension, "dimension")
        positive_integer(self.calls_estimate, "calls_estimate")
        positive_scalar(self.exponent, "exponent")
        positive_scalar(self.tolerance, "tolerance")

    @property
    def score(self) -> float:
        tol = max(min(self.tolerance, 0.5), 1e-12)
        return float(
            self.calls_estimate * (self.dimension**self.exponent) * log(1.0 / tol)
        )


def required_inner_tolerance(
    robust_tolerance: float,
    *,
    safety_factor: float = 1.0,
) -> float:
    """Couple oracle termination to the requested robust feasibility tolerance."""

    positive_scalar(robust_tolerance, "robust_tolerance")
    positive_scalar(safety_factor, "safety_factor")
    if safety_factor < 1:
        raise ValueError("safety_factor must be at least 1")
    return robust_tolerance / safety_factor


@dataclass(frozen=True)
class WorkloadEstimate:
    """Estimated wall seconds for two alternative plans for the whole workload.

    First intervals include model setup and preparation. Later intervals
    are mean costs per subsequent verified solve, including parameter updates.
    """

    expected_resolves: int
    compiled_first: float
    compiled_later: float
    oracle_first: float
    oracle_later: float

    @property
    def compiled_seconds(self) -> float:
        return self.compiled_first + (self.expected_resolves - 1) * self.compiled_later

    @property
    def oracle_seconds(self) -> float:
        return self.oracle_first + (self.expected_resolves - 1) * self.oracle_later


@dataclass(frozen=True)
class StrategyDecision:
    """Result of the partial-compilation strategy rule."""

    strategy: Strategy
    reason: str
    cone_score: float
    oracle_score: float | None
    workload_estimate: WorkloadEstimate | None = None


@dataclass(frozen=True)
class StrategyContext:
    """Pre-solve workload features supplied to a configurable strategy policy."""

    atom_count: int
    screened_active_fraction: float | None
    expected_resolves: int
    solver: str | None = None
    robust_tolerance: float = 1e-5
    decision_dimension: int | None = None
    batch_spectral: bool = False
    spectral_dimensions: tuple[int, ...] = ()
    screened: bool = False


def compilation_exclusion(
    *,
    label: CertificateLabel,
    certified_model: str,
    cost: CostEstimate,
    acceptable_labels: frozenset[CertificateLabel],
    acceptable_models: frozenset[str],
    max_cone_score: float | None = None,
    recovery: bool = False,
) -> str | None:
    """Return the hard restriction preventing emission, independent of cost policy."""
    if label is CertificateLabel.ORACLE:
        return "oracle certificates do not authorize a conic rewrite"
    if label not in acceptable_labels:
        return f"label {label.value!r} is outside the accepted certificate set"
    if certified_model not in acceptable_models:
        return f"certified model {certified_model!r} is outside the accepted model set"
    if recovery and (
        label is not CertificateLabel.EXACT or certified_model != "original"
    ):
        return "recovery requires an exact certificate for the original model"
    if max_cone_score is not None and cost.cone_score > max_cone_score:
        return f"cone score {cost.cone_score:.1f} exceeds configured maximum {max_cone_score:.1f}"
    return None


def choose_strategy(
    *,
    label: CertificateLabel,
    cost: CostEstimate,
    oracle_cost: OracleCostEstimate | None,
    acceptable_labels: frozenset[CertificateLabel],
    max_cone_score: float | None = None,
    certified_model: str = "original",
    acceptable_models: frozenset[str] = frozenset({"original"}),
) -> StrategyDecision:
    """Choose whether a matched residual should be compiled or left to an oracle."""

    cone_score = cost.cone_score
    oracle_score = oracle_cost.score if oracle_cost else None
    reason = compilation_exclusion(
        label=CertificateLabel(label),
        certified_model=certified_model,
        cost=cost,
        acceptable_labels=acceptable_labels,
        acceptable_models=acceptable_models,
        max_cone_score=max_cone_score,
    )
    if reason is not None:
        return StrategyDecision(Strategy.ORACLE, reason, cone_score, oracle_score)
    return _score_strategy(cone_score, oracle_score)


def _score_strategy(cone_score: float, oracle_score: float | None) -> StrategyDecision:
    """Apply the default cost comparison after checking rewrite eligibility."""
    if oracle_score is not None and cone_score > oracle_score:
        return StrategyDecision(
            Strategy.ORACLE,
            f"cone score {cone_score:.1f} exceeds modeled oracle score {oracle_score:.1f}",
            cone_score,
            oracle_score,
        )
    return StrategyDecision(
        Strategy.COMPILE,
        f"compiled with cone score {cone_score:.1f}",
        cone_score,
        oracle_score,
    )
