"""Opt-in wall-time estimates for repeated quadratic ellipsoid workloads."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isfinite, log, sumprod
from numbers import Real
from statistics import median
from typing import Iterable

from .atoms import AtomDescription, _quadratic_cost, _SDP_TEMPLATE, _SOCP_TEMPLATE
from .certificates import CertificateLabel, Strategy
from .cost import StrategyContext, StrategyDecision, WorkloadEstimate, _score_strategy
from .validation import positive_integer, positive_scalar


# Standardization folded into intercepts and slopes by benchmarks/calibrate_selector.py.
# Rows predict log seconds for compiled first, compiled later, oracle first,
# and oracle later. Only the last row models growth of the retained cut pool.
_COEFFICIENTS = (
    (
        -7.47430547,
        1.2350173616,
        0.3668877447,
        0.5380575975,
        0.0011863428,
        0.6066066435,
        -0.0033223393,
    ),
    (
        -10.2554385466,
        2.0518563947,
        0.462684038,
        0.5663253249,
        -0.0168985374,
        0.7519856684,
        -0.0128703791,
    ),
    (
        -5.3707901038,
        0.0206173376,
        0.2913573457,
        0.7554649766,
        0.2441310094,
        0.2636105438,
        -0.0773226873,
    ),
    (
        -9.1788802123,
        0.3247707646,
        0.0790725306,
        2.3856315208,
        0.0050389326,
        0.0035931592,
        -0.2338370256,
        0.2711521242,
    ),
)


_SOCP_COEFFICIENTS = (
    (
        -5.8962544365,
        0.1358464336,
        0.6349760444,
        0.1336845098,
        0.1104819281,
        0.5403675661,
        -0.0021426858,
    ),
    (
        -8.2739247303,
        0.4695947489,
        0.5347469808,
        0.3136917678,
        -0.0662585266,
        0.465914741,
        -0.0152148536,
    ),
    (
        -5.3795927062,
        0.022180624,
        0.3027200936,
        0.7438706661,
        0.2250071809,
        0.2589292714,
        -0.0745989259,
    ),
    (
        -9.2238124296,
        0.3350020671,
        0.0524398591,
        2.4206384676,
        -0.0059513769,
        -0.0013652168,
        -0.2307033762,
        0.2858312643,
    ),
)


_BATCH_COEFFICIENTS = (
    (
        -5.8973513452,
        0.1691070102,
        0.3088288305,
        0.2818110779,
        0.1612283355,
        0.295354597,
        -0.0031166357,
    ),
    (
        -8.2889153509,
        0.499472492,
        0.424272199,
        0.3791280061,
        -0.0607207097,
        0.3846569726,
        -0.0220989587,
    ),
    (
        -5.2926659338,
        0.0260314532,
        0.2466232141,
        0.7860813195,
        0.2214751799,
        0.260282897,
        -0.0772401008,
    ),
    (
        -9.1016753351,
        0.3103945465,
        0.0403056247,
        2.4397855671,
        -0.0061298859,
        0.0033071929,
        -0.2403375455,
        0.2596070784,
    ),
)


def _in_profile(d: int, context: StrategyContext) -> bool:
    active = context.screened_active_fraction
    return (
        context.solver == "CLARABEL"
        and context.robust_tolerance in (1e-5, 1e-6)
        and 2 <= context.expected_resolves <= 50
        and 4 <= d <= 24
        and 1 <= context.atom_count <= 16
        and context.decision_dimension is not None
        and 1 <= context.decision_dimension <= 8
        and (active is None or 0.25 <= active <= 1)
    )


def _features(d: int, context: StrategyContext) -> tuple[float, ...]:
    if context.decision_dimension is None:
        raise ValueError("calibration requires the decision dimension")
    active = context.screened_active_fraction
    return (
        1.0,
        log(d),
        log(context.atom_count),
        log(context.decision_dimension),
        float(active is not None),
        log(active if active is not None else 1.0),
        log(context.robust_tolerance / 1e-5),
        log(context.expected_resolves),
    )


def _estimate(d: int, context: StrategyContext, coefficients) -> WorkloadEstimate:
    features = _features(d, context)
    return WorkloadEstimate(
        context.expected_resolves,
        *(exp(sumprod(row, features[: len(row)])) for row in coefficients),
    )


@dataclass(frozen=True, kw_only=True)
class SpectralProfile:
    """Local timings for a family of unscreened spectral workloads.

    Compare batched compilation with retaining all cuts. Supply seconds for
    the first solve including setup and the mean of the subsequent solves.
    Choose a profile measured with representative data, updates and options.
    The measured solve count limits extrapolation of warm cut costs.
    """

    solver: str
    robust_tolerance: float
    decision_dimension: int
    spectral_dimensions: tuple[int, ...]
    timings: WorkloadEstimate

    def __post_init__(self) -> None:
        if not isinstance(self.solver, str) or not self.solver.strip():
            raise ValueError("solver must be a nonempty string")
        object.__setattr__(
            self,
            "decision_dimension",
            positive_integer(self.decision_dimension, "decision_dimension"),
        )
        dimensions = tuple(
            positive_integer(d, "spectral dimension") for d in self.spectral_dimensions
        )
        if not dimensions:
            raise ValueError("spectral_dimensions must be nonempty")
        object.__setattr__(self, "spectral_dimensions", dimensions)
        if not isinstance(self.timings, WorkloadEstimate):
            raise TypeError("timings must be a WorkloadEstimate")
        n = positive_integer(self.timings.expected_resolves, "expected_resolves")
        if n < 2:
            raise ValueError("measure at least two solves")

        def positive_number(value, name):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a positive number")
            return positive_scalar(value, name)

        object.__setattr__(
            self,
            "robust_tolerance",
            positive_number(self.robust_tolerance, "robust_tolerance"),
        )
        timings = WorkloadEstimate(
            n,
            *(
                positive_number(getattr(self.timings, key), key)
                for key in (
                    "compiled_first",
                    "compiled_later",
                    "oracle_first",
                    "oracle_later",
                )
            ),
        )
        if not isfinite(timings.compiled_seconds) or not isfinite(
            timings.oracle_seconds
        ):
            raise ValueError("workload totals must be finite")
        object.__setattr__(self, "timings", timings)

    @classmethod
    def from_trials(
        cls,
        *,
        solver: str,
        robust_tolerance: float,
        decision_dimension: int,
        spectral_dimensions: tuple[int, ...],
        trials: Iterable[WorkloadEstimate],
    ) -> SpectralProfile:
        """Aggregate paired timings from matched, verified workloads of equal length."""
        samples = [
            cls(
                solver=solver,
                robust_tolerance=robust_tolerance,
                decision_dimension=decision_dimension,
                spectral_dimensions=spectral_dimensions,
                timings=trial,
            )
            for trial in trials
        ]
        if not samples or len({s.timings.expected_resolves for s in samples}) != 1:
            raise ValueError("provide paired trials of the same length")

        def typical(key):
            return median(getattr(s.timings, key) for s in samples)

        return replace(
            samples[0],
            timings=WorkloadEstimate(
                samples[0].timings.expected_resolves,
                typical("compiled_first"),
                typical("compiled_later"),
                typical("oracle_first"),
                typical("oracle_later"),
            ),
        )

    def _matches(self, context: StrategyContext) -> bool:
        return (
            context.batch_spectral
            and not context.screened
            and context.screened_active_fraction is None
            and self.solver == context.solver
            and self.robust_tolerance == context.robust_tolerance
            and self.decision_dimension == context.decision_dimension
            and self.spectral_dimensions == context.spectral_dimensions
            and len(self.spectral_dimensions) == context.atom_count
            and 2 <= context.expected_resolves <= self.timings.expected_resolves
        )


@dataclass(frozen=True, kw_only=True)
class CalibratedSelector:
    """Use a local spectral profile or packaged CLARABEL measurements.

    Compare the cost of compilation to deferred oracle separation. Use the
    ordinary score rule outside the measured range. The compiler checks
    certificate eligibility, cone limits and nominal activity independently.
    """

    minimum_speedup: float = 1.5
    spectral_profile: SpectralProfile | None = None

    def __post_init__(self) -> None:
        if self.spectral_profile is not None and not isinstance(
            self.spectral_profile, SpectralProfile
        ):
            raise TypeError("spectral_profile must be a SpectralProfile")
        if isinstance(self.minimum_speedup, bool) or not isinstance(
            self.minimum_speedup, Real
        ):
            raise ValueError("minimum_speedup must be a number")
        speedup = positive_scalar(self.minimum_speedup, "minimum_speedup")
        if speedup < 1:
            raise ValueError("minimum_speedup must be at least one")
        object.__setattr__(self, "minimum_speedup", speedup)

    def estimate(
        self, description: AtomDescription, context: StrategyContext
    ) -> WorkloadEstimate | None:
        """Return None if the measured profile does not cover this decision."""
        cert, oracle = description.certificate, description.oracle_cost
        if (
            cert.label is not CertificateLabel.EXACT
            or cert.certified_model != "original"
            or cert.template not in (_SDP_TEMPLATE, _SOCP_TEMPLATE)
            or oracle is None
        ):
            return None
        local = self.spectral_profile
        if (
            cert.template == _SOCP_TEMPLATE
            and local is not None
            and local._matches(context)
            and oracle.dimension in local.spectral_dimensions
            and description.cost == _quadratic_cost(oracle.dimension, cert.template)
        ):
            return replace(local.timings, expected_resolves=context.expected_resolves)
        if not _in_profile(
            oracle.dimension, context
        ) or description.cost != _quadratic_cost(oracle.dimension, cert.template):
            return None
        if cert.template == _SOCP_TEMPLATE:
            coefficients = (
                _BATCH_COEFFICIENTS if context.batch_spectral else _SOCP_COEFFICIENTS
            )
            return _estimate(oracle.dimension, context, coefficients)
        return _estimate(oracle.dimension, context, _COEFFICIENTS)

    def __call__(
        self, description: AtomDescription, context: StrategyContext
    ) -> StrategyDecision:
        cone = description.cost.cone_score
        oracle = description.oracle_cost.score if description.oracle_cost else None
        estimate = self.estimate(description, context)
        if estimate is None:
            default = _score_strategy(cone, oracle)
            return replace(
                default, reason=f"outside calibration profile, {default.reason}"
            )

        compiled, deferred = estimate.compiled_seconds, estimate.oracle_seconds
        strategy = (
            Strategy.ORACLE
            if compiled > self.minimum_speedup * deferred
            else Strategy.COMPILE
        )
        source = "calibrated"
        if description.certificate.template == _SOCP_TEMPLATE:
            if self.spectral_profile is not None and self.spectral_profile._matches(
                context
            ):
                source = "local spectral profile"
            elif context.batch_spectral:
                source = "calibrated with spectral batching"
        reason = (
            f"{source} {context.solver} {description.certificate.output} for "
            f"{context.expected_resolves} solves "
            f"at tolerance {context.robust_tolerance:g} with all cuts retained, "
            f"estimated compile {compiled:.6g}s vs oracle {deferred:.6g}s "
            f"(required oracle speedup {self.minimum_speedup:g}x)"
        )
        return StrategyDecision(
            strategy, reason, cone, oracle, workload_estimate=estimate
        )
