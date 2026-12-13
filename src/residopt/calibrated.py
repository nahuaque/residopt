"""Opt-in wall-time estimates for repeated quadratic ellipsoid workloads."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, log, sumprod
from numbers import Real

from .atoms import AtomDescription, _quadratic_cost, _SDP_TEMPLATE, _SOCP_TEMPLATE
from .certificates import CertificateLabel, Strategy
from .cost import StrategyContext, StrategyDecision, WorkloadEstimate, _score_strategy
from .validation import positive_scalar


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
class CalibratedSelector:
    """Opt into a CLARABEL profile measured with default cut retention.

    Compare the cost of compilation to deferred oracle separation. Use the
    ordinary score rule outside the training range. The compiler checks
    certificate eligibility, cone limits and nominal activity independently.
    """

    minimum_speedup: float = 1.5

    def __post_init__(self) -> None:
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
            or not _in_profile(oracle.dimension, context)
            or description.cost != _quadratic_cost(oracle.dimension, cert.template)
        ):
            return None
        if cert.template == _SOCP_TEMPLATE:
            return _estimate(oracle.dimension, context, _SOCP_COEFFICIENTS)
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
        reason = (
            f"calibrated {context.solver} {description.certificate.output} for "
            f"{context.expected_resolves} solves "
            f"at tolerance {context.robust_tolerance:g} with all cuts retained, "
            f"estimated compile {compiled:.6g}s vs oracle {deferred:.6g}s "
            f"(required oracle speedup {self.minimum_speedup:g}x)"
        )
        return StrategyDecision(
            strategy, reason, cone, oracle, workload_estimate=estimate
        )
