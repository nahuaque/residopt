"""Workload planning for batched budget LPs solved with persistent HiGHS."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Literal

import cvxpy as cp

from .atoms import AtomDescription
from .certificates import Strategy
from .cost import StrategyDecision
from .validation import positive_integer


@dataclass(frozen=True)
class LPSelection:
    """Initial workload decision. Counts cover eligible uncertain rows only."""

    plan: Literal["full", "screened", "cuts", "adaptive", "default"]
    reason: str
    expected_resolves: int
    eligible_rows: int
    auxiliary_variables: int
    active_rows: int | None = None
    active_auxiliary_variables: int | None = None
    compiled_auxiliary_variables: int | None = None
    max_compiled_width: int | None = None

    def _decision(self, description: AtomDescription, width: int) -> StrategyDecision:
        """Used only for eligible rows that have passed any nominal screen."""
        compile_row = (
            self.max_compiled_width is None or width <= self.max_compiled_width
        )
        strategy = Strategy.COMPILE if compile_row else Strategy.ORACLE
        return StrategyDecision(
            strategy,
            f"LP selector chose {self.plan} ({self.reason}). "
            f"Use {strategy.value} for row width {width}",
            description.cost.cone_score,
            description.oracle_cost.score if description.oracle_cost else None,
        )


@dataclass(frozen=True, kw_only=True)
class LPStrategySelector:
    """Choose one budget LP plan before emitting any robust counterparts.

    Pass as ResidualCompiler(strategy_selector=...). The heuristic targets
    batched, continuous HiGHS workloads with retained cuts. Small problems
    skip the nominal solve. Larger ones compare the LP expansion of the
    active rows with active_limit. Both limits count auxiliary LP variables.
    """

    full_limit: int = 192
    active_limit: int = 1024

    def __post_init__(self) -> None:
        for field in ("full_limit", "active_limit"):
            object.__setattr__(
                self, field, positive_integer(getattr(self, field), field)
            )

    def _initial(
        self,
        *,
        nominal: cp.Problem,
        x: cp.Variable,
        solver: str | None,
        expected_resolves: int,
        batch_budget: bool,
        built_in: bool,
        widths: list[int],
        screened: bool,
    ) -> LPSelection:
        rows = sum(w > 0 for w in widths)
        size = sum(widths)

        def result(plan, reason):
            return LPSelection(
                plan,
                reason,
                expected_resolves,
                rows,
                size,
                compiled_auxiliary_variables=size if plan == "full" else None,
            )

        if not built_in or not batch_budget:
            return result("default", "requires batched built-in budget rows")
        if not rows:
            return result("default", "no eligible uncertain budget rows")
        if solver != cp.HIGHS:
            return result("default", "requires a HiGHS planning hint")
        if (
            x.attributes["integer"]
            or x.attributes["boolean"]
            or x.sparse_idx is not None
            or nominal.is_mixed_integer()
            or not nominal.is_lp()
        ):
            return result(
                "default", "requires a continuous LP and a dense decision vector"
            )
        if not screened:
            if size <= self.full_limit:
                return result(
                    "full",
                    f"{size} auxiliary variables fit within the full LP limit of {self.full_limit}",
                )
            if any(p.value is None for p in nominal.parameters()):
                return result("full", "nominal parameters have no initial value")
        return result("screened", "measure nominal activity before emitting the LP")

    def _after_screen(
        self,
        initial: LPSelection,
        widths: list[int],
        active: list[bool] | None,
        *,
        promotion_enabled: bool,
    ) -> LPSelection:
        if active is None:
            return replace(
                initial,
                plan="full",
                reason="nominal activity unavailable",
                compiled_auxiliary_variables=initial.auxiliary_variables,
            )
        selected = [w for w, flag in zip(widths, active, strict=True) if w and flag]
        size = sum(selected)
        count = len(selected)
        # Take whole groups so equal-width rows are treated alike, regardless
        # of input order. Leave the wider rows to separation.
        compiled = 0
        cutoff = 0
        for width, rows in sorted(Counter(selected).items()):
            if compiled + width * rows > self.active_limit:
                break
            cutoff = width
            compiled += width * rows
        if size > self.active_limit:
            if initial.expected_resolves == 1 and not promotion_enabled:
                plan, why = "cuts", "one solve"
            else:
                plan = "adaptive"
                why = (
                    "explicit promotion policy"
                    if promotion_enabled
                    else f"{initial.expected_resolves} expected solves"
                )
            reason = f"{count} active rows need {size} auxiliaries, above the limit of {self.active_limit} ({why})"
        else:
            plan = "screened"
            reason = f"{count} active rows need {size} auxiliaries, within the limit of {self.active_limit}"
        return replace(
            initial,
            plan=plan,
            reason=reason,
            active_rows=count,
            active_auxiliary_variables=size,
            compiled_auxiliary_variables=compiled,
            max_compiled_width=cutoff,
        )
