"""Model-local accounting for the optional budget LP promotion rule."""

from dataclasses import dataclass, field
from math import fsum

from .cost import CostAwarePromotionPolicy
from .diagnostics import PromotionDecision, PromotionEstimate


@dataclass
class PromotionHistory:
    policy: CostAwarePromotionPolicy
    expected_resolves: int
    verified_solves: int = 0
    _backend: str | None = None
    _rebuild: float = 0.0
    _separation: dict[str, float] = field(default_factory=dict)

    def observe_master(self, backend: str, seconds: float, *, rebuilt: bool) -> None:
        # A cold master is a conservative proxy until we observe a rebuild.
        # Switching backends invalidates the prices, not the workload horizon.
        if self._backend != backend:
            self._backend = backend
            self._separation.clear()
            self._rebuild = seconds
        elif rebuilt:
            self._rebuild = seconds

    def observe_round(self, cut_ids: list[str], seconds: float) -> None:
        """Split one paid cut-only round, including its follow-up master."""
        share = seconds / len(cut_ids)
        for name in cut_ids:
            self._separation[name] = self._separation.get(name, 0.0) + share

    def decide(
        self, round_number: int, candidates: dict[str, int]
    ) -> PromotionDecision:
        """Estimate saved work from past rounds per solve, including this solve."""
        solve_number = self.verified_solves + 1
        remaining = max(0, self.expected_resolves - solve_number)
        policy = self.policy
        rebuild = policy.rebuild_seconds
        if rebuild is None:
            rebuild = self._rebuild
        # The expanded LP must also be solved immediately after installation.
        expansion = (
            policy.setup_seconds_per_auxiliary
            + (remaining + 1) * policy.solve_seconds_per_auxiliary
        )
        estimates = tuple(
            PromotionEstimate(
                name,
                size,
                self._separation.get(name, 0.0) * remaining / solve_number,
                expansion * size,
            )
            for name, size in candidates.items()
        )
        # For additive row costs and a shared fixed cost, include every row
        # with positive marginal savings or skip the entire batch.
        worthwhile = tuple(
            e for e in estimates if e.avoided_seconds > e.expansion_seconds
        )
        selected = ()
        if not remaining:
            reason = "no remaining solves"
        elif not worthwhile:
            reason = "no row covers its LP expansion"
        elif (
            fsum(e.avoided_seconds - e.expansion_seconds for e in worthwhile) <= rebuild
        ):
            reason = "savings do not cover the shared rebuild"
        else:
            reason = "savings exceed LP expansion and the shared rebuild"
            selected = tuple(e.atom_id for e in worthwhile)
        return PromotionDecision(
            solve_number, round_number, remaining, estimates, rebuild, selected, reason
        )
