"""Model-local accounting for the optional budget LP promotion rule."""

from dataclasses import dataclass, field
from math import fsum

from .cost import CostAwarePromotionPolicy
from .diagnostics import PromotionDecision, PromotionEstimate


@dataclass
class _Recurrence:
    first_solve: int
    repeats: int = 0


@dataclass
class PromotionHistory:
    policy: CostAwarePromotionPolicy
    expected_resolves: int
    verified_solves: int = 0
    _backend: str | None = None
    _rebuild: float = 0.0
    _separation: dict[str, float] = field(default_factory=dict)
    _current: dict[str, float] = field(default_factory=dict)
    _priced_solves: dict[str, int] = field(default_factory=dict)
    _rows: dict[str, _Recurrence] = field(default_factory=dict)

    def begin_solve(self) -> None:
        # An unsuccessful solve may have left real cuts in the model, but
        # cannot provide an additional independent workload observation.
        self._current.clear()

    def finish_solve(self, cut_ids: set[str]) -> None:
        """Count each row at most once, even after several cut rounds."""
        self.verified_solves += 1
        if not self.policy.estimate_recurrence:
            return
        for name in cut_ids:
            if name in self._rows:
                self._rows[name].repeats += 1
            else:
                self._rows[name] = _Recurrence(self.verified_solves)
            if name in self._current:
                self._separation[name] = (
                    self._separation.get(name, 0.0) + self._current[name]
                )
                self._priced_solves[name] = self._priced_solves.get(name, 0) + 1
        self._current.clear()

    def observe_master(self, backend: str, seconds: float, *, rebuilt: bool) -> None:
        # The public LP changes on promotion even if HiGHS updates in place.
        # Use the cold master until we time a solve of the revised master.
        # Switching backends invalidates the prices, not the workload horizon.
        if self._backend != backend:
            self._backend = backend
            self._separation.clear()
            self._priced_solves.clear()
            self._current.clear()
            self._rebuild = seconds
        elif rebuilt:
            self._rebuild = seconds

    def observe_round(self, cut_ids: list[str], seconds: float) -> None:
        """Split one paid cut-only round, including its follow-up master."""
        share = seconds / len(cut_ids)
        costs = self._current if self.policy.estimate_recurrence else self._separation
        for name in cut_ids:
            costs[name] = costs.get(name, 0.0) + share

    def _estimate(
        self, name: str, size: int, remaining: int, expansion: float
    ) -> PromotionEstimate:
        total = self._separation.get(name, 0.0) + self._current.get(name, 0.0)
        avoided = total * remaining / (self.verified_solves + 1)
        if not self.policy.estimate_recurrence or not self.verified_solves:
            return PromotionEstimate(name, size, avoided, expansion * size)

        # Count completed solves since the first cut, including quiet
        # updates. A Beta(1, 5) prior tempers sparse repeat histories.
        row = self._rows.get(name)
        repeats = row.repeats if row else 0
        opportunities = self.verified_solves - row.first_solve if row else 0
        probability = (repeats + 1) / (opportunities + 6)
        # Price one active solve, however many separation rounds it needed.
        # The recurrence estimate may discount but never increase the old forecast.
        priced = self._priced_solves.get(name, 0) + int(name in self._current)
        if priced:
            avoided = min(avoided, total / priced * probability * remaining)
        return PromotionEstimate(
            name,
            size,
            avoided,
            expansion * size,
            probability,
            repeats,
            opportunities,
        )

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
            self._estimate(name, size, remaining, expansion)
            for name, size in candidates.items()
        )
        # For additive row costs and a shared fixed cost, include every row
        # with positive marginal savings or skip the entire batch.
        worthwhile = tuple(
            e for e in estimates if e.avoided_seconds > e.expansion_seconds
        )
        selected = ()
        shared = (
            "shared master update"
            if policy.incremental_highs and self._backend == "persistent_highs"
            else "shared rebuild"
        )
        if not remaining:
            reason = "no remaining solves"
        elif not worthwhile:
            reason = "no row covers its LP expansion"
        elif (
            fsum(e.avoided_seconds - e.expansion_seconds for e in worthwhile) <= rebuild
        ):
            reason = f"savings do not cover the {shared}"
        else:
            reason = f"savings exceed LP expansion and the {shared}"
            selected = tuple(e.atom_id for e in worthwhile)
        return PromotionDecision(
            solve_number, round_number, remaining, estimates, rebuild, selected, reason
        )
