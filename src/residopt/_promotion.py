"""Model-local accounting for the optional budget LP promotion rule."""

from collections import Counter
from dataclasses import dataclass, field
from math import fsum

from .cost import CostAwarePromotionPolicy
from .diagnostics import PromotionDecision, PromotionEstimate


@dataclass
class _Recurrence:
    first_solve: int
    repeats: int = 0
    depths: list[int] = field(default_factory=list)

    def record_depth(self, cuts: int) -> None:
        # depths[k - 1] counts active solves with at least k cuts.
        self.depths.extend([0] * (cuts - len(self.depths)))
        for i in range(cuts):
            self.depths[i] += 1

    def frequency(self, verified: int) -> tuple[float, int, int]:
        opportunities = verified - self.first_solve
        return (self.repeats + 1) / (opportunities + 6), self.repeats, opportunities

    def forecast(self, probability: float, current: int) -> list[float]:
        """Probability of at least k cuts on one future parameter update."""
        active = (self.depths[0] if self.depths else 0) + int(current > 0)
        weight = probability / active
        result = [weight * (n + int(i < current)) for i, n in enumerate(self.depths)]
        result.extend([weight] * (current - len(result)))
        return result


def _include(quiet: list[float], probabilities: list[float]) -> float:
    """Accumulate the probability no row needs each round. Return its decrease."""
    quiet.extend([1.0] * (len(probabilities) - len(quiet)))
    added = 0.0
    for i, p in enumerate(probabilities):
        extra = quiet[i] * p
        quiet[i] -= extra
        added += extra
    return added


@dataclass
class _Rounds:
    """Cut depth per row and the price of an extra separation round."""

    cuts: Counter[str] = field(default_factory=Counter)
    count: int = 0
    seconds: float = 0.0
    master_seconds: float = 0.0
    revised_seconds: float | None = None


@dataclass
class PromotionHistory:
    policy: CostAwarePromotionPolicy
    expected_resolves: int
    verified_solves: int = 0
    _backend: str | None = None
    _rebuild: float | None = None
    _separation: dict[str, float] = field(default_factory=dict)
    _current: dict[str, float] = field(default_factory=dict)
    _priced_solves: dict[str, int] = field(default_factory=dict)
    _rows: dict[str, _Recurrence] = field(default_factory=dict)
    _rounds: _Rounds = field(default_factory=_Rounds)
    _pending: _Rounds = field(default_factory=_Rounds)

    def begin_solve(self) -> None:
        # An unsuccessful solve may have left real cuts in the model, but
        # cannot provide an additional independent workload observation.
        self._current.clear()
        if self.policy.estimate_master_solves:
            self._pending = _Rounds()

    def finish_solve(
        self, cut_ids: set[str], *, deferred: set[str] | None = None
    ) -> None:
        """Count each row at most once, even after several cut rounds."""
        self.verified_solves += 1
        if not self.policy.estimate_recurrence:
            return
        if self.policy.estimate_master_solves:
            cut_ids = set(self._pending.cuts)
            if deferred is not None:
                # Promoted rows can no longer force a shared round.
                for name in self._rows.keys() - deferred:
                    del self._rows[name]
                cut_ids.intersection_update(deferred)
            if self._pending.revised_seconds is not None:
                self._rebuild = self._pending.revised_seconds
            self._rounds.count += self._pending.count
            self._rounds.seconds += self._pending.seconds
            self._rounds.master_seconds += self._pending.master_seconds
        for name in cut_ids:
            if name in self._rows:
                self._rows[name].repeats += 1
            else:
                self._rows[name] = _Recurrence(self.verified_solves)
            if self.policy.estimate_master_solves:
                self._rows[name].record_depth(self._pending.cuts[name])
            if name in self._current:
                self._separation[name] = (
                    self._separation.get(name, 0.0) + self._current[name]
                )
                self._priced_solves[name] = self._priced_solves.get(name, 0) + 1
        self._current.clear()
        if self.policy.estimate_master_solves:
            self._pending = _Rounds()

    def observe_master(self, backend: str, seconds: float, *, rebuilt: bool) -> None:
        # The public LP changes on promotion even if HiGHS updates in place.
        # Use the cold master until we time a solve of the revised master.
        # Switching backends invalidates the prices, not the workload horizon.
        if self._backend != backend:
            self._backend = backend
            self._separation.clear()
            self._priced_solves.clear()
            self._current.clear()
            self._rounds = _Rounds()
            self._pending = _Rounds()
            self._rebuild = None
        if self.policy.estimate_master_solves:
            if rebuilt or (
                self._rebuild is None and self._pending.revised_seconds is None
            ):
                self._pending.revised_seconds = seconds
        elif rebuilt or self._rebuild is None:
            self._rebuild = seconds

    def observe_round(
        self, cut_ids: list[str], seconds: float, *, master_seconds: float = 0.0
    ) -> None:
        """Record one paid cut-only round, including its follow-up master."""
        if self.policy.estimate_master_solves:
            self._pending.cuts.update(cut_ids)
            self._pending.count += 1
            self._pending.seconds += seconds
            self._pending.master_seconds += master_seconds
            return
        share = seconds / len(cut_ids)
        costs = self._current if self.policy.estimate_recurrence else self._separation
        for name in cut_ids:
            costs[name] = costs.get(name, 0.0) + share

    def observe_mixed(self, cut_ids: list[str]) -> None:
        # A simultaneous promotion also required this master. Count cuts
        # for depth, but do not use the duration to price a cut-only round.
        self._pending.cuts.update(cut_ids)

    def _estimate(
        self, name: str, size: int, remaining: int, expansion: float
    ) -> PromotionEstimate:
        total = self._separation.get(name, 0.0) + self._current.get(name, 0.0)
        avoided = total * remaining / (self.verified_solves + 1)
        if not self.policy.estimate_recurrence or not self.verified_solves:
            return PromotionEstimate(name, size, avoided, expansion * size)

        # Count completed solves since the first cut, including quiet
        # updates. A Beta(1, 5) prior tempers sparse repeat histories.
        row = self._rows.get(name) or _Recurrence(self.verified_solves)
        probability, repeats, opportunities = row.frequency(self.verified_solves)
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

    def _decide_rounds(
        self,
        round_number: int,
        candidates: dict[str, int],
        remaining: int,
        expansion: float,
        rebuild: float,
        other_cuts: tuple[str, ...],
        deferred: set[str] | None,
    ) -> PromotionDecision:
        # Only the *extra* cost of the revised master is chargeable. A cut
        # would also require solving a master immediately after this round.
        past, now = self._rounds, self._pending
        count = past.count + now.count
        price = (past.seconds + now.seconds) / count if count else 0.0
        if self.policy.rebuild_seconds is None and count:
            rebuild = max(
                0.0, rebuild - (past.master_seconds + now.master_seconds) / count
            )

        # A candidate left on cuts would receive one now. Use this evidence
        # of depth without committing an observation to the verified history.
        current = now.cuts.copy()
        current.update(other_cuts)
        current.update(candidates.keys())
        quiet = []
        tails = {}
        frequencies = {}
        for name in sorted(self._rows.keys() | current.keys()):
            if deferred is not None and name not in deferred:
                continue
            row = self._rows.get(name) or _Recurrence(self.verified_solves)
            frequency = row.frequency(self.verified_solves)
            probabilities = row.forecast(frequency[0], current[name])
            if name in candidates:
                tails[name] = probabilities
                frequencies[name] = frequency
            else:
                _include(quiet, probabilities)

        # Try prefixes ranked by expected cuts per new LP variable. Starting
        # with all candidates removed, add them back in reverse rank order.
        # Each marginal counts only depth levels still free of other cuts.
        ranked = sorted(
            candidates, key=lambda a: fsum(tails[a]) / candidates[a], reverse=True
        )
        # Sum nonnegative contributions directly so rounding cannot report
        # more avoided masters than the total number predicted.
        background = remaining * fsum(1 - q for q in quiet)
        credit = {}
        for name in reversed(ranked):
            credit[name] = remaining * _include(quiet, tails[name])
        predicted = background + fsum(credit.values())
        estimates = tuple(
            PromotionEstimate(
                name,
                size,
                price * credit[name],
                expansion * size,
                *frequencies[name],
            )
            for name, size in candidates.items()
        )
        net = best = 0.0
        length = 0
        for k, name in enumerate(ranked, 1):
            net += price * credit[name] - expansion * candidates[name]
            if net > best:
                best, length = net, k
        chosen = set(ranked[:length])
        proposed = tuple(name for name in candidates if name in chosen)
        selected = ()
        if not remaining:
            reason = "no remaining solves"
        elif best <= rebuild:
            reason = (
                "avoided master solves do not cover LP expansion and the shared update"
            )
        else:
            selected = proposed
            reason = "avoided master solves cover LP expansion and the shared update"
        return PromotionDecision(
            self.verified_solves + 1,
            round_number,
            remaining,
            estimates,
            rebuild,
            selected,
            reason,
            proposed_atoms=proposed,
            predicted_master_solves=predicted,
            avoided_master_solves=fsum(credit[name] for name in proposed),
            seconds_per_round=price,
        )

    def decide(
        self,
        round_number: int,
        candidates: dict[str, int],
        *,
        other_cuts: tuple[str, ...] = (),
        deferred: set[str] | None = None,
    ) -> PromotionDecision:
        """Estimate saved work from past rounds per solve, including this solve."""
        solve_number = self.verified_solves + 1
        remaining = max(0, self.expected_resolves - solve_number)
        policy = self.policy
        rebuild = policy.rebuild_seconds
        if rebuild is None:
            rebuild = self._pending.revised_seconds
        if rebuild is None:
            rebuild = self._rebuild or 0.0
        # The expanded LP must also be solved immediately after installation.
        expansion = (
            policy.setup_seconds_per_auxiliary
            + (remaining + 1) * policy.solve_seconds_per_auxiliary
        )
        if policy.estimate_master_solves:
            return self._decide_rounds(
                round_number,
                candidates,
                remaining,
                expansion,
                rebuild,
                other_cuts,
                deferred,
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
