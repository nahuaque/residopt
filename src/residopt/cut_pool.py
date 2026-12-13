"""Retention and exact duplicate detection for oracle scenarios."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .validation import nonnegative_integer


@dataclass(frozen=True, kw_only=True)
class CutPoolPolicy:
    """Choose the scenario cuts carried into a verified solve.

    Keep the newest cuts subject to both limits. None means unlimited and
    zero starts from the permanent constraints. Neither limit applies to
    cuts added during the solve. Deduplication compares exact scenario
    coordinates within each atom, both at entry and during separation.
    """

    max_retained: int | None = None
    max_per_atom: int | None = None
    deduplicate: bool = False

    def __post_init__(self) -> None:
        for name in ("max_retained", "max_per_atom"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, nonnegative_integer(value, name))
        if not isinstance(self.deduplicate, bool):
            raise ValueError("deduplicate must be a boolean")

    def _needs_selection(self, pool_size: int) -> bool:
        """Skip scanning a pool that cannot exceed either limit."""
        return pool_size > 0 and (
            self.deduplicate
            or (self.max_per_atom is not None and pool_size > self.max_per_atom)
            or (self.max_retained is not None and pool_size > self.max_retained)
        )


type ScenarioKey = tuple[str, tuple[float, ...]]


@dataclass(frozen=True, eq=False, slots=True)
class Scenario:
    atom_id: str
    point: np.ndarray  # The oracle result already owns an immutable snapshot.
    # Optional native row in decision coordinates. Other cuts are canonicalized
    # with the permanent master, including cuts supplied by custom atoms.
    row: tuple[sparse.csr_matrix, float] | None = None

    def key(self) -> ScenarioKey:
        # Numeric equality also treats positive and negative zero as equal.
        return self.atom_id, tuple(self.point.tolist())


def select_cuts(
    cuts: dict[int, Scenario], policy: CutPoolPolicy
) -> tuple[set[int], set[ScenarioKey]]:
    """Return discarded master positions and keys of retained scenarios."""
    discard: set[int] = set()
    seen: set[ScenarioKey] = set()
    counts: dict[str, int] = {}
    retained = 0
    for index, scenario in reversed(cuts.items()):
        count = counts.get(scenario.atom_id, 0)
        if (policy.max_retained is not None and retained >= policy.max_retained) or (
            policy.max_per_atom is not None and count >= policy.max_per_atom
        ):
            discard.add(index)
            continue
        if policy.deduplicate:
            key = scenario.key()
            if key in seen:
                discard.add(index)
                continue
            seen.add(key)
        counts[scenario.atom_id] = count + 1
        retained += 1
    return discard, seen
