"""Timing snapshots for compilation and verified solves."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetPromotion:
    """One permanent LP rewrite installed during a verified solve attempt."""

    atom_id: str
    round_number: int
    violations: int
    cuts_retired: int


@dataclass(frozen=True)
class PromotionEstimate:
    """Estimated costs and chance of a new cut per future solve, if modeled."""

    atom_id: str
    auxiliary_variables: int
    avoided_seconds: float
    expansion_seconds: float
    cut_probability: float | None = None
    repeat_solves: int = 0
    opportunities: int = 0


@dataclass(frozen=True)
class PromotionDecision:
    """One cost comparison, before committing any changes to the master.

    Optional master counts cover future separation rounds under the
    current plan and the proposed batch, before the shared cost test.
    """

    solve_number: int
    round_number: int
    remaining_solves: int
    estimates: tuple[PromotionEstimate, ...]
    rebuild_seconds: float
    selected_atoms: tuple[str, ...]
    reason: str
    proposed_atoms: tuple[str, ...] = ()
    predicted_master_solves: float | None = None
    avoided_master_solves: float | None = None
    seconds_per_round: float | None = None


@dataclass(frozen=True)
class HighsStats:
    """Native work during one persistent solve, summed over master rounds.

    Promotion updates count in-place batches, included in reuses. Basis
    counts refer to a valid simplex basis immediately before reoptimization.
    """

    builds: int = 0
    reuses: int = 0
    costs_updated: int = 0
    row_bounds_updated: int = 0
    column_bounds_updated: int = 0
    cuts_appended: int = 0
    cuts_deleted: int = 0
    promotion_updates: int = 0
    promotion_columns: int = 0
    promotion_rows: int = 0
    bases_preserved: int = 0
    bases_repaired: int = 0


@dataclass(frozen=True)
class CompilationTiming:
    """Total compilation time, including the optional nominal screen.

    Nominal solve and screening oracle times are subsets of total_seconds.
    """

    total_seconds: float = 0.0
    nominal_solve_seconds: float = 0.0
    screening_oracle_seconds: float = 0.0


@dataclass(frozen=True)
class OracleStats:
    """Per-atom calls and iterations, splitting shared batch time equally."""

    atom_id: str
    calls: int = 0
    iterations: int = 0
    seconds: float = 0.0


@dataclass(frozen=True)
class SolveTiming:
    """Wall-clock phase times and explicitly overlapping diagnostic subsets.

    Master, oracle, cut, promotion, recovery and constraint checks are disjoint.
    cut_build includes retention, duplicate checks and CVXPY rebuilds for cuts.
    master_solve includes native HiGHS updates and cut synchronization.
    solver_core is a subset of master_solve (None if any solver omits its time).
    final_verification is the terminal oracle pass plus its constraint check,
    so is already included in oracle and constraint_check. It is zero if the
    terminal verification pass was never reached.
    """

    total_seconds: float = 0.0
    master_solve_seconds: float = 0.0
    solver_core_seconds: float | None = None
    oracle_seconds: float = 0.0
    cut_build_seconds: float = 0.0
    recovery_seconds: float = 0.0
    constraint_check_seconds: float = 0.0
    final_verification_seconds: float = 0.0
    promotion_seconds: float = 0.0

    @property
    def overhead_seconds(self) -> float:
        return max(
            0.0,
            self.total_seconds
            - (
                self.master_solve_seconds
                + self.oracle_seconds
                + self.cut_build_seconds
                + self.promotion_seconds
                + self.recovery_seconds
                + self.constraint_check_seconds
            ),
        )
