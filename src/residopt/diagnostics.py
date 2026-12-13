"""Timing snapshots for compilation and verified solves."""

from dataclasses import dataclass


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

    master_solve, oracle, cut_build, recovery, and constraint_check are disjoint.
    cut_build includes retention, duplicate checks and master rebuilds for cuts.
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

    @property
    def overhead_seconds(self) -> float:
        return max(
            0.0,
            self.total_seconds
            - (
                self.master_solve_seconds
                + self.oracle_seconds
                + self.cut_build_seconds
                + self.recovery_seconds
                + self.constraint_check_seconds
            ),
        )
