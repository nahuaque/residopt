from itertools import count
from unittest.mock import patch

import cvxpy as cp
import pytest

from residopt import EllipsoidSupportAtom, ResidualCompiler, RobustSolveError


def make_model(*, oracle=True, screened=False):
    x = cp.Variable(1)
    atom = EllipsoidSupportAtom("bound", [[1.0]], 1.0, [[1.0]], [0.0], [0.0], 1.0)
    compiler = ResidualCompiler(max_cone_score=0 if oracle else None)
    method = compiler.compile_screened_problem if screened else compiler.compile_problem
    return method(
        objective=cp.sum_squares(x - 2),
        x=x,
        atoms=[atom],
        **({"solver": "CLARABEL"} if screened else {}),
    )


def clock():
    ticks = count()
    return lambda: next(ticks) / 1000


@pytest.mark.parametrize("oracle", [False, True])
def test_phase_times_and_oracle_counters_are_consistent(oracle):
    with patch("residopt.compiler.perf_counter", side_effect=clock()):
        model = make_model(oracle=oracle)
        model.solve(solver="CLARABEL")
    report = model.solve_report
    timing = report.timing
    assert report.oracle_stats[0].calls == report.rounds
    assert report.oracle_stats[0].seconds == pytest.approx(timing.oracle_seconds)
    assert timing.master_solve_seconds > 0
    assert timing.oracle_seconds > 0
    assert timing.cut_build_seconds > 0 if oracle else timing.cut_build_seconds == 0
    assert timing.recovery_seconds == 0
    assert timing.final_verification_seconds > 0
    assert (
        timing.final_verification_seconds
        <= timing.oracle_seconds + timing.constraint_check_seconds + 1e-12
    )
    phases = (
        timing.master_solve_seconds
        + timing.oracle_seconds
        + timing.cut_build_seconds
        + timing.recovery_seconds
        + timing.constraint_check_seconds
    )
    assert timing.total_seconds == pytest.approx(phases + timing.overhead_seconds)
    assert model.compilation_timing.total_seconds > 0


def test_nominal_screen_cost_is_part_of_compilation():
    with patch("residopt.compiler.perf_counter", side_effect=clock()):
        model = make_model(screened=True)
    timing = model.compilation_timing
    assert timing.nominal_solve_seconds > 0
    assert timing.screening_oracle_seconds > 0
    assert (
        timing.total_seconds
        >= timing.nominal_solve_seconds + timing.screening_oracle_seconds
    )


def test_failure_records_time_and_missing_solver_core_time():
    model = make_model()
    with patch("residopt.compiler.perf_counter", side_effect=clock()):
        with pytest.raises(RobustSolveError):
            model.solve(solver="NOT_A_SOLVER")
    timing = model.solve_report.timing
    assert timing.master_solve_seconds > 0
    assert timing.solver_core_seconds is None
    assert timing.oracle_seconds == timing.final_verification_seconds == 0


def test_failed_oracle_call_is_counted_and_timed():
    model = make_model()
    with (
        patch.object(model.atoms[0], "oracle", side_effect=ValueError("failed oracle")),
        patch("residopt.compiler.perf_counter", side_effect=clock()),
    ):
        with pytest.raises(RobustSolveError):
            model.solve(solver="CLARABEL")
    report = model.solve_report
    assert report.oracle_stats[0].calls == 1
    assert report.oracle_stats[0].seconds > 0
    assert report.timing.oracle_seconds == report.oracle_stats[0].seconds


def test_each_solve_gets_fresh_timing_and_counter_snapshots():
    model = make_model()
    model.solve(solver="CLARABEL")
    first = model.solve_report
    model.solve(solver="CLARABEL")
    assert first.oracle_stats[0].calls == 2
    assert model.solve_report.oracle_stats[0].calls == 1
    assert first.timing is not model.solve_report.timing
