"""The two standalone benchmark families must measure the same work."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import _standalone as bench
from benchmarks import ellipsoid_support as linear
from benchmarks import quadratic_ellipsoid as quadratic
from benchmarks.decision_rule import is_verified, load_rows, row_family


@pytest.mark.parametrize(
    "module,one_shot,workload",
    [
        (linear, linear.SCALE_CONFIGS[1], linear.AMORTIZATION_CONFIGS[1]),
        (linear, linear.ACTIVITY_SWEEP_CONFIGS[3], linear.AMORTIZATION_CONFIGS[0]),
        (
            quadratic,
            next(c for c in quadratic.GRID_CONFIGS if c.name == "q_grid_m12_d8"),
            quadratic.AMORTIZATION_CONFIGS[0],
        ),
    ],
)
def test_review_overlap_has_same_identity_across_suites(module, one_shot, workload):
    first = module.build_instance(one_shot)
    second = module.build_instance(workload)
    assert one_shot.name != workload.name
    assert bench.base_problem_id(first) == bench.base_problem_id(second)


@pytest.mark.parametrize("module", [linear, quadratic])
def test_hash_uses_numerical_inputs_and_ignores_cache_and_policy(module):
    instance = module.build_instance(module.SMOKE_CONFIGS[0])
    identity = bench.base_problem_id(instance)
    atom, *others = instance.atoms
    atom.oracle(np.zeros(len(atom.g)))
    renamed = replace(atom, atom_id="different", oracle_calls_estimate=123)
    if module is quadratic:
        assert atom.formulation == "sdp"
        renamed = replace(renamed, formulation="socp")
    alternate = replace(
        instance, atoms=(renamed, *others), A=np.asfortranarray(instance.A)
    )
    assert bench.base_problem_id(alternate) == identity
    changes = [
        dict(y=instance.y + 1),
        dict(A=instance.A + 1),
        dict(eta=instance.eta + 1),
        dict(atoms=(replace(atom, h=np.nextafter(atom.h, np.inf)), *others)),
    ]
    for change in changes:
        assert bench.base_problem_id(replace(instance, **change)) != identity


@pytest.mark.parametrize("module", [linear, quadratic])
def test_screen_and_arms_are_cold_but_each_workload_reuses_preparation(
    module, monkeypatch
):
    config = module.SMOKE_CONFIGS[0]
    instance = module.build_instance(config)
    atom_cls = type(instance.atoms[0])
    oracle = atom_cls.oracle
    first_calls = []

    def observe(atom, *args, **kwargs):
        if "_ellipsoid_factor" not in vars(atom):
            assert "_quadratic_ball" not in vars(atom)
            first_calls.append(atom)
        return oracle(atom, *args, **kwargs)

    monkeypatch.setattr(atom_cls, "oracle", observe)
    rows = bench.amortization_rows(
        config, instance, "CLARABEL", [instance.y] * 2, ["lazy"]
    )
    assert len(rows) == 4
    assert len(first_calls) == (1 + len(rows)) * config.m
    assert len(set(map(id, first_calls))) == len(first_calls)
    assert all("_ellipsoid_factor" not in vars(a) for a in instance.atoms)
    for row in rows:
        assert row.feasible_rate == 1
        assert row.cold_seconds > 0
        assert row.warm_seconds == pytest.approx(row.median_warm_seconds)
        assert row.total_seconds == pytest.approx(row.cold_seconds + row.warm_seconds)
        assert row.oracle_calls >= config.m
        assert row.verification_seconds > 0
        assert (
            row.total_seconds
            >= row.build_seconds + row.solve_wall_seconds + row.oracle_seconds
        )


def test_elapsed_clock_includes_initial_new_and_reused_cuts_and_overhead(monkeypatch):
    config = linear.SMOKE_CONFIGS[0]
    instance = linear.build_instance(config)
    now = 0
    original_model = bench.regression_model
    original_cut = bench.scenario_cut
    original_verify = bench._verify

    def model(*args):
        nonlocal now
        now += 10
        return original_model(*args)

    def cut(*args):
        nonlocal now
        now += 1
        return original_cut(*args)

    def verify(*args):
        nonlocal now
        result = original_verify(*args)
        # Work outside all diagnostic phase timers.
        now += 5
        return result

    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(bench, "regression_model", model)
    monkeypatch.setattr(bench, "scenario_cut", cut)
    monkeypatch.setattr(bench, "_verify", verify)
    arm = bench.measure_arm(
        config,
        instance,
        "CLARABEL",
        baseline="eager",
        y_values=[instance.y, instance.y],
        warm_cuts=True,
    )
    cold, warm = arm.solves
    assert warm.cuts >= cold.cuts > 0
    for trace in arm.solves:
        assert trace.build_seconds == 10 + trace.cuts
        assert trace.total_seconds == trace.build_seconds + 5
    assert arm.total_seconds == 30 + cold.cuts + warm.cuts
    compiled = bench.measure_arm(config, instance, "CLARABEL")
    assert compiled.solves[0].build_seconds == 10
    assert compiled.total_seconds == 15


@pytest.mark.parametrize("module,family", [(linear, "socp"), (quadratic, "quadratic")])
def test_summary_and_workload_are_consistent_validation_inputs(
    tmp_path, module, family
):
    config = module.SMOKE_CONFIGS[0]
    kwargs = {"inner_tolerance": config.robust_tolerance} if module is linear else {}
    trials = [
        module.run_trial(
            config, "CLARABEL", repeat=i, baseline="eager", cut_policy="all", **kwargs
        )
        for i in range(2)
    ]
    summary = module.summarize_trials(trials)
    workload = module.run_amortization_suite(
        [config], "CLARABEL", workload_size=1, baselines=["lazy"]
    )
    assert all(
        row.warm_seconds == 0 and row.median_warm_seconds is None for row in workload
    )
    single, repeated = tmp_path / "one.csv", tmp_path / "many.csv"
    module.write_csv(single, summary)
    module.write_csv(repeated, workload)
    rows = load_rows([single, repeated], include_infeasible=False)
    assert len(rows) == 4
    for _, row in rows:
        assert is_verified(row)
        assert row_family(row) == family
        assert row["base_problem_id"] == trials[0].base_problem_id
        assert row["timing_protocol"] == bench.TIMING_PROTOCOL
        assert float(row["compiled_core_oracle_seconds"]) > 0
        assert float(row["core_uplift"]) == pytest.approx(
            float(row["baseline_core_oracle_seconds"])
            / float(row["compiled_core_oracle_seconds"])
        )
        assert float(row["uplift"]) == pytest.approx(
            float(row["baseline_total_seconds"]) / float(row["compiled_total_seconds"])
        )


@pytest.mark.parametrize("module", [linear, quadratic])
def test_exhausted_cut_loop_and_loose_tolerance_are_not_verified(module):
    config = module.SMOKE_CONFIGS[0]
    instance = module.build_instance(config)
    for opts, expected in [
        (dict(inner_tolerance=1e6), "inner_verified_final_infeasible"),
        (dict(inner_tolerance=1e-8), "iteration_limit"),
    ]:
        trace = bench.measure_arm(
            replace(config, max_iters=1), instance, "CLARABEL", baseline="lazy", **opts
        ).solves[0]
        assert trace.status == expected
        assert trace.diagnostics.violated_count > 0
        assert not trace.feasible
