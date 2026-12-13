"""LP planning must preserve compiler restrictions and verified solves."""

from dataclasses import FrozenInstanceError, asdict
import json
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    BudgetedLinearAtom,
    BudgetPromotionPolicy,
    BudgetSupportAtom,
    CutPoolPolicy,
    EllipsoidSupportAtom,
    LPSelection,
    LPStrategySelector,
    ResidualCompiler,
    Strategy,
)


def row(name="usage", coefficients=(1, 1), rhs=1):
    return BudgetedLinearAtom(name, np.zeros(len(coefficients)), coefficients, 1, rhs)


def build(
    atoms,
    *,
    selector=LPStrategySelector(),
    solves=1,
    screen=False,
    solver="HIGHS",
    options=None,
    **settings,
):
    n = atoms[0].nominal.size
    x = cp.Variable(n, nonneg=True)
    c = cp.Parameter(n, value=np.ones(n))
    compiler = ResidualCompiler(
        strategy_selector=selector, expected_resolves=solves, **settings
    )
    method = compiler.compile_screened_problem if screen else compiler.compile_problem
    model = method(
        x=x,
        objective=c @ x,
        minimize=False,
        atoms=iter(atoms),
        base_constraints=iter([x <= 2]),
        solver=solver,
        **(options or {}),
    )
    return model, c


@pytest.mark.parametrize("bad", [True, np.bool_(False), -1, 0, 3.5, None, "5"])
@pytest.mark.parametrize("field", ["full_limit", "active_limit"])
def test_selector_validates_limits(field, bad):
    with pytest.raises(ValueError, match=field):
        LPStrategySelector(**{field: bad})


def test_small_lp_skips_screen_and_preserves_auditable_plan():
    atoms = [row("a"), row("slack", rhs=3)]
    with patch.object(cp.Problem, "solve", side_effect=AssertionError):
        m, _ = build(atoms, selector=LPStrategySelector(full_limit=np.int64(6)))
        ordinary, _ = build(atoms, selector=None)
    assert ordinary.lp_selection is None
    selection = m.lp_selection
    assert isinstance(selection, LPSelection) and selection.plan == "full"
    assert selection.eligible_rows == 2 and selection.active_rows is None
    assert selection.compiled_auxiliary_variables == selection.auxiliary_variables == 6
    assert m.screening_status is None and not m.screened_atoms
    assert m.compilation_timing.nominal_solve_seconds == 0
    assert m.exact_certificates and m.budget_batches == (("a", "slack"),)
    assert all("LP selector" in d.reason for d in m.decisions)
    assert all(d.workload_estimate is None for d in m.decisions)
    assert m.solve(backend="persistent_highs") == pytest.approx(2)
    with pytest.raises(FrozenInstanceError):
        selection.plan = "cuts"
    json.dumps(asdict(selection), allow_nan=False)


@pytest.mark.parametrize("explicit", [True, False])
def test_one_screen_keeps_narrow_active_row_and_checks_inactive_rows(explicit):
    # A and B have disjoint support. B is strictly slack at the nominal optimum.
    atoms = [row("a", (1, 0)), row("b", (0, -1))]
    selector = LPStrategySelector(full_limit=20 if explicit else 3, active_limit=2)
    options = dict(solve_kwargs={"primal_feasibility_tolerance": 1e-8})
    original = cp.Problem.solve
    with patch.object(
        cp.Problem, "solve", autospec=True, side_effect=original
    ) as solve:
        m, _ = build(atoms, selector=selector, screen=explicit, options=options)
    assert solve.call_count == 1
    assert solve.call_args.kwargs == {"solver": "HIGHS", **options["solve_kwargs"]}
    plan = m.lp_selection
    assert plan.plan == "screened" and plan.eligible_rows == 2
    assert plan.active_rows == 1 and plan.active_auxiliary_variables == 2
    assert plan.max_compiled_width == 2
    assert m.screened_active_count == 1
    assert [s.selected_for_compilation for s in m.screened_atoms] == [True, False]
    assert [d.strategy for d in m.decisions] == [Strategy.COMPILE, Strategy.ORACLE]
    assert m.compilation_timing.nominal_solve_seconds > 0
    assert m.compilation_timing.screening_oracle_seconds > 0
    assert m.solve(backend="persistent_highs") == pytest.approx(3)
    assert len(m.solve_report.checks) == 2 and m.solve_report.robust_feasible


def test_screen_does_not_confuse_zero_activity_with_missing_activity():
    m, _ = build([row(rhs=3)], screen=True)
    assert m.lp_selection.plan == "screened" and m.lp_selection.active_rows == 0
    assert m.lp_selection.compiled_auxiliary_variables == 0
    assert not m.is_fully_compiled
    assert m.solve(backend="persistent_highs") == pytest.approx(4)
    assert m.solve_report.rounds == 1 and m.solve_report.robust_feasible


def test_deferred_inactive_row_binds_after_margin_change():
    x = cp.Variable(3, nonneg=True)
    c = cp.Parameter(3, value=[1, -1, -1])
    m = ResidualCompiler(
        strategy_selector=LPStrategySelector(full_limit=2),
        expected_resolves=2,
    ).compile_problem(
        x=x,
        objective=c @ x,
        minimize=False,
        base_constraints=[x <= 2],
        atoms=[row("a", (1, 0, 0)), row("b", (0, 1, 1))],
        solver="HIGHS",
    )
    assert m.lp_selection.active_rows == 1 and m.lp_selection.plan == "screened"
    assert m.solve(backend="persistent_highs") == pytest.approx(1)
    c.value = [1, 1, 1]
    assert m.solve(backend="persistent_highs") == pytest.approx(3)
    assert m.solve_report.cuts_added == 2 and not m.solve_report.promotions
    assert m.solve_report.highs.builds == 0
    assert m.solve_report.robust_feasible and len(m.solve_report.checks) == 2


@pytest.mark.parametrize("seed", range(6))
def test_signed_fractional_repeated_lp_matches_full_under_pruning(seed):
    rng = np.random.default_rng(seed)
    x = cp.Variable(8)
    c = cp.Parameter(8, value=rng.normal(size=8))
    a = rng.uniform(-0.2, 0.2, (12, 8))
    d = rng.uniform(-2, 2, a.shape)
    d[::2, 3:] = 0
    caps = rng.uniform(0.3, 1.3, 12)
    atoms = [
        BudgetedLinearAtom(str(i), a[i], d[i], 1.5, caps[i]) for i in range(len(a))
    ]
    opts = dict(
        x=x,
        objective=c @ x,
        base_constraints=[x >= -1, x <= 1],
        atoms=atoms,
        solver="HIGHS",
    )
    ref = ResidualCompiler(batch_budget=False).compile_problem(**opts)
    m = ResidualCompiler(
        strategy_selector=LPStrategySelector(full_limit=1, active_limit=24),
        expected_resolves=5,
    ).compile_problem(**opts)
    assert m.lp_selection.plan in ("adaptive", "screened")
    for step in range(5):
        if step:
            c.value = rng.normal(size=8)
        expected = ref.solve(solver="HIGHS", robust_tolerance=1e-6)
        value = m.solve(
            backend="persistent_highs",
            robust_tolerance=1e-6,
            cut_pool=CutPoolPolicy(max_per_atom=1, deduplicate=True),
        )
        assert value == pytest.approx(expected, abs=1e-6, rel=0)
        top = np.sort(np.maximum(d * x.value, 0), axis=1)
        assert max(a @ x.value + top[:, -1] + 0.5 * top[:, -2] - caps) <= 1e-6
        assert m.solve_report.robust_feasible and len(m.solve_report.checks) == 12


@pytest.mark.parametrize("backend", ["persistent_highs", "cvxpy"])
@pytest.mark.parametrize("solves,plan", [(1, "cuts"), (2, "adaptive")])
def test_equal_width_groups_are_indivisible_and_horizon_controls_promotion(
    backend, solves, plan
):
    m, c = build(
        [row("a", (1, 1, 0, 0)), row("b", (0, 0, 1, 1))],
        selector=LPStrategySelector(full_limit=5, active_limit=3),
        solves=solves,
    )
    initial = m.lp_selection
    assert initial.plan == plan and initial.expected_resolves == solves
    assert initial.active_auxiliary_variables == initial.auxiliary_variables == 6
    assert initial.max_compiled_width == initial.compiled_auxiliary_variables == 0
    assert all(s.active and not s.selected_for_compilation for s in m.screened_atoms)
    assert all(d.strategy is Strategy.ORACLE for d in m.decisions)
    opts = dict(backend=backend, solver="HIGHS", robust_tolerance=1e-6)
    assert m.solve(**opts) == pytest.approx(4)
    assert m.solve_report.robust_feasible
    if plan == "cuts":
        assert not m.solve_report.promotions and m.solve_report.cut_pool_size == 4
        assert not m.is_fully_compiled
    else:
        assert m.solve_report.promoted_atoms == ("a", "b")
        assert m.solve_report.cut_pool_size == 0 and m.exact_certificates
        assert all("LP selector" in d.reason for d in m.decisions)
        c.value = [1, -1, 1, -1]
        assert m.solve(**opts) == pytest.approx(2)
        assert m.solve_report.rounds == 1 and not m.solve_report.promotions
    assert m.lp_selection is initial


@pytest.mark.parametrize("reverse", [True, False])
def test_mixed_width_policy_packs_short_rows_and_promotes_wide_row(reverse):
    narrow = row("narrow", (1, 0, 0, 0))
    wide = row("wide", (0, 1, 1, 1))
    support = BudgetSupportAtom("support", 1, [[1, 0, 0, 0]], [0], np.zeros(4), 1)
    atoms = [wide, narrow, support] if reverse else [narrow, support, wide]
    m, _ = build(
        atoms, selector=LPStrategySelector(full_limit=2, active_limit=4), solves=3
    )
    sel = m.lp_selection
    assert sel.plan == "adaptive"
    assert sel.eligible_rows == sel.active_rows == 3
    assert sel.auxiliary_variables == sel.active_auxiliary_variables == 8
    assert sel.compiled_auxiliary_variables == 4 and sel.max_compiled_width == 2
    assert m.budget_batches == (("narrow", "support"),)
    assert [a.atom_id for a in m.oracle_atoms] == ["wide"]
    assert m.solve(backend="persistent_highs") == pytest.approx(4)
    assert m.solve_report.promoted_atoms == ("wide",)
    assert len(m.solve_report.checks) == 3 and m.exact_certificates


def test_explicit_promotion_policy_and_cut_retention_survive_selection():
    m, _ = build(
        [row(coefficients=(1, 1, 1))],
        selector=LPStrategySelector(full_limit=2, active_limit=2),
        budget_promotion=BudgetPromotionPolicy(after_violations=3),
    )
    assert m.lp_selection.plan == "adaptive"
    assert m.solve(
        backend="persistent_highs", cut_pool=CutPoolPolicy(deduplicate=True)
    ) == pytest.approx(3)
    assert m.solve_report.promotions[0].violations == 3
    assert m.solve_report.cuts_retired == 2


@pytest.mark.parametrize(
    "limit",
    [
        dict(max_cone_score=0),
        dict(acceptable_labels=[]),
        dict(acceptable_models=["other"]),
    ],
)
def test_hard_exclusions_block_both_rewriting_and_promotion(limit):
    m, _ = build(
        [row()],
        selector=LPStrategySelector(full_limit=1, active_limit=1),
        solves=5,
        **limit,
    )
    assert m.lp_selection.plan == "default" and m.lp_selection.eligible_rows == 0
    assert m.screening_status is None
    assert m.solve(backend="persistent_highs") == pytest.approx(2)
    assert m.solve_report.cut_pool_size == 2 and not m.solve_report.promotions


def test_partial_cap_and_deterministic_rows_do_not_consume_size_limits():
    atoms = [
        row("a", (1, 0, 0)),
        row("wide", (0, 1, 1)),
        BudgetedLinearAtom("zero", [1, 0, 0], [0, 1, 1], 0, 1),
        row("empty", (0, 0, 0)),
    ]
    m, _ = build(atoms, max_cone_score=4, selector=LPStrategySelector(full_limit=2))
    assert m.lp_selection.plan == "full"
    assert m.lp_selection.eligible_rows == 1 and m.lp_selection.auxiliary_variables == 2
    assert [a.atom_id for a in m.oracle_atoms] == ["wide"]
    assert "maximum" in m.decisions[1].reason
    assert m.solve(backend="persistent_highs") == pytest.approx(3)
    assert m.solve_report.cuts_added == 2 and not m.solve_report.promotions


@pytest.mark.parametrize(
    "kwargs", [dict(solver=None), dict(solver="CLARABEL"), dict(batch_budget=False)]
)
def test_unmeasured_configuration_falls_back_to_score_rule(kwargs):
    m, _ = build([row()], selector=LPStrategySelector(full_limit=1), **kwargs)
    ordinary, _ = build([row()], selector=None, **kwargs)
    assert m.lp_selection.plan == "default" and m.decisions == ordinary.decisions
    assert m.screening_status is None
    assert m.solve(solver="HIGHS") == pytest.approx(2)


@pytest.mark.parametrize(
    "case",
    [
        "integer",
        "other_integer",
        "quadratic",
        "soc",
        "custom",
        "override",
        "mixed",
        "sparse",
    ],
)
def test_unsupported_models_never_request_an_automatic_screen(case):
    class Custom(BudgetedLinearAtom):
        pass

    x = cp.Variable(
        2, integer=case == "integer", sparsity=([0],) if case == "sparse" else False
    )
    base = [x >= 0, x <= 2]
    if case == "other_integer":
        base.append(cp.Variable(boolean=True) <= 1)
    if case == "soc":
        base.append(cp.norm(x) <= 2)
    objective = cp.sum_squares(x) if case == "quadratic" else -cp.sum(x)
    atoms = [row()]
    if case == "custom":
        atoms.append(Custom("other", [0, 0], [1, 1], 1, 1))
    if case == "override":
        atoms[0].oracle = atoms[0].oracle
    if case == "mixed":
        atoms.append(EllipsoidSupportAtom("second", [[1]], 1, [[1, 0]], [0], [0, 0], 1))
    opts = dict(
        x=x, objective=objective, base_constraints=base, atoms=atoms, solver="HIGHS"
    )
    compiler = ResidualCompiler(strategy_selector=LPStrategySelector(full_limit=1))
    with patch.object(cp.Problem, "solve", side_effect=AssertionError):
        m = compiler.compile_problem(**opts)
    assert m.lp_selection.plan == "default"
    assert m.decisions == ResidualCompiler().compile_problem(**opts).decisions


@pytest.mark.parametrize("condition", ["unbounded", "omitted", "unassigned"])
def test_unavailable_activity_uses_full_exact_plan(condition):
    x = cp.Variable(2, nonneg=True)
    c = cp.Parameter(2)
    objective = {"unbounded": -cp.sum(x), "omitted": 0, "unassigned": c @ x}[condition]
    m = ResidualCompiler(
        strategy_selector=LPStrategySelector(full_limit=1)
    ).compile_problem(x=x, objective=objective, atoms=[row()], solver="HIGHS")
    assert m.lp_selection.plan == "full" and m.lp_selection.active_rows is None
    assert m.lp_selection.compiled_auxiliary_variables == 3
    assert m.exact_certificates and not m.screened_atoms
    assert (
        m.screening_status
        == {"unbounded": cp.UNBOUNDED, "omitted": cp.OPTIMAL, "unassigned": None}[
            condition
        ]
    )
    c.value = [-1, -1]
    assert m.solve(backend="persistent_highs") == pytest.approx(
        0 if condition == "omitted" else -2
    )
    assert m.solve_report.robust_feasible
