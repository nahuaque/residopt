"""Adaptive LPs must preserve the original robust model and its audit trail."""

from dataclasses import asdict, replace
import json
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest

from residopt import (
    BudgetedLinearAtom,
    BudgetPromotion,
    BudgetPromotionPolicy,
    BudgetSupportAtom,
    CertificateLabel,
    CutPoolPolicy,
    EllipsoidSupportAtom,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
)


def row(name="usage", coefficients=(1, 1)):
    return BudgetedLinearAtom(name, np.zeros(len(coefficients)), coefficients, 1, 1)


def model_for(atoms, policy=BudgetPromotionPolicy(), *, screened=False, **settings):
    n = atoms[0].nominal.size
    x = cp.Variable(n, nonneg=True)
    margin = cp.Parameter(n, value=-np.ones(n))
    compiler = ResidualCompiler(budget_promotion=policy, **settings)
    compile_model = (
        compiler.compile_screened_problem if screened else compiler.compile_problem
    )
    model = compile_model(
        x=x,
        objective=margin @ x,
        minimize=False,
        base_constraints=[x <= 2],
        atoms=atoms,
        solver="HIGHS",
    )
    return model, margin


def defer(desc, context):
    return StrategyDecision(
        Strategy.ORACLE, "custom cut plan", desc.cost.cone_score, None
    )


@pytest.mark.parametrize("bad", [True, 1.5, 0, -1, "1"])
@pytest.mark.parametrize("name", ["after_violations", "max_batches"])
def test_invalid_policy_limits(name, bad):
    with pytest.raises(ValueError, match=name):
        BudgetPromotionPolicy(**{name: bad})


def test_promotion_requires_a_policy_and_multiple_violations():
    with pytest.raises(ValueError, match="at least 2"):
        BudgetPromotionPolicy(after_violations=1)
    with pytest.raises(TypeError, match="budget_promotion"):
        ResidualCompiler(budget_promotion=True)
    assert (
        BudgetPromotionPolicy(after_violations=np.int64(2)) == BudgetPromotionPolicy()
    )


def test_deterministic_rows_keep_their_initial_plan():
    atoms = [
        BudgetedLinearAtom("empty", [1, 0], [0, 0], 1, 1),
        BudgetedLinearAtom("zero", [0, 1], [1, 1], 0, 1),
        BudgetSupportAtom("support", 0, [[1, 1]], [1], [-1, -1], 2),
    ]
    model, c = model_for(atoms)
    assert model.exact_certificates
    c.value = [1, 1]
    assert model.solve(backend="persistent_highs") == pytest.approx(2)
    assert model.solve_report.rounds == 1
    assert not model.solve_report.promotions


def test_overridden_oracle_does_not_contribute_to_promotion():
    atom = row()
    model, c = model_for([atom])
    c.value = [1, -1]
    with patch.object(atom, "oracle", wraps=atom.oracle) as override:
        assert model.solve(solver="HIGHS") == pytest.approx(1)
        assert override.called
    c.value = [-1, 1]
    assert model.solve(solver="HIGHS") == pytest.approx(1)
    assert not model.solve_report.promotions
    assert model.solve_report.cut_pool_size == 2


def test_exact_duplicate_suppressed_before_promotion():
    model, c = model_for([row()])
    c.value = [1, -1]
    assert model.solve(solver="HIGHS") == pytest.approx(1)
    original = model.problem

    # Simulate a solver returning a point that violates an installed cut.
    def stale_solution(**kwargs):
        model.x.value = [2, 0]
        return 2.0

    with patch.object(original, "solve", stale_solution):
        with pytest.raises(RobustSolveError, match="already have cuts") as err:
            model.solve(solver="HIGHS", cut_pool=CutPoolPolicy(deduplicate=True))
    report = err.value.report
    assert report.duplicates_skipped == 1 and not report.promotions
    assert model.problem is original and report.cut_pool_size == 1
    c.value = [-1, 1]
    assert model.solve(solver="HIGHS") == pytest.approx(1)
    assert model.solve_report.promotions == (BudgetPromotion("usage", 1, 2, 1),)


@pytest.mark.parametrize("backend", ["persistent_highs", "cvxpy"])
@pytest.mark.parametrize("batch", [False, True])
def test_second_violation_promotes_both_templates_in_one_round(backend, batch):
    # Both rows need two different scenarios. Their first cuts become redundant.
    a = row("machine", (1, 1, 0, 0))
    b = BudgetSupportAtom(
        "labor", 1, [[0, 0, 1, 0], [0, 0, 0, 1]], [0, 0], np.zeros(4), 1
    )
    model, c = model_for([a, b], batch_budget=batch)
    assert not model.is_fully_compiled and not model.budget_batches
    initial = tuple(model.decisions)
    c.value = np.ones(4)
    options = dict(backend=backend, solver="HIGHS", robust_tolerance=1e-6)
    assert model.solve(**options) == pytest.approx(4)
    report = model.solve_report
    assert report.promotions == (
        BudgetPromotion("machine", 2, 2, 1),
        BudgetPromotion("labor", 2, 2, 1),
    )
    assert report.promoted_atoms == ("machine", "labor")
    assert report.recovered_atoms == ()
    assert report.rounds == 3 and report.cuts_added == report.cuts_retired == 2
    assert report.cut_pool_size == report.cuts_discarded == 0
    assert all(s.calls == 3 for s in report.oracle_stats)
    assert len(report.checks) == 2 and report.robust_feasible
    assert model.exact_certificates and not model.oracle_atoms
    assert model.budget_batches == ((("machine", "labor"),) if batch else ())
    assert model.variables["labor_p"].value is not None
    assert model.variables["machine_beta"].value is not None
    if backend == "persistent_highs":
        assert report.highs.builds == 2 and report.highs.reuses == 1
    for old, decision, cert in zip(
        initial, model.decisions, model.certificates, strict=True
    ):
        assert old.strategy is Strategy.ORACLE
        assert cert.strategy is decision.strategy is Strategy.COMPILE
        assert old.reason in decision.reason
        assert "2 violations" in decision.reason
        assert cert.diagnostics[-1] == decision.reason
    t = report.timing
    assert t.promotion_seconds > 0 and t.recovery_seconds == 0
    assert t.total_seconds == pytest.approx(
        t.overhead_seconds
        + t.master_solve_seconds
        + t.oracle_seconds
        + t.cut_build_seconds
        + t.promotion_seconds
        + t.constraint_check_seconds
    )
    json.dumps(asdict(report), allow_nan=False)
    problem = model.problem
    c.value = [1, -1, 1, -1]
    assert model.solve(**options) == pytest.approx(2)
    assert model.problem is problem
    assert model.solve_report.promotions == ()
    assert (
        model.solve_report.rounds == 1
        and model.solve_report.timing.promotion_seconds == 0
    )
    if backend == "persistent_highs":
        assert model.solve_report.highs.builds == 0


@pytest.mark.parametrize("screened", [True, False])
@pytest.mark.parametrize("prune", [True, False])
def test_evidence_across_solves_survives_cut_policy_and_master_only_calls(
    screened, prune
):
    model, c = model_for([row()], screened=screened)
    if screened:
        assert not model.screened_atoms[0].selected_for_compilation
    c.value = [1, -1]
    assert model.solve(solver="HIGHS") == pytest.approx(1)
    first = model.solve_report
    assert first.cuts_added == 1 and not first.promotions
    # Successful checks at the same target aren't evidence for promotion.
    assert model.solve(backend="persistent_highs") == pytest.approx(1)
    assert model.solve_report.rounds == 1 and not model.solve_report.promotions
    c.value = [-1, 1]
    assert model.solve_master(backend="persistent_highs") == pytest.approx(2)
    assert model.solve_report is None
    assert model.solve(
        backend="persistent_highs",
        cut_pool=CutPoolPolicy(max_retained=0 if prune else None, deduplicate=True),
    ) == pytest.approx(1)
    report = model.solve_report
    assert report.promotions == (BudgetPromotion("usage", 1, 2, int(not prune)),)
    assert report.cuts_discarded == int(prune)
    assert report.cuts_retained == report.cuts_retired == int(not prune)
    assert report.cuts_added == report.cut_pool_size == 0
    assert first.cut_pool_size == 1 and model.exact_certificates
    if screened:
        assert not model.screened_atoms[0].selected_for_compilation
        assert "screened inactive" in model.decisions[0].reason


@pytest.mark.parametrize("limit", [1, 2, None])
def test_promotions_retire_only_their_own_cuts_and_preserve_pending_ones(limit):
    a = row("a", (1, 1, 0, 0, 0, 0))
    b = row("b", (0, 0, 1, 1, 0, 0))
    d = row("d", (0, 0, 0, 0, 1, 1))
    model, c = model_for([a, b, d], BudgetPromotionPolicy(max_batches=limit))
    c.value = [1, -1, 1, -1, -1, -1]
    assert model.solve(backend="persistent_highs") == pytest.approx(2)
    base, _, b_cut = model.constraints
    c.value = [-1, 1, 1, -1, 1, -1]
    assert model.solve(backend="persistent_highs") == pytest.approx(3)
    report = model.solve_report
    assert report.promoted_atoms == ("a",)
    assert report.cuts_retained == 2 and report.cuts_added == report.cuts_retired == 1
    assert (
        report.cut_pool_size == 2
        and model.constraints[0] is base
        and model.constraints[1] is b_cut
    )
    assert [a.atom_id for a in model.oracle_atoms] == ["b", "d"]
    c.value = [1, 1, -1, 1, 1, -1]
    assert model.solve(backend="persistent_highs") == pytest.approx(4)
    assert model.solve_report.promoted_atoms == (() if limit == 1 else ("b",))
    c.value = [1, 1, 1, 1, -1, 1]
    assert model.solve(backend="persistent_highs") == pytest.approx(5)
    assert model.solve_report.promoted_atoms == (("d",) if limit is None else ())
    assert len(model.oracle_atoms) == {1: 2, 2: 1, None: 0}[limit]
    assert model.solve_report.cut_pool_size == {1: 4, 2: 2, None: 0}[limit]
    # Drop every remaining cut after permanent rows have been interleaved.
    c.value = np.ones(6)
    assert model.solve(
        backend="persistent_highs", cut_pool=CutPoolPolicy(max_retained=0)
    ) == pytest.approx(6)
    assert model.solve_report.cuts_discarded == {1: 4, 2: 2, None: 0}[limit]
    assert model.solve_report.highs.builds == 0


def test_promotion_and_unbounded_recovery_have_independent_audit_and_eligibility():
    x = cp.Variable(3, nonneg=True)
    c = cp.Parameter(3, value=[1, 1, -1])
    model = ResidualCompiler(budget_promotion=BudgetPromotionPolicy()).compile_problem(
        x=x,
        objective=c @ x,
        minimize=False,
        base_constraints=[x[:2] <= 2],
        atoms=[row("a", (1, 1, 0)), row("b", (0, 0, 1))],
    )
    assert model.solve(
        backend="persistent_highs", recover_unbounded=False
    ) == pytest.approx(2)
    assert model.solve_report.promoted_atoms == ("a",)
    assert not model.solve_report.recovered_atoms
    c.value = [1, 1, 1]
    assert model.solve(backend="persistent_highs") == pytest.approx(3)
    assert model.solve_report.recovered_atoms == ("b",)
    assert not model.solve_report.promotions
    assert model.exact_certificates and "violations" in model.decisions[0].reason
    assert "unbounded" in model.decisions[1].reason


@pytest.mark.parametrize(
    "options",
    [
        dict(max_cone_score=0),
        dict(acceptable_labels=[]),
        dict(acceptable_models=["other"]),
    ],
)
def test_hard_restrictions_always_beat_promotion(options):
    model, c = model_for([row()], **options)
    c.value = [1, 1]
    assert model.solve(backend="persistent_highs") == pytest.approx(2)
    assert model.solve_report.cuts_added == 2 and not model.solve_report.promotions
    assert model.oracle_atoms and model.decisions[0].strategy is Strategy.ORACLE


def test_custom_nonbudget_and_modified_rewrites_remain_deferred():
    class Modified(BudgetedLinearAtom):
        def describe(self):
            d = super().describe()
            return replace(
                d, certificate=replace(d.certificate, certified_model="other")
            )

    class Envelope(BudgetedLinearAtom):
        def describe(self):
            d = super().describe()
            return replace(
                d,
                certificate=replace(
                    d.certificate, label=CertificateLabel.UPPER_ENVELOPE
                ),
            )

    class Custom(BudgetedLinearAtom):
        pass

    for cls in (Custom, Modified, Envelope):
        a = cls(**row().__getstate__())
        model, c = model_for(
            [a], strategy_selector=defer, acceptable_models=["original", "other"]
        )
        c.value = [1, 1]
        assert model.solve(solver="HIGHS") == pytest.approx(2)
        assert not model.solve_report.promotions and model.solve_report.cuts_added == 2
    x = cp.Variable(1)
    atom = EllipsoidSupportAtom("ellipsoid", [[1]], 1, [[1]], [0], [0], 1)
    model = ResidualCompiler(
        budget_promotion=BudgetPromotionPolicy(), strategy_selector=defer
    ).compile_problem(x=x, objective=cp.sum_squares(x - 2), atoms=[atom])
    for _ in range(2):
        model.solve(solver="CLARABEL", cut_pool=CutPoolPolicy(max_retained=0))
        assert not model.solve_report.promotions and not model.is_fully_compiled


def test_iteration_limit_leaves_next_promotion_available():
    model, c = model_for([row()])
    c.value = [1, 1]
    with pytest.raises(RobustSolveError) as err:
        model.solve(backend="persistent_highs", max_rounds=2)
    report = err.value.report
    assert report.status == "iteration_limit" and not report.promotions
    assert report.cuts_added == report.cut_pool_size == 1
    assert not model.is_fully_compiled
    assert model.solve(backend="persistent_highs") == pytest.approx(2)
    assert model.solve_report.promotions == (BudgetPromotion("usage", 1, 2, 1),)
    assert model.solve_report.cuts_added == 0


def test_rejected_batch_rolls_back_cuts_counts_and_certificates_then_retries():
    rows = [
        row("a", (1, 1, 0, 0, 0)),
        row("b", (0, 0, 1, 1, 0)),
        row("c", (0, 0, 0, 0, 1)),
    ]
    model, c = model_for(rows)
    c.value = [1, -1, 1, -1, -1]
    assert model.solve(backend="persistent_highs") == pytest.approx(2)
    original = model.problem
    before = tuple(model.certificates)
    c.value = [-1, 1, -1, 1, 1]
    with patch(
        "residopt.compiler.budget_batch", side_effect=ValueError("broken batch")
    ):
        with pytest.raises(RobustSolveError, match="broken batch") as err:
            model.solve(backend="persistent_highs")
    report = err.value.report
    assert report.status == "promotion_error" and not report.promotions
    assert report.cuts_added == report.cuts_retired == 0 and report.cut_pool_size == 2
    assert model.problem is original and tuple(model.certificates) == before
    assert not model.budget_batches and len(model.variables) == 1
    assert model.solve(backend="persistent_highs") == pytest.approx(3)
    report = model.solve_report
    assert report.promotions == (
        BudgetPromotion("a", 1, 2, 1),
        BudgetPromotion("b", 1, 2, 1),
    )
    assert report.cuts_added == report.cut_pool_size == 1 and report.cuts_retired == 2
    assert [a.atom_id for a in model.oracle_atoms] == ["c"]


def test_after_successful_promotion_solver_failure_retains_the_exact_lp():
    model, c = model_for([row()])
    c.value = [1, -1]
    model.solve(solver="HIGHS")
    c.value = [-1, 1]
    original = cp.Problem.solve

    def fail_new(problem, **kw):
        if len(problem.variables()) > 1:
            raise cp.error.SolverError("solve after promotion")
        return original(problem, **kw)

    with patch.object(cp.Problem, "solve", fail_new):
        with pytest.raises(RobustSolveError, match="solve after promotion") as err:
            model.solve(solver="HIGHS")
    assert err.value.report.promoted_atoms == ("usage",)
    assert (
        err.value.report.status == "solver_error"
        and not err.value.report.robust_feasible
    )
    assert err.value.report.cut_pool_size == 0 and model.exact_certificates
    assert model.solve(backend="persistent_highs") == pytest.approx(1)
    assert not model.solve_report.promotions


def test_nominal_activity_and_explicit_initial_strategy_are_preserved():
    a, b = row("a", (1, 1, 0, 0)), row("b", (0, 0, 1, 1))
    x = cp.Variable(4, nonneg=True)
    c = cp.Parameter(4, value=[1, -1, -1, -1])
    opts = dict(
        x=x,
        objective=c @ x,
        minimize=False,
        atoms=[a, b],
        base_constraints=[x <= 2],
        solver="HIGHS",
    )
    full = ResidualCompiler().compile_problem(**opts)
    assert full.exact_certificates
    assert full.solve(solver="HIGHS") == pytest.approx(1)
    assert not full.solve_report.promotions

    def select(desc, ctx):
        if desc.certificate.atom_id == "a":
            return StrategyDecision(
                Strategy.COMPILE, "keep a", desc.cost.cone_score, None
            )
        return defer(desc, ctx)

    policy = BudgetPromotionPolicy()
    screened = ResidualCompiler(budget_promotion=policy).compile_screened_problem(
        **opts
    )
    callback = ResidualCompiler(
        budget_promotion=policy, strategy_selector=select
    ).compile_problem(**opts)
    for m in (screened, callback):
        assert [d.strategy for d in m.decisions] == [Strategy.COMPILE, Strategy.ORACLE]
        c.value = [1, 1, 1, 1]
        assert m.solve(backend="persistent_highs") == pytest.approx(4)
        assert m.solve_report.promoted_atoms == ("b",)
        assert m.exact_certificates
    assert "custom cut plan" in callback.decisions[1].reason
    assert [a.selected_for_compilation for a in screened.screened_atoms] == [
        True,
        False,
    ]


def test_score_cap_defers_large_atom_but_does_not_block_other_promotions():
    model, c = model_for(
        [row("short", (1, 1, 0, 0, 0)), row("wide", (0, 0, 1, 1, 1))], max_cone_score=6
    )
    c.value = np.ones(5)
    assert model.solve(backend="persistent_highs") == pytest.approx(5)
    assert model.solve_report.promoted_atoms == ("short",)
    assert [a.atom_id for a in model.oracle_atoms] == ["wide"]
    assert model.solve_report.cut_pool_size == 3
    assert "maximum" in model.decisions[1].reason


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    "backend,insert",
    [("persistent_highs", False), ("cvxpy", False), ("persistent_highs", True)],
)
def test_signed_budget_sequences_agree_with_full_lp_under_pruning(
    seed, backend, insert
):
    rng = np.random.default_rng(seed)
    n = 7
    a = rng.uniform(-1, 1, (9, n))
    d = rng.uniform(-2, 2, (9, n))
    d[rng.random(d.shape) < 0.3] = 0
    limits = rng.uniform(0.25, 1.2, len(a))
    atoms = [
        BudgetedLinearAtom(str(i), a[i], d[i], 1.5, limits[i]) for i in range(len(a))
    ]
    x = cp.Variable(n)
    price = cp.Parameter(n)
    opts = dict(
        x=x, objective=price @ x, atoms=atoms, base_constraints=[x >= -1, x <= 1]
    )
    ref = ResidualCompiler(batch_budget=False).compile_problem(**opts)
    policy = BudgetPromotionPolicy(
        after_violations=3, max_batches=None, incremental_highs=insert
    )
    m = ResidualCompiler(budget_promotion=policy).compile_problem(**opts)
    promoted = set()
    for step in range(5):
        price.value = rng.normal(size=n)
        expected = ref.solve(solver="HIGHS", robust_tolerance=1e-6)
        actual = m.solve(
            backend=backend,
            solver="HIGHS",
            robust_tolerance=1e-6,
            cut_pool=CutPoolPolicy(max_per_atom=1, deduplicate=True),
        )
        assert actual == pytest.approx(expected, abs=1e-6)
        report = m.solve_report
        assert report.robust_feasible
        if insert:
            assert report.highs.builds == int(step == 0)
            assert report.highs.promotion_updates == len(
                {p.round_number for p in report.promotions}
            )
        assert len(report.checks) == len(atoms)
        assert not promoted.intersection(report.promoted_atoms)
        assert all(p.violations == 3 for p in report.promotions)
        promoted.update(report.promoted_atoms)
        assert len(promoted) + len(m.oracle_atoms) == len(atoms)
        assert len(m._cuts) == report.cut_pool_size
        assert all(s.atom_id not in promoted for s in m._cuts.values())
        slopes = np.sort(np.maximum(d * x.value, 0), axis=1)
        assert max(a @ x.value + slopes[:, -1] + 0.5 * slopes[:, -2] - limits) <= 1e-6
    assert promoted
