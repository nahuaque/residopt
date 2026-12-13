from dataclasses import replace
from unittest.mock import Mock, patch

import cvxpy as cp
import pytest

from residopt import (
    CertificateLabel,
    EllipsoidSupportAtom,
    ResidualCompiler,
    RobustSolveError,
    Strategy,
    StrategyDecision,
    compose_labels,
)


class ModifiedLimit(EllipsoidSupportAtom):
    """The original oracle checks |x| <= 1, but compilation would enforce 0.5."""

    def describe(self):
        desc = super().describe()
        return replace(
            desc, certificate=replace(desc.certificate, certified_model="half-limit")
        )

    def compile(self, x):
        return EllipsoidSupportAtom.compile(replace(self, h=self.h / 2), x)


def modified_atom():
    return ModifiedLimit("limit", [[1]], 1, [[1]], [0], [0], 1)


@pytest.mark.parametrize("screened", [False, True])
@pytest.mark.parametrize("custom_policy", [False, True])
def test_default_model_scope_cannot_be_overridden_by_callback(screened, custom_policy):
    selector = Mock(
        side_effect=AssertionError("policy cannot opt into a modified model")
    )
    compiler = ResidualCompiler(strategy_selector=selector if custom_policy else None)
    x = cp.Variable(1)
    atom = modified_atom()
    compile_model = (
        compiler.compile_screened_problem if screened else compiler.compile_problem
    )
    with patch.object(atom, "compile", side_effect=AssertionError("wrong model")):
        model = compile_model(
            x=x,
            objective=x[0],
            minimize=False,
            atoms=[atom],
            base_constraints=[x <= 2],
            **({"solver": "CLARABEL"} if screened else {}),
        )
        assert model.solve(solver="CLARABEL") == pytest.approx(1.0, abs=1e-6)
    assert model.decisions[0].strategy is Strategy.ORACLE
    assert "half-limit" in model.decisions[0].reason
    assert model.solve_report.compiled_models == ()
    selector.assert_not_called()


def test_named_opt_in_records_the_modified_counterpart():
    x = cp.Variable(1)
    model = ResidualCompiler(
        acceptable_models=["original", "half-limit"]
    ).compile_problem(x=x, objective=x[0], minimize=False, atoms=[modified_atom()])
    assert model.solve(solver="CLARABEL") == pytest.approx(0.5, abs=1e-6)
    assert model.solve_report.compiled_models == ("half-limit",)
    assert model.solve_report.robust_feasible
    assert not model.exact_certificates


@pytest.mark.parametrize("allowed", [False, True])
def test_unbounded_master_cannot_recover_with_modified_counterpart(allowed):
    x = cp.Variable(1)
    opts = {}
    if allowed:
        opts = dict(
            acceptable_models=["original", "half-limit"],
            strategy_selector=lambda *_: StrategyDecision(
                Strategy.ORACLE, "defer", 1, 1
            ),
        )
    model = ResidualCompiler(**opts).compile_problem(
        x=x, objective=x[0], minimize=False, atoms=[modified_atom()]
    )
    with pytest.raises(RobustSolveError) as error:
        model.solve(solver="CLARABEL")
    assert error.value.report.status == "master_unbounded"
    assert error.value.report.recovered_atoms == ()


@pytest.mark.parametrize("label", list(CertificateLabel))
def test_serialized_labels_keep_their_meaning(label):
    assert compose_labels(["exact", label.value]) is label
    cert = replace(
        modified_atom().describe().certificate, label=label.value, strategy="oracle"
    )
    assert cert.label is label
    assert cert.strategy is Strategy.ORACLE


def test_raw_labels_and_model_names_must_pass_validation():
    cert = modified_atom().describe().certificate
    with pytest.raises(ValueError, match="modified"):
        replace(cert, label="relaxation", certified_model=" original ")
    with pytest.raises(ValueError):
        replace(cert, label="unknown")
    with pytest.raises(ValueError):
        compose_labels(["oracle", "unknown"])
    with pytest.raises(ValueError):
        ResidualCompiler(acceptable_labels=["unknown"])
    with pytest.raises(ValueError):
        ResidualCompiler(acceptable_models=[" "])
    with pytest.raises(TypeError):
        ResidualCompiler(acceptable_models="original")


@pytest.mark.parametrize("label", ["relaxation", "upper_envelope", "oracle"])
def test_label_opt_in_alone_cannot_authorize_another_model(label):
    atom = modified_atom()
    desc = atom.describe()
    desc = replace(desc, certificate=replace(desc.certificate, label=label))
    x = cp.Variable(1)
    with patch.object(atom, "describe", return_value=desc):
        model = ResidualCompiler(acceptable_labels=[label]).compile_problem(
            x=x, objective=cp.sum_squares(x - 2), atoms=[atom]
        )
    assert model.oracle_atoms == [atom]


@pytest.mark.parametrize(
    "label,expected",
    [("relaxation", Strategy.COMPILE), ("oracle", Strategy.ORACLE)],
)
def test_explicit_scope_and_label_can_only_authorize_a_rewrite(label, expected):
    atom = EllipsoidSupportAtom("limit", [[1]], 1, [[1]], [0], [0], 1)
    desc = atom.describe()
    cert = replace(desc.certificate, label=label, certified_model="named-model")
    x = cp.Variable(1)
    with patch.object(atom, "describe", return_value=replace(desc, certificate=cert)):
        model = ResidualCompiler(
            acceptable_models=["named-model"], acceptable_labels=[label]
        ).compile_problem(x=x, objective=cp.sum_squares(x - 2), atoms=[atom])
    assert model.decisions[0].strategy is expected
    assert model.solve(solver="CLARABEL") == pytest.approx(1.0, abs=1e-5)
    assert not model.exact_certificates
