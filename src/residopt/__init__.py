"""Residual compilation prototype for robust optimization."""

from .atoms import (
    BudgetSupportAtom,
    CompiledAtom,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
)
from .certificates import (
    CertificateLabel,
    ResidualCertificate,
    Strategy,
    compose_labels,
)
from .compiler import CompiledModel, ResidualCompiler, ScreenedAtom
from .cost import (
    CostEstimate,
    OracleCostEstimate,
    StrategyDecision,
    required_inner_tolerance,
)

__all__ = [
    "BudgetSupportAtom",
    "CertificateLabel",
    "CompiledAtom",
    "CompiledModel",
    "CostEstimate",
    "EllipsoidSupportAtom",
    "OracleCostEstimate",
    "QuadraticEllipsoidAtom",
    "ResidualCertificate",
    "ResidualCompiler",
    "ScreenedAtom",
    "Strategy",
    "StrategyDecision",
    "compose_labels",
    "required_inner_tolerance",
]
