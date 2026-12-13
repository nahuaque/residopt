"""Residual compilation prototype for robust optimization."""

from .atoms import (
    AtomDescription,
    BudgetedLinearAtom,
    BudgetSupportAtom,
    CompiledAtom,
    EllipsoidSupportAtom,
    QuadraticEllipsoidAtom,
    RobustAtom,
)
from .certificates import (
    CertificateLabel,
    ResidualCertificate,
    Strategy,
    compose_labels,
)
from .calibrated import CalibratedSelector, SpectralProfile
from .lp_selector import LPSelection, LPStrategySelector
from .compiler import (
    CompiledModel,
    ResidualCheck,
    ResidualCompiler,
    RobustSolveError,
    ScreenedAtom,
    SolveReport,
)
from .cost import (
    BudgetPromotionPolicy,
    CostAwarePromotionPolicy,
    CostEstimate,
    OracleCostEstimate,
    StrategyDecision,
    StrategyContext,
    WorkloadEstimate,
    required_inner_tolerance,
)
from .oracles import OracleResult
from .cut_pool import CutPoolPolicy
from .diagnostics import (
    BudgetPromotion,
    CompilationTiming,
    HighsStats,
    OracleStats,
    PromotionDecision,
    PromotionEstimate,
    SolveTiming,
)

__all__ = [
    "AtomDescription",
    "BudgetedLinearAtom",
    "BudgetPromotion",
    "BudgetPromotionPolicy",
    "BudgetSupportAtom",
    "CalibratedSelector",
    "CertificateLabel",
    "CompiledAtom",
    "CompiledModel",
    "CompilationTiming",
    "CostAwarePromotionPolicy",
    "CostEstimate",
    "CutPoolPolicy",
    "HighsStats",
    "LPSelection",
    "LPStrategySelector",
    "EllipsoidSupportAtom",
    "OracleCostEstimate",
    "OracleResult",
    "OracleStats",
    "PromotionDecision",
    "PromotionEstimate",
    "QuadraticEllipsoidAtom",
    "ResidualCertificate",
    "ResidualCompiler",
    "ResidualCheck",
    "RobustAtom",
    "RobustSolveError",
    "ScreenedAtom",
    "SolveReport",
    "SolveTiming",
    "SpectralProfile",
    "Strategy",
    "StrategyDecision",
    "StrategyContext",
    "WorkloadEstimate",
    "compose_labels",
    "required_inner_tolerance",
]
