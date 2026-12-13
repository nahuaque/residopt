"""Certificate labels and propagation for residual compilation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Mapping


class CertificateLabel(str, Enum):
    """Soundness status for a residual rewrite."""

    EXACT = "exact"
    UPPER_ENVELOPE = "upper_envelope"
    RELAXATION = "relaxation"
    ORACLE = "oracle"


class Strategy(str, Enum):
    """How the compiler handled an atom."""

    COMPILE = "compile"
    ORACLE = "oracle"


def model_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("certified_model must name the model being certified")
    return value.strip()


@dataclass(frozen=True)
class ResidualCertificate:
    """Audit record for one robust atom rewrite."""

    atom_id: str
    label: CertificateLabel
    template: str
    output: str
    exactness_obligation: str
    strategy: Strategy = Strategy.COMPILE
    diagnostics: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    certified_model: str = "original"

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", CertificateLabel(self.label))
        object.__setattr__(self, "strategy", Strategy(self.strategy))
        object.__setattr__(self, "certified_model", model_name(self.certified_model))
        if (
            self.label is CertificateLabel.RELAXATION
            and self.certified_model == "original"
        ):
            raise ValueError(
                "a relaxation must explicitly name its modified certified_model"
            )

    @property
    def is_exact(self) -> bool:
        return self.label is CertificateLabel.EXACT

    @property
    def is_conservative(self) -> bool:
        return self.certified_model == "original" and self.label in {
            CertificateLabel.EXACT,
            CertificateLabel.UPPER_ENVELOPE,
        }

    def with_strategy(
        self, strategy: Strategy, reason: str | None = None
    ) -> "ResidualCertificate":
        diagnostics = self.diagnostics
        if reason:
            diagnostics = (*diagnostics, reason)
        return replace(self, strategy=strategy, diagnostics=diagnostics)


def compose_labels(labels: Iterable[CertificateLabel | str]) -> CertificateLabel:
    """Propagate labels in contexts monotone in the scalar residual.

    The caller must establish monotonicity and preserve any modified model
    names separately. Validate every label, including serialized enum values.
    """

    labels = tuple(CertificateLabel(label) for label in labels)
    if not labels:
        raise ValueError("compose_labels requires at least one label")
    if any(label is CertificateLabel.ORACLE for label in labels):
        return CertificateLabel.ORACLE
    if any(label is CertificateLabel.RELAXATION for label in labels):
        return CertificateLabel.RELAXATION
    if any(label is CertificateLabel.UPPER_ENVELOPE for label in labels):
        return CertificateLabel.UPPER_ENVELOPE
    if all(label is CertificateLabel.EXACT for label in labels):
        return CertificateLabel.EXACT
    raise ValueError("unsupported certificate composition")
