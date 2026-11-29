from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

class MathType(str, Enum):
    REAL="Real"; COMPLEX="Complex"; INTEGER="Integer"; PRIME="Prime"
    FUNCTION="Function"; SEQUENCE="Sequence"; SET="Set"; OPERATOR="Operator"
    PROPOSITION="Proposition"; PROOF="Proof"; UNKNOWN="Unknown"

class Domain(str, Enum):
    ANALYTIC="analytic"; PRIME="prime"; SPECTRAL="spectral"; FORMAL="formal"

class EvidenceKind(str, Enum):
    TYPECHECK="typecheck"; DOMAIN="domain"; SYMBOLIC="symbolic"
    NUMERICAL="numerical"; COUNTEREXAMPLE="counterexample"
    PROOF_ARTIFACT="proof_artifact"; LEAN="lean"; INDEPENDENT_AUDIT="independent_audit"

@dataclass(frozen=True)
class Evidence:
    kind: EvidenceKind
    passed: bool
    summary: str
    artifact: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class Zero:
    real_part: float
    imaginary_part: float
    @property
    def is_in_critical_strip(self): return 0.0 < self.real_part < 1.0
    @property
    def critical_line_displacement(self): return self.real_part - 0.5
    @property
    def is_on_critical_line(self): return self.real_part == 0.5

@dataclass(frozen=True)
class MathematicalClaim:
    claim_id: str
    statement: str
    universal: bool = False
    assumptions: tuple[str, ...] = ()
    target: str = "research"
