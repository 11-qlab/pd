from enum import Enum
from .rt_types import EvidenceKind

class ResearchState(str,Enum):
    S0_INITIALIZED="S0_INITIALIZED"; S1_BASELINE="S1_BASELINE"
    S2_GRAMMAR="S2_GRAMMAR"; S3_CANDIDATE="S3_CANDIDATE"
    S4_SYMBOLIC="S4_SYMBOLIC"; S5_NUMERICAL="S5_NUMERICAL"
    S6_FALSIFICATION="S6_FALSIFICATION"; S7_PROOF="S7_PROOF"
    S8_FORMAL="S8_FORMAL"; S9_AUDIT="S9_AUDIT"
    S10_ACCEPTED="S10_ACCEPTED"; REJECTED="REJECTED"

ORDER=[ResearchState.S0_INITIALIZED,ResearchState.S1_BASELINE,
 ResearchState.S2_GRAMMAR,ResearchState.S3_CANDIDATE,ResearchState.S4_SYMBOLIC,
 ResearchState.S5_NUMERICAL,ResearchState.S6_FALSIFICATION,ResearchState.S7_PROOF,
 ResearchState.S8_FORMAL,ResearchState.S9_AUDIT,ResearchState.S10_ACCEPTED]

class TransitionError(RuntimeError): pass

class StateMachine:
    def __init__(self,candidate):
        self.candidate=candidate; self.state=ResearchState.S0_INITIALIZED
        self.history=[self.state.value]
    def _passed(self,kind):
        return any(e.kind==kind and e.passed for e in self.candidate.evidence)
    def advance(self,target):
        if target==ResearchState.REJECTED:
            self.state=target; self.history.append(target.value); return self.state
        try: i=ORDER.index(self.state); j=ORDER.index(target)
        except ValueError as exc: raise TransitionError("Invalid state") from exc
        if j!=i+1: raise TransitionError(f"Non-adjacent transition: {self.state} -> {target}")
        required={
          ResearchState.S1_BASELINE:EvidenceKind.DOMAIN,
          ResearchState.S2_GRAMMAR:EvidenceKind.TYPECHECK,
          ResearchState.S4_SYMBOLIC:EvidenceKind.SYMBOLIC,
          ResearchState.S5_NUMERICAL:EvidenceKind.NUMERICAL,
          ResearchState.S6_FALSIFICATION:EvidenceKind.COUNTEREXAMPLE,
          ResearchState.S7_PROOF:EvidenceKind.PROOF_ARTIFACT,
          ResearchState.S8_FORMAL:EvidenceKind.LEAN,
          ResearchState.S9_AUDIT:EvidenceKind.INDEPENDENT_AUDIT
        }.get(target)
        if required and not self._passed(required):
            raise TransitionError(f"Missing passing evidence: {required.value}")
        if target==ResearchState.S10_ACCEPTED:
            needed=(EvidenceKind.PROOF_ARTIFACT,EvidenceKind.LEAN,EvidenceKind.INDEPENDENT_AUDIT)
            missing=[x.value for x in needed if not self._passed(x)]
            if missing: raise TransitionError("Acceptance blocked: "+", ".join(missing))
        self.state=target; self.history.append(target.value)
        if target==ResearchState.S10_ACCEPTED: self.candidate.status="FORMALLY_VERIFIED_AND_AUDITED"
        return self.state
    def snapshot(self):
        return {"candidate_id":self.candidate.candidate_id,"state":self.state.value,
                "history":list(self.history)}
