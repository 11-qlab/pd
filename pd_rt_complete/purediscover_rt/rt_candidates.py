from dataclasses import dataclass, field
from .rt_types import Domain, Evidence, MathematicalClaim

@dataclass
class Candidate:
    candidate_id: str
    name: str
    domain: Domain
    target: str
    hypothesis: str
    strategy: str
    claim: MathematicalClaim
    status: str = "UNPROVEN"
    evidence: list[Evidence] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    def add_evidence(self,item): self.evidence.append(item)
    def to_dict(self):
        return {"id":self.candidate_id,"name":self.name,"domain":self.domain.value,
                "target":self.target,"hypothesis":self.hypothesis,"strategy":self.strategy,
                "claim":{"id":self.claim.claim_id,"statement":self.claim.statement,
                         "universal":self.claim.universal,
                         "assumptions":list(self.claim.assumptions)},
                "status":self.status,
                "evidence":[{"kind":e.kind.value,"passed":e.passed,"summary":e.summary,
                             "artifact":e.artifact,"metadata":dict(e.metadata)}
                            for e in self.evidence],"metadata":self.metadata}

def canonical_candidates():
    claim=MathematicalClaim("RH",
      "Every nontrivial zero rho of the analytically continued zeta function has Re(rho)=1/2.",
      True,("rho is a nontrivial zero in 0 < Re(rho) < 1",),"riemann_hypothesis")
    return [
      Candidate("RT-001","Critical-line zero geometry",Domain.ANALYTIC,"riemann_hypothesis",
        "All nontrivial zeta zeros lie on Re(s)=1/2.",
        "Study xi(s), functional equation, zero symmetry and analytic inequalities.",claim),
      Candidate("RT-002","Prime-zero explicit-formula constraints",Domain.PRIME,"riemann_hypothesis",
        "Prime-counting error terms and zero contributions constrain zero locations.",
        "Explore explicit-formula consequences without assuming RH.",claim),
      Candidate("RT-003","Hilbert-Polya spectral correspondence",Domain.SPECTRAL,"riemann_hypothesis",
        "Investigate a self-adjoint operator whose spectral parameters match all zero ordinates.",
        "Construct an operator and prove complete spectral correspondence; statistics alone are insufficient.",claim),
      Candidate("RT-004","Formal RH theorem obligation",Domain.FORMAL,"riemann_hypothesis",
        "Formalize the exact RH proposition and its dependencies.",
        "Use Lean 4 and Mathlib to check a complete proof term.",claim)
    ]
