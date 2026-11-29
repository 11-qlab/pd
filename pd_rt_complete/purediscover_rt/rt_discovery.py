from dataclasses import dataclass,field
from .rt_candidates import canonical_candidates
from .rt_types import Domain,Evidence,EvidenceKind

@dataclass
class RTProblem:
    domain: str = "analytic"
    target: str = "riemann_hypothesis"
    constraints: dict = field(default_factory=dict)

def discover_rt(problem):
    try: domain=Domain(problem.domain)
    except ValueError: return {"ok":False,"reason":f"Unsupported RT domain: {problem.domain}"}
    found=[c for c in canonical_candidates() if c.domain==domain and
           (not problem.target or c.target==problem.target)]
    for c in found:
        c.add_evidence(Evidence(EvidenceKind.TYPECHECK,True,"Candidate schema loaded."))
        c.add_evidence(Evidence(EvidenceKind.DOMAIN,True,f"Domain selected: {domain.value}."))
    return {"ok":True,"domain":domain.value,"candidates":[c.to_dict() for c in found],
            "warning":"Candidate generation is not proof of RH."}
