"""Demonstrate the correct sequence: discover_rt -> StateMachine -> advance."""
import sys
from pathlib import Path
_pkg = Path(__file__).resolve().parent.parent
if str(_pkg) not in sys.path:
    sys.path.insert(0, str(_pkg))

from purediscover_rt.rt_discovery import discover_rt, RTProblem
from purediscover_rt.rt_candidates import Candidate
from purediscover_rt.rt_states import StateMachine, ResearchState
from purediscover_rt.rt_types import Domain, Evidence, EvidenceKind

# Step 1: run discovery (this attaches evidence)
result = discover_rt(RTProblem(domain="analytic"))
print(f"discover_rt found {len(result['candidates'])} candidates")

# Step 2: reconstruct a Candidate from the dict
d = result["candidates"][0]
print(f"  Candidate {d['id']}: evidence items = {len(d.get('evidence', []))}")

# The dict has evidence, but we need a Candidate object to pass to StateMachine.
# The framework doesn't expose a from_dict(), so we rebuild minimally.
from purediscover_rt.rt_types import MathematicalClaim
claim = MathematicalClaim(d["claim"]["id"], d["claim"]["statement"],
                          d["claim"]["universal"], tuple(d["claim"]["assumptions"]),
                          d["claim"].get("reference", ""))
c = Candidate(d["id"], d["name"], Domain(d["domain"]),
              d["target"], d["hypothesis"], d["strategy"], claim)
for ev in d.get("evidence", []):
    c.add_evidence(Evidence(EvidenceKind(ev["kind"]), ev["passed"],
                            ev["summary"], ev.get("artifact")))

# Step 3: now the state machine has evidence to work with
sm = StateMachine(c)
print(f"  Initial state: {sm.state.value}")

try:
    sm.advance(ResearchState.S1_BASELINE)
    print(f"  → S1_BASELINE: OK")
    sm.advance(ResearchState.S2_GRAMMAR)
    print(f"  → S2_GRAMMAR: OK")
    sm.advance(ResearchState.S3_CANDIDATE)
    print(f"  → S3_CANDIDATE: OK")
except Exception as e:
    print(f"  Blocked: {e}")

print()
print(f"  Final state: {sm.state.value}")
print(f"  History: {sm.history}")

# Step 4: what's blocking further advance?
for target in [ResearchState.S4_SYMBOLIC, ResearchState.S5_NUMERICAL,
               ResearchState.S6_FALSIFICATION, ResearchState.S7_PROOF,
               ResearchState.S8_FORMAL, ResearchState.S9_AUDIT,
               ResearchState.S10_ACCEPTED]:
    try:
        sm.advance(target)
        print(f"  → {target.value}: OK")
    except Exception as e:
        print(f"  → {target.value}: BLOCKED ({e})")
        break

print()
print("=== Framework gaps this reveals ===")
print("1. No from_dict() on Candidate — must rebuild manually from discover_rt output")
print("2. No evidence attached until discover_rt is called")
print("3. State machine requires 8 evidence types but only 2 are ever produced:")
print("     Discovered: DOMAIN, TYPECHECK")
print("     Required:   SYMBOLIC, NUMERICAL, COUNTEREXAMPLE, PROOF_ARTIFACT, LEAN, INDEPENDENT_AUDIT")
print("4. Nothing in the repo produces the missing 6 evidence kinds")
