"""Does the candidate generator generate, or does it return a fixed list?"""
import sys
from pathlib import Path
_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from purediscover_rt.rt_candidates import canonical_candidates
from purediscover_rt.rt_discovery import discover_rt, RTProblem

print("=== canonical_candidates() — is it static? ===")
c1 = canonical_candidates()
c2 = canonical_candidates()
print(f"  Call 1: {len(c1)} candidates, IDs: {[c.candidate_id for c in c1]}")
print(f"  Call 2: {len(c2)} candidates, IDs: {[c.candidate_id for c in c2]}")
same = [a.candidate_id == b.candidate_id for a, b in zip(c1, c2)]
print(f"  Identical across calls: {all(same)}")
print(f"  -> The 'generator' is a fixed list of {len(c1)} items.")
print()

print("=== discover_rt — does it search? ===")
for domain in ["analytic", "prime", "spectral", "formal"]:
    r = discover_rt(RTProblem(domain=domain))
    print(f"  domain={domain:10s}  found={len(r['candidates'])} candidate(s)")
print()
print("  -> discovery is a filter over the fixed 4. No search happens.")
print()

print("=== State machine — what has actually walked through it? ===")
try:
    from purediscover_rt.rt_states import StateMachine, ResearchState
    c = c1[0]
    sm = StateMachine(c)
    print(f"  Candidate {c.candidate_id} initialized at state {sm.state.value}")
    print(f"  Advancing to S1_BASELINE (requires DOMAIN evidence)...")
    try:
        sm.advance(ResearchState.S1_BASELINE)
        print(f"  Advanced OK")
    except Exception as e:
        print(f"  Blocked: {e}")
    print()
    print("  -> The state machine is a real workflow gate. Good architecture.")
    print("  -> But nothing in experiments/riemann/ has ever fed it evidence.")
except Exception as e:
    print(f"  state machine error: {e}")
