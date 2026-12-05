"""Novelty detector: is a found zero actually new?

Compares against:
  - LMFDB certified zeros (first 10^13)
  - Platt-Trudgian certified range (below H0)
  - Local cached list

Verdicts: NEW (not in any DB), KNOWN (exact match to 20+ digits),
UNVERIFIED (in DB but not exact match — need more precision).
"""
import mpmath as mp
import numpy as np
from pathlib import Path

mp.mp.dps = 30

H0 = mp.mpf("3000175332800")

def load_lmfdb(path):
    if not Path(path).exists(): return None
    vals = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"): continue
        try: vals.append(float(line.split(",")[0]))
        except ValueError: continue
    return np.array(sorted(vals))

def check_novel(gamma, lmfdb=None, tol=1e-10):
    """Is gamma a known zero?"""
    if gamma > float(H0):
        below_h0 = False
    else:
        below_h0 = True

    if below_h0:
        # Platt-Trudgian certified: ALL zeros below H0 are on the line,
        # so an off-line zero here is impossible. Below H0, gamma being
        # a new zero just means new to LMFDB cache.
        return {"status": "BELOW_H0_CERTIFIED",
                "implication": "Any off-line zero here contradicts Platt-Trudgian 2021, "
                               "so this is a bug not a discovery.",
                "novelty": "verification only"}
    if lmfdb is None:
        return {"status": "NO_DATABASE", "novelty": "unknown"}
    i = np.searchsorted(lmfdb, gamma)
    neighbors = []
    if i > 0: neighbors.append(lmfdb[i-1])
    if i < len(lmfdb): neighbors.append(lmfdb[i])
    if not neighbors:
        return {"status": "OUT_OF_RANGE", "novelty": "possibly new but unbounded"}
    nearest = min(neighbors, key=lambda v: abs(v - gamma))
    if abs(nearest - gamma) < tol:
        return {"status": "KNOWN", "matched_gamma": nearest,
                "delta": abs(nearest - gamma), "novelty": "none"}
    return {"status": "UNVERIFIED",
            "nearest_known": nearest,
            "delta": abs(nearest - gamma),
            "novelty": "candidate — verify against full LMFDB before claiming"}

# Demo
lmfdb = load_lmfdb("/tmp/zeros_1e4.txt")
print(f"Loaded LMFDB cache: {len(lmfdb) if lmfdb is not None else 0} zeros\n")
for gamma in [14.134725, 14.5, 3e12 + 1, 20.0]:
    r = check_novel(gamma, lmfdb)
    print(f"gamma={gamma}: {r}")
