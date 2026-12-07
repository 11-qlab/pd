"""Power analysis: sweep grammar size and measure (i) selectivity and (ii) whether
alpha passes. Question: does ANY grammar have both?"""
import numpy as np, mpmath as mp, math, json
from numerology_audit import build, best_errors, best_expression, BASIS_SETS
mp.mp.dps = 30
ALPHA = 137.035999177; TOL = 1.22e-7
GRID = [(4,1),(4,2),(4,3),(4,6),(4,12),(6,1),(6,2),(6,3),(6,6),
        (8,1),(8,2),(8,3),(10,1),(10,2),(10,3),(12,2),(12,3),(14,2),(14,3)]
N = 200
rng = np.random.default_rng(404)
tg = rng.uniform(100, 200, N)
rows = []
print(f"{'n':>3s} {'c':>3s} {'space':>14s} {'eps(alpha)':>11s} {'median':>10s} {'pass rate':>9s} "
      f"{'P(E<=Ea)':>9s} {'alpha passes?':>13s} {'selective?':>10s}")
for n, c in GRID:
    S = build(("A", c, n))
    e, terms, val = best_expression(ALPHA, S)
    err = best_errors(tg, S)
    pr = float(np.mean(err < TOL)); pb = float(np.mean(err < e))
    rows.append(dict(n=n, c=c, space=S["size"], eps_a=e, median=float(np.median(err)),
                     pass_rate=pr, p_better=pb, alpha_passes=bool(e < TOL), selective=bool(pr < 0.05)))
    print(f"{n:3d} {c:3d} {S['size']:14,d} {e:11.2e} {np.median(err):10.2e} {pr:9.1%} {pb:9.1%} "
          f"{'PASS' if e<TOL else 'fail':>13s} {'yes' if pr<0.05 else 'no':>10s}")

both = [r for r in rows if r["alpha_passes"] and r["selective"]]
print(f"\ngrammars where alpha passes AND the test is selective: {len(both)}")
print(f"  space needed for a 5% pass rate: span/tol ~ {100/TOL:.1e}  (actual selective spaces are far smaller)")
sel = [r for r in rows if r["selective"]]
if sel:
    print(f"  in selective grammars (pass rate < 5%), alpha passes {sum(r['alpha_passes'] for r in sel)}/{len(sel)} times")
    print(f"  median eps_min there: {np.median([r['median'] for r in sel]):.2e} vs tolerance {TOL:.1e}")
    print(f"  -> alpha would need to beat the median by {np.median([r['median'] for r in sel])/TOL:.0f}x to pass")
json.dump(rows, open('power_sweep.json','w'), indent=1)
print("\nsaved power_sweep.json")
