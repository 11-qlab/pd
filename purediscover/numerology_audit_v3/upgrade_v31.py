"""v3.1 upgrades: (1) positive control on a second grammar (C),
(2) a third constant: sin^2(theta_W) = 0.23122."""
import numpy as np, mpmath as mp, math
from numerology_audit import build, best_errors, best_expression, data_path
mp.mp.dps = 30

print("="*72); print("UPGRADE 1: POSITIVE CONTROL ON GRAMMAR C (10 terms, +-4)"); print("="*72)
S = build(("C", 4, 10))
null = np.load(data_path('null_C.npz'))['err']
e_crit = float(np.quantile(null, 0.05)); rho = 1.0/null.mean()
print(f"space {S['size']:,}   rho = {rho:.3e}   resolution 1/rho = {1/rho:.2e}   eps_crit(5%) = {e_crit:.2e}")
rng = np.random.default_rng(606)
plant = []
while len(plant) < 120:
    c = rng.integers(-4, 5, 10).astype(float)
    v = float(c @ np.array(S['bases']))
    if 100 < v < 200: plant.append(v)
plant = np.array(plant)
print(f"  {'noise sigma':>12s} {'detected':>10s} {'median eps_min':>15s}")
for sig in (0.0, 1e-9, 1e-8, 1e-7, 3e-7, 1e-6, 1e-5):
    tg = plant + rng.normal(0, sig, len(plant)) if sig > 0 else plant.copy()
    e = best_errors(tg, S)
    print(f"  {sig:12.1e} {np.mean(e < e_crit):9.0%} {np.median(e):15.2e}")
print("  => same behaviour as grammar A: resolves membership below its own resolution, chance above.")

print("\n"+"="*72); print("UPGRADE 2: THIRD CONSTANT  sin^2(theta_W) = 0.23122 +- 0.00004"); print("="*72)
SIN2 = 0.23122; DELTA_S = 4e-5; SPAN_S = 1.0
S = build(("A", 3, 14))
e, terms, val = best_expression(SIN2, S)
print(f"  best fit: {val:.15f}   err = {e:.3e}")
print("   " + " ".join(f"{c:+d}*{n}" for c, n in terms))
tg = np.random.default_rng(707).uniform(0, 1, 500)
err = best_errors(tg, S)
rho_s = 1.0/err.mean()
print(f"  null run, 500 targets on [0,1]: median {np.median(err):.3e}, rho = {rho_s:.3e}")
print(f"  P(E_random <= E_target) = {np.mean(err < e):.1%}")
print(f"  pass rate at its own precision ({DELTA_S:.0e}) = {np.mean(err < DELTA_S):.1%}")
pmin = rho_s*DELTA_S
print(f"  detectability bound: p_min = rho*delta = {rho_s:.2e} * {DELTA_S:.0e} = {pmin:.2e}"
      f"  -> {'no significance possible' if pmin >= 1 else 'capped at %.1f sigma' % float(mp.sqrt(2)*mp.erfinv(1-pmin))}")
print("  => same verdict as alpha: a 5-digit constant cannot be certified special by a")
print("     6.8e11-expression grammar, because the null is far denser than the precision.")
