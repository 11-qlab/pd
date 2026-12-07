"""POSITIVE CONTROL: can the framework detect a signal when one exists?
Plant targets that ARE grammar expressions plus known Gaussian noise, then
measure the detection rate against the empirical null."""
import numpy as np, mpmath as mp
from numerology_audit import build, best_errors, BASIS_SETS, data_path
mp.mp.dps = 30
S = build(("A", 3, 14))
null = np.concatenate([np.load(data_path(f))['err'] for f in ('null_A_1.npz','null_A_2.npz','null_A_3.npz')])
e_crit = float(np.quantile(null, 0.05))
rho = 1.0/null.mean()
print(f"grammar A: space {S['size']:,}, local density rho = {rho:.3e} per unit")
print(f"resolution 1/rho = {1/rho:.2e};  5%-detection threshold eps_crit = {e_crit:.2e}")
print(f"alpha's eps_min = 2.19e-09 -> {(2.19e-9)/e_crit:.1f}x above threshold: undetected\n")
rng = np.random.default_rng(505)
# planted expressions, filtered to the search interval
plant = []
while len(plant) < 120:
    c = rng.integers(-3, 4, 14).astype(float)
    v = float(c @ np.array(S['bases']))
    if 100 < v < 200: plant.append(v)
plant = np.array(plant)
print(f"planted signal strength: {len(plant)} exact grammar expressions in [100,200]")
print(f"  {'noise sigma':>12s} {'detected':>10s} {'median eps_min':>15s} {'interpretation':>28s}")
for sig in (0.0, 1e-13, 1e-11, 3e-11, 1e-10, 1e-9, 1e-8, 1e-7):
    tg = plant + rng.normal(0, sig, len(plant)) if sig > 0 else plant.copy()
    e = best_errors(tg, S)
    det = float(np.mean(e < e_crit))
    note = ("exact membership" if sig == 0 else
            "signal resolved" if det > 0.8 else
            "chance level" if det < 0.15 else "transition")
    print(f"  {sig:12.1e} {det:9.0%} {np.median(e):15.2e} {note:>28s}")
print("\n=> the test detects grammar membership only while the perturbation stays")
print(f"   below the grammar's own resolution (~{1/rho:.0e}). Alpha sits at 2.2e-9,")
print("   i.e. ~40x above that resolution: it is 'grammar-like' only in the sense")
print("   that every number is, at the precision the grammar can resolve.")
