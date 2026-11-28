"""Compound-level bootstrap: resample compounds, not rows."""
import csv
import numpy as np
from scipy import optimize, stats
from collections import defaultdict

def ad(lam, wlog, mu):
    d = lam - mu * (1 + 0.62 * lam)
    if d <= 0: return 0.0
    return (wlog / 1.2) * np.exp(np.clip(-1.04*(1+lam)/d, -50, 50))

def invert(lam, wlog, mu, tc_target):
    if tc_target <= 0: return np.nan
    res = optimize.minimize_scalar(
        lambda le: (ad(le, wlog, mu) - tc_target)**2,
        bounds=(0.05, 20.0), method="bounded")
    return res.x if res.success else np.nan

rows = list(csv.DictReader(open("audit/experimental.csv")))
# Group rows by compound
by_compound = defaultdict(list)
for r in rows:
    try:
        lam = float(r["lambda"]); wl = float(r["omega_log"])
        mu = float(r["mu_star"]); tc = float(r["Tc_K"])
        if lam > 0 and wl > 0 and tc > 0:
            by_compound[r["formula"]].append((lam, wl, mu, tc))
    except (KeyError, ValueError):
        continue

compound_names = list(by_compound.keys())
print(f"Compounds: {len(compound_names)}")
print(f"Rows: {sum(len(v) for v in by_compound.values())}")

def compute_stats(pool):
    lam = np.array([r[0] for r in pool])
    wlog = np.array([r[1] for r in pool])
    mu = np.array([r[2] for r in pool])
    tc = np.array([r[3] for r in pool])
    tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
    mask = np.isfinite(tc_ad) & (tc_ad > 0)
    lam, wlog, mu, tc, tc_ad = lam[mask], wlog[mask], mu[mask], tc[mask], tc_ad[mask]
    if len(lam) < 20: return None
    ratio = tc / tc_ad
    s, i, r, p, se = stats.linregress(lam, ratio)
    le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wlog,mu,tc)])
    dl = le - lam
    mk2 = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
    if mk2.sum() < 10: return None
    c2 = np.sum(dl[mk2] * lam[mk2]**2) / np.sum(lam[mk2]**4)
    return {"slope": s, "se": se, "r2": r**2, "c2": c2, "n": len(lam)}

# Point estimate (all rows)
all_pool = [r for v in by_compound.values() for r in v]
point = compute_stats(all_pool)
print(f"\nPoint estimate (all rows):")
print(f"  slope = {point['slope']:+.4f} ± {point['se']:.4f}  (r²={point['r2']:.3f}, n={point['n']})")
print(f"  c2    = {point['c2']:+.4f}")

# Grouped bootstrap: resample compounds with replacement
rng = np.random.default_rng(42)
slopes, c2s = [], []
for _ in range(2000):
    idx = rng.integers(0, len(compound_names), size=len(compound_names))
    pool = [r for i in idx for r in by_compound[compound_names[i]]]
    s = compute_stats(pool)
    if s:
        slopes.append(s["slope"])
        c2s.append(s["c2"])

slopes, c2s = np.array(slopes), np.array(c2s)
print(f"\nGrouped bootstrap (2000 trials, {len(compound_names)} compounds):")
print(f"  slope: mean={slopes.mean():+.4f}, std={slopes.std():.4f}, "
      f"95% CI=[{np.percentile(slopes,2.5):+.4f}, {np.percentile(slopes,97.5):+.4f}]")
print(f"  c2:    mean={c2s.mean():+.4f}, std={c2s.std():.4f}, "
      f"95% CI=[{np.percentile(c2s,2.5):+.4f}, {np.percentile(c2s,97.5):+.4f}]")
print(f"\n  Does grouped 95% CI for slope exclude zero? "
      f"{'YES' if np.percentile(slopes,2.5) > 0 else 'NO'}")
print(f"  Does grouped 95% CI for c2 exclude zero? "
      f"{'YES' if np.percentile(c2s,2.5) > 0 else 'NO'}")
