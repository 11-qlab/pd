"""T8: rebuild with only-measured rows; recompute signature."""
import csv, numpy as np
from scipy import optimize, stats

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def invert(l, w, m, tc):
    if tc <= 0: return np.nan
    r = optimize.minimize_scalar(lambda le: (ad(le,w,m)-tc)**2,
                                  bounds=(0.05,20), method="bounded")
    return r.x if r.success else np.nan

rows = list(csv.DictReader(open("audit/experimental.csv")))

# Exclude DFT sources
DFT_SOURCES = {"eliashberg_calculated", "seed:1890260", "seed:PhysRevB_102_144524_2020"}
exp_rows = [r for r in rows if r["source"] not in DFT_SOURCES]
print(f"Full:         {len(rows)} rows")
print(f"Exp only:     {len(exp_rows)} rows")
print(f"Excluded:     {len(rows) - len(exp_rows)} rows ({sorted(DFT_SOURCES)})")

def analyze(rows, label):
    lam = np.array([float(r["lambda"]) for r in rows])
    wlog = np.array([float(r["omega_log"]) for r in rows])
    mu = np.array([float(r["mu_star"]) for r in rows])
    tc = np.array([float(r["Tc_K"]) for r in rows])
    tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
    mask = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
    lam, wlog, mu, tc, tc_ad = lam[mask], wlog[mask], mu[mask], tc[mask], tc_ad[mask]
    ratio = tc / tc_ad
    s, i, r, p, se = stats.linregress(lam, ratio)
    le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wlog,mu,tc)])
    dl = le - lam
    mk = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
    c2 = np.sum(dl[mk] * lam[mk]**2) / np.sum(lam[mk]**4)
    pf, _, _, _, _ = stats.linregress(np.log(lam[mk]), np.log(np.abs(dl[mk])+1e-12))
    print(f"\n{label}  (n={len(lam)})")
    print(f"  slope = {s:+.4f} ± {se:.4f}   (r²={r**2:.3f})")
    print(f"  c2    = {c2:+.4f}")
    print(f"  p_free= {pf:.3f}")

analyze(rows,     "FULL")
analyze(exp_rows, "EXPERIMENTAL ONLY")
