"""T9: leave-one-source-out. Is the signal dominated by one file?"""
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

def fit(subset):
    lam = np.array([float(r["lambda"]) for r in subset])
    wlog = np.array([float(r["omega_log"]) for r in subset])
    mu = np.array([float(r["mu_star"]) for r in subset])
    tc = np.array([float(r["Tc_K"]) for r in subset])
    tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
    mask = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
    if mask.sum() < 30: return None
    lam, wlog, mu, tc, tc_ad = lam[mask], wlog[mask], mu[mask], tc[mask], tc_ad[mask]
    s, i, r, p, _ = stats.linregress(lam, tc/tc_ad)
    le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wlog,mu,tc)])
    dl = le - lam
    mk = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
    c2 = np.sum(dl[mk] * lam[mk]**2) / np.sum(lam[mk]**4)
    return s, c2, len(lam)

full = fit(rows)
print(f"FULL      slope={full[0]:+.4f}  c2={full[1]:+.4f}  n={full[2]}\n")

sources = sorted(set(r["source"] for r in rows))
for src in sources:
    sub = [r for r in rows if r["source"] != src]
    f = fit(sub)
    if f:
        print(f"−{src:30s}  slope={f[0]:+.4f}  c2={f[1]:+.4f}  n={f[2]}")
