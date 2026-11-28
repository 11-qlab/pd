"""T7: test whether lambda^4, lambda^5, lambda^6 reproduce the observed signature."""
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
lam = np.array([float(r["lambda"]) for r in rows])
wlog = np.array([float(r["omega_log"]) for r in rows])
mu = np.array([float(r["mu_star"]) for r in rows])
tc = np.array([float(r["Tc_K"]) for r in rows])

tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
mask = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
lam, wlog, mu, tc, tc_ad = lam[mask], wlog[mask], mu[mask], tc[mask], tc_ad[mask]

def signature(lam, tc_obs, tc_ad):
    ratio = tc_obs / tc_ad
    s, i, r, p, _ = stats.linregress(lam, ratio)
    le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wlog,mu,tc_obs)])
    dl = le - lam
    mk = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
    if mk.sum() < 10: return None
    c2 = np.sum(dl[mk] * lam[mk]**2) / np.sum(lam[mk]**4)
    pf, _, _, _, _ = stats.linregress(np.log(lam[mk]), np.log(np.abs(dl[mk])+1e-12))
    return s, c2, pf

rng = np.random.default_rng(42)
print(f"{'hypothesis':16s} {'c2_rec':>10s} {'p_rec':>8s} {'slope_rec':>10s}")
for p_exp, c in [(4, 0.015), (4, 0.020), (5, 0.003), (5, 0.004), (6, 0.0006), (6, 0.0008)]:
    c2s, ps, ss = [], [], []
    for _ in range(150):
        dl = c * lam**p_exp
        tc_obs = np.array([ad(l+d,w,m) for l,w,m,d in zip(lam,wlog,mu,dl)])
        tc_obs = tc_obs * (1 + rng.normal(0, 0.05, size=len(tc_obs)))
        sig = signature(lam, tc_obs, tc_ad)
        if sig:
            c2s.append(sig[1]); ps.append(sig[2]); ss.append(sig[0])
    name = f"lam^{p_exp}_c{c:.4f}"
    print(f"{name:16s} {np.mean(c2s):>+10.3f} {np.mean(ps):>8.2f} {np.mean(ss):>+10.3f}")
print(f"{'OBSERVED':16s} {0.200:>+10.3f} {4.55:>8.2f} {0.137:>+10.3f}")
