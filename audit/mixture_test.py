"""T5: can a two-parameter mixture reproduce the (c2=0.20, p=4.55, slope=0.14) signature?"""
import csv
import numpy as np
from scipy import optimize, stats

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

def fit_c2_p_slope(lam, delta, tc_obs, tc_true):
    mask = np.isfinite(delta) & (lam > 0.4) & (lam < 4.5) & (np.abs(delta) < 5)
    if mask.sum() < 10: return (np.nan, np.nan, np.nan)
    lm, dm = lam[mask], delta[mask]
    c2 = np.sum(dm * lm**2) / np.sum(lm**4)
    log_p, _, _, _, _ = stats.linregress(np.log(lm), np.log(np.abs(dm)+1e-12))
    s, _, _, _, _ = stats.linregress(lam, tc_obs / tc_true)
    return c2, log_p, s

rows = list(csv.DictReader(open("audit/experimental.csv")))
lam = np.array([float(r["lambda"]) for r in rows])
wlog = np.array([float(r["omega_log"]) for r in rows])
mu = np.array([float(r["mu_star"]) for r in rows])
tc = np.array([float(r["Tc_K"]) for r in rows])

tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
mask = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
lam, wlog, mu, tc, tc_ad = lam[mask], wlog[mask], mu[mask], tc[mask], tc_ad[mask]

# Mixture hypotheses: Delta_lambda = a*lam^2 + b*lam^3
hypotheses = {
    "pure_lam2":          (0.20, 0.0),
    "pure_lam3":          (0.0, 0.05),
    "mix_lam2_lam3_1":    (0.15, 0.02),
    "mix_lam2_lam3_2":    (0.10, 0.03),
    "mix_lam2_lam3_3":    (0.05, 0.04),
    "mix_lam2_lam3_neg":  (0.30, -0.03),
}

rng = np.random.default_rng(42)
print(f"{'hypothesis':22s} {'c2_rec':>10s} {'p_rec':>8s} {'slope_rec':>10s}")
for name, (a, b) in hypotheses.items():
    c2s, ps, ss = [], [], []
    for _ in range(100):
        dl = a * lam**2 + b * lam**3
        tc_true = tc_ad
        tc_obs = np.array([ad(l + d, w, m) for l,w,m,d in zip(lam,wlog,mu,dl)])
        tc_obs = tc_obs * (1 + rng.normal(0, 0.05, size=len(tc_obs)))
        le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wlog,mu,tc_obs)])
        c2, p, s = fit_c2_p_slope(lam, le - lam, tc_obs, tc_true)
        if np.isfinite(c2): c2s.append(c2)
        if np.isfinite(p): ps.append(p)
        if np.isfinite(s): ss.append(s)
    print(f"{name:22s} {np.mean(c2s):>+10.3f} {np.mean(ps):>8.2f} {np.mean(ss):>+10.3f}")

print(f"\n{'OBSERVED':22s} {0.200:>+10.3f} {4.55:>8.2f} {0.137:>+10.3f}")
