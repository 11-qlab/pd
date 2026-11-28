"""Determine whether c=0.21 is a real effect or an inversion artifact.

Four tests:
  T1. Null test — pure AD data + realistic noise. What c2 does inversion return?
  T2. Injection-recovery — which true Δλ hypothesis produces observed (c2, p)?
  T3. Heterogeneity — per-source fits. Does the slope depend on one source?
  T4. Unit audit — verify every row's omega_log is consistent with its Tc.
"""
import csv
import numpy as np
from scipy import optimize, stats
from pathlib import Path

CSV_PATH = Path("audit/experimental.csv")

def ad(lam, wlog, mu):
    d = lam - mu * (1 + 0.62 * lam)
    if d <= 0: return 0.0
    return (wlog / 1.2) * np.exp(np.clip(-1.04*(1+lam)/d, -50, 50))

def invert(lam, wlog, mu, tc_target):
    if tc_target <= 0: return np.nan
    f = lambda le: (ad(le, wlog, mu) - tc_target)**2
    res = optimize.minimize_scalar(f, bounds=(0.05, 20.0), method="bounded")
    return res.x if res.success else np.nan

def fit_c2(lam, delta):
    """Constrained λ² fit: minimize ||c·λ² - delta||²."""
    mask = np.isfinite(delta) & (lam > 0.4) & (lam < 4.5) & (np.abs(delta) < 5)
    if mask.sum() < 5: return np.nan, np.nan, np.nan
    lm, dm = lam[mask], delta[mask]
    c2 = np.sum(dm * lm**2) / np.sum(lm**4)
    log_p, log_c, r, _, _ = stats.linregress(np.log(lm), np.log(np.abs(dm)+1e-12))
    return c2, np.exp(log_c), log_p

def fit_ratio(lam, ratio):
    mask = np.isfinite(ratio)
    if mask.sum() < 5: return np.nan, np.nan, np.nan
    s, i, r, p, se = stats.linregress(lam[mask], ratio[mask])
    return s, i, r**2

# ---------- Load real data ----------
rows = list(csv.DictReader(open(CSV_PATH)))
lam = np.array([float(r["lambda"]) for r in rows])
wlog = np.array([float(r["omega_log"]) for r in rows])
mu = np.array([float(r["mu_star"]) for r in rows])
tc = np.array([float(r["Tc_K"]) for r in rows])
sources = [r["source"] for r in rows]
n = len(lam)
print(f"Real data: n={n}")

# Reference values
tc_ad_real = np.array([ad(l, w, m) for l, w, m in zip(lam, wlog, mu)])
mask_real = np.isfinite(tc_ad_real) & (tc_ad_real > 0) & (tc > 0)
lam_r, wlog_r, mu_r, tc_r = lam[mask_real], wlog[mask_real], mu[mask_real], tc[mask_real]
ratio_r = tc_r / tc_ad_real[mask_real]
c2_real, c_real, p_real = fit_c2(lam_r, np.array([invert(l,w,m,t) for l,w,m,t in zip(lam_r,wlog_r,mu_r,tc_r)]) - lam_r)
s_real, i_real, r2_real = fit_ratio(lam_r, ratio_r)
print(f"Reference: c2={c2_real:.3f}, p_free={p_real:.3f}, ratio slope={s_real:.3f}\n")

# ---------- T1: Null test ----------
print("=" * 60)
print("T1: NULL TEST — pure AD data, does inversion invent c2=0.21?")
print("=" * 60)
rng = np.random.default_rng(42)
null_c2s, null_ps, null_slopes = [], [], []
for trial in range(500):
    # Use empirical (λ, ω_log, μ*) but replace Tc with pure AD
    tc_true = np.array([ad(l,w,m) for l,w,m in zip(lam_r,wlog_r,mu_r)])
    # Add 5% multiplicative noise on Tc (typical measurement error)
    tc_noisy = tc_true * (1 + rng.normal(0, 0.05, size=len(tc_true)))
    lam_eff = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam_r,wlog_r,mu_r,tc_noisy)])
    c2_n, _, p_n = fit_c2(lam_r, lam_eff - lam_r)
    s_n, _, _ = fit_ratio(lam_r, tc_noisy / tc_true)
    if np.isfinite(c2_n): null_c2s.append(c2_n)
    if np.isfinite(p_n): null_ps.append(p_n)
    if np.isfinite(s_n): null_slopes.append(s_n)
null_c2s, null_ps, null_slopes = map(np.array, [null_c2s, null_ps, null_slopes])
print(f"  On pure AD + 5% noise, 500 trials:")
print(f"    c2  : mean={null_c2s.mean():+.3f}, std={null_c2s.std():.3f}, "
      f"95% CI=[{np.percentile(null_c2s,2.5):+.3f}, {np.percentile(null_c2s,97.5):+.3f}]")
print(f"    p   : mean={null_ps.mean():+.2f}, std={null_ps.std():.2f}")
print(f"    slope(ratio): mean={null_slopes.mean():+.3f}, std={null_slopes.std():.3f}")
print(f"  Observed value: c2={c2_real:.3f}, p={p_real:.3f}, slope={s_real:.3f}")
verdict1 = (c2_real > np.percentile(null_c2s, 97.5))
print(f"  → Real c2 outside null 95% CI? {'YES' if verdict1 else 'NO (indistinguishable from noise)'}")

# ---------- T2: Injection-recovery ----------
print(f"\n{'='*60}")
print("T2: INJECTION-RECOVERY — which true model produces observed signature?")
print("=" * 60)
hypotheses = {
    "null":              lambda lam: 0.0 * lam,
    "uniform_1.05x":     None,  # handled separately
    "true_dl_0.21_lam2": lambda lam: 0.21 * lam**2,
    "true_dl_0.15_lam":  lambda lam: 0.15 * lam,
    "true_dl_0.05_lam3": lambda lam: 0.05 * lam**3,
    "true_dl_0.30_lam2": lambda lam: 0.30 * lam**2,
}
print(f"  {'hypothesis':20s} {'c2_recovered':>14s} {'p_recovered':>12s} {'slope_rec':>10s}")
for name, fn in hypotheses.items():
    c2s, ps, ss = [], [], []
    for _ in range(200):
        tc_true = np.array([ad(l,w,m) for l,w,m in zip(lam_r,wlog_r,mu_r)])
        if name == "uniform_1.05x":
            tc_obs = tc_true * 1.05
        else:
            dl = np.array([fn(l) for l in lam_r])
            tc_obs = np.array([ad(l + d, w, m) for l,w,m,d in zip(lam_r,wlog_r,mu_r,dl)])
        # Add 5% multiplicative noise
        tc_obs = tc_obs * (1 + rng.normal(0, 0.05, size=len(tc_obs)))
        le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam_r,wlog_r,mu_r,tc_obs)])
        c2_n, _, p_n = fit_c2(lam_r, le - lam_r)
        s_n, _, _ = fit_ratio(lam_r, tc_obs / tc_true)
        if np.isfinite(c2_n): c2s.append(c2_n)
        if np.isfinite(p_n): ps.append(p_n)
        if np.isfinite(s_n): ss.append(s_n)
    print(f"  {name:20s} {np.mean(c2s):>+10.3f}±{np.std(c2s):.3f} {np.mean(ps):>10.2f}±{np.std(ps):.2f} {np.mean(ss):>+8.3f}")
print(f"  {'OBSERVED':20s} {c2_real:>+10.3f}       {p_real:>10.2f}       {s_real:>+8.3f}")

# ---------- T3: Heterogeneity ----------
print(f"\n{'='*60}")
print("T3: HETEROGENEITY — per-source fits")
print("=" * 60)
src_arr = np.array([sources[i] for i in range(n) if mask_real[i]])
unique_sources = sorted(set(src_arr))
print(f"  {'source':30s} {'n':>4s} {'c2':>8s} {'slope':>8s}")
for src in unique_sources:
    mask_s = src_arr == src
    if mask_s.sum() < 5: continue
    lam_s = lam_r[mask_s]
    le_s = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam_r[mask_s], wlog_r[mask_s], mu_r[mask_s], tc_r[mask_s])])
    c2_s, _, _ = fit_c2(lam_s, le_s - lam_s)
    s_s, _, _ = fit_ratio(lam_s, tc_r[mask_s] / tc_ad_real[mask_real][mask_s])
    print(f"  {src:30s} {mask_s.sum():>4d} {c2_s:>+8.3f} {s_s:>+8.3f}")

# ---------- T4: Unit audit ----------
print(f"\n{'='*60}")
print("T4: UNIT AUDIT — flag rows whose omega_log looks like K vs meV")
print("='*60")
# For each row, compute expected omega_log from Tc via inverse
# If observed omega_log / expected omega_log is near 11.6, row may have units swapped
suspicious = []
for i in range(len(lam_r)):
    # Estimate omega_log that would be needed for this Tc at this λ, μ
    # Tc = (wlog/1.2) * exp(Expo); so wlog = 1.2 * Tc / exp(Expo)
    L, M = lam_r[i], mu_r[i]
    d = L - M * (1 + 0.62*L)
    if d <= 0: continue
    expo = np.clip(-1.04*(1+L)/d, -50, 50)
    wlog_implied = 1.2 * tc_r[i] / np.exp(expo)
    ratio_w = wlog_r[i] / max(wlog_implied, 1e-9)
    if ratio_w < 0.3 or ratio_w > 5:
        suspicious.append((i, lam_r[i], wlog_r[i], wlog_implied, ratio_w))
print(f"  Suspicious rows (observed vs implied omega_log ratio outside [0.3, 5]): {len(suspicious)}")
for s in suspicious[:10]:
    print(f"    λ={s[1]:.2f}  ω_log_obs={s[2]:.0f}  ω_log_implied={s[3]:.0f}  ratio={s[4]:.2f}")
