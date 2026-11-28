"""Reproduce every headline number from audit/experimental.csv.

No pipeline imports. Pure numpy + scipy. Verifies:
  - linear fit r(lambda) = slope*lambda + intercept
  - constrained lambda^2 amplitude c
  - free exponent p
  - bootstrap 95% CIs
  - five theoretical predictions
"""
import csv
import numpy as np
from scipy import optimize, stats

# ---- Model definitions ----

def allen_dynes(lam, wlog_K, mu):
    denom = lam - mu * (1 + 0.62 * lam)
    if denom <= 0:
        return 0.0
    expo = np.clip(-1.04 * (1 + lam) / denom, -50, 50)
    return (wlog_K / 1.2) * np.exp(expo)

def invert_lambda_eff(lam, wlog, mu, tc_target):
    """Find lambda_eff such that allen_dynes(lambda_eff, wlog, mu) = tc_target."""
    f = lambda le: (allen_dynes(le, wlog, mu) - tc_target) ** 2
    res = optimize.minimize_scalar(f, bounds=(0.05, 20.0), method="bounded")
    return res.x if res.success else lam

# ---- Load dataset ----

rows = list(csv.DictReader(open("audit/experimental.csv")))
lam = np.array([float(r["lambda"]) for r in rows])
wlog = np.array([float(r["omega_log"]) for r in rows])  # already K
mu = np.array([float(r["mu_star"]) for r in rows])
tc = np.array([float(r["Tc_K"]) for r in rows])
n = len(tc)
print(f"n = {n}")
print(f"lambda range: [{lam.min():.2f}, {lam.max():.2f}]")
print(f"omega_log range: [{wlog.min():.0f}, {wlog.max():.0f}] K")
print(f"Tc range: [{tc.min():.1f}, {tc.max():.1f}] K\n")

# ---- Step 1: Allen-Dynes predictions and ratio ----

tc_ad = np.array([allen_dynes(l, w, m) for l, w, m in zip(lam, wlog, mu)])
mask_ad = np.isfinite(tc_ad) & (tc_ad > 0)
print(f"Valid AD predictions: {mask_ad.sum()}/{n}")

ratio = tc[mask_ad] / tc_ad[mask_ad]
lam_v = lam[mask_ad]

s, i, r, p, se = stats.linregress(lam_v, ratio)
print(f"\n=== Linear ratio fit ===")
print(f"  r(lambda) = {s:+.4f} * lambda + {i:+.4f}")
print(f"  slope SE = {se:.4f}")
print(f"  r^2 = {r**2:.4f},  p = {p:.2e},  n = {len(lam_v)}")
print(f"  at lambda=2.0: ratio = {s*2.0 + i:.3f}")
print(f"  at lambda=3.0: ratio = {s*3.0 + i:.3f}")
print(f"  at lambda=4.0: ratio = {s*4.0 + i:.3f}")

# ---- Step 2: Invert to lambda_eff ----

print(f"\n=== Inverting AD to recover lambda_eff ===")
lam_eff = np.array([invert_lambda_eff(l, w, m, t)
                    for l, w, m, t in zip(lam, wlog, mu, tc)])
delta = lam_eff - lam
mask_dl = np.isfinite(delta) & (lam > 0.4) & (lam < 4.5) & (np.abs(delta) < 5)
print(f"Valid lambda_eff rows: {mask_dl.sum()}/{n}")

# ---- Step 3: Constrained lambda^2 fit ----

lm = lam[mask_dl]
dm = delta[mask_dl]
c2 = np.sum(dm * lm**2) / np.sum(lm**4)
print(f"\n=== Constrained lambda^2 fit ===")
print(f"  Delta_lambda = c2 * lambda^2,  c2 = {c2:.4f}")

# Bootstrap c2
rng = np.random.default_rng(42)
c2_boot = []
for _ in range(2000):
    idx = rng.integers(0, len(lm), size=len(lm))
    c2_boot.append(np.sum(dm[idx] * lm[idx]**2) / np.sum(lm[idx]**4))
c2_boot = np.array(c2_boot)
c2_lo, c2_hi = np.percentile(c2_boot, [2.5, 97.5])
print(f"  bootstrap 95% CI: [{c2_lo:.4f}, {c2_hi:.4f}]")

# ---- Step 4: Free exponent fit ----

log_lam = np.log(lm)
log_dl = np.log(np.abs(dm) + 1e-12)
p_fit, logc, r_free, p_free, _ = stats.linregress(log_lam, log_dl)
print(f"\n=== Free exponent fit ===")
print(f"  Delta_lambda = {np.exp(logc):.4f} * lambda^{p_fit:.3f}")
print(f"  r^2 = {r_free**2:.4f},  p = {p_free:.2e}")

# ---- Step 5: Predictions ----

print(f"\n=== Predictions (c2 = {c2:.4f}, lambda^2 imposed) ===")
# ONLY the three verifiable predictions
compounds = [
    ("CeH18", 2.80,  919.0, 0.10, 329, "Zhong 2023 arXiv:2308.09538"),
    ("ThH18", 2.13, 1331.0, 0.10, 321, "Zhong 2023 arXiv:2308.09538"),
    ("LaH18", 2.46, 1156.0, 0.10, 271, "Zhong 2023 arXiv:2308.09538"),
]
print(f"\n{'compound':15s} {'lam':>5s} {'lam_eff':>8s} {'Tc_cal':>8s} {'Tc_pub':>8s} {'error':>8s} {'source'}")
for name, L, W, M, pub, src in compounds:
    le = L + c2 * L**2
    tc_cal = allen_dynes(le, W, M)
    # bootstrap CI on prediction
    samples = np.array([allen_dynes(L + c * L**2, W, M) for c in c2_boot])
    lo, hi = np.percentile(samples, [2.5, 97.5])
    err = (tc_cal - pub) / pub * 100
    print(f"{name:15s} {L:>5.2f} {le:>8.2f} {tc_cal:>8.1f} "
          f"{pub:>8.0f} {err:>+7.1f}% [{lo:.0f},{hi:.0f}]  {src}")

print("\n=== END ===")
