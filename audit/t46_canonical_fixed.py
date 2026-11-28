"""T46 (fixed): Re-test theta_eff(lam) on canonical superconductors with
per-material mu* instead of uniform 0.10.

Changes vs the original:
  - th_req solved with brentq over (0.5, 3.0); a material whose Tc cannot be
    reproduced in that range is reported as nan instead of silently clipped.
  - The DECISION block now checks the RMSE it computes, not just the slope.
  - Leave-one-out slope stability is printed, so a sign that depends on one
    or two materials is visible instead of hidden behind a single sigma.
  - theta0_fit/A_fit are labelled as frozen inputs from the upstream fit.
"""
import numpy as np
from scipy import optimize

def ad(l, w, m, theta=1.2):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

CANON = [
    ("Al",  0.43, 200,  1.18, 0.10),
    ("Sn",  0.72, 150,  3.72, 0.11),
    ("Nb",  1.00, 240,  9.26, 0.13),
    ("V",   0.80, 350,  5.38, 0.15),
    ("Ta",  0.70, 250,  4.48, 0.14),
    ("Pb",  1.55,  60,  7.20, 0.12),
    ("Hg",  1.62,  80,  4.15, 0.16),
]

def fit_theta_per_material(lam, wl, mu, tc):
    """Solve AD(theta) = tc exactly. nan if no root in [0.5, 3.0]."""
    f = lambda th: ad(lam, wl, mu, th) - tc
    try:
        if f(0.5) * f(3.0) > 0:
            return float("nan")
        return optimize.brentq(f, 0.5, 3.0, xtol=1e-10)
    except Exception:
        return float("nan")

# frozen from the upstream (T40) fit on the full sample
theta0_fit, A_fit = 1.282, -0.174
print(f"theta_eff(lam) = {theta0_fit:.3f} + ({A_fit:+.3f})*lam  "
      f"[FROZEN input, not refitted here]\n")
print(f"{'mat':>4s} {'lam':>5s} {'wlog':>5s} {'mu*':>5s} {'Tc_obs':>7s} "
      f"{'Tc_AD':>7s} {'Tc_AD(th_fit)':>14s} {'th_fit':>7s} {'th_req':>7s} "
      f"{'err_AD%':>8s} {'err_thfit%':>11s}")

rows = []
for name, lam, wl, tc_obs, mu in CANON:
    tc_ad   = ad(lam, wl, mu, 1.2)
    th_fit  = theta0_fit + A_fit*lam
    tc_thf  = ad(lam, wl, mu, th_fit)
    th_req  = fit_theta_per_material(lam, wl, mu, tc_obs)
    err_ad  = 100*(tc_ad  - tc_obs)/tc_obs
    err_thf = 100*(tc_thf - tc_obs)/tc_obs
    rows.append((name, lam, th_fit, th_req, err_ad, err_thf))
    print(f"{name:>4s} {lam:>5.2f} {wl:>5.0f} {mu:>5.2f} {tc_obs:>7.2f} "
          f"{tc_ad:>7.2f} {tc_thf:>14.2f} {th_fit:>7.3f} {th_req:>7.3f} "
          f"{err_ad:>+8.1f} {err_thf:>+11.1f}")

errs_ad   = np.array([r[4] for r in rows])
errs_thfit= np.array([r[5] for r in rows])
rmse_ad   = float(np.sqrt(np.mean(errs_ad**2)))
rmse_thfit= float(np.sqrt(np.mean(errs_thfit**2)))
n_better  = int(np.sum(np.abs(errs_thfit) < np.abs(errs_ad)))

print(f"\nRMSE (Tc prediction error):")
print(f"  Baseline AD (theta=1.2, per-mat mu*): {rmse_ad:8.2f}%")
print(f"  theta_eff(lam) formula:               {rmse_thfit:8.2f}%")
print(f"  Formula improves {n_better}/{len(rows)} materials")

print(f"\n=== theta_required vs theta_formula ===")
print(f"{'mat':>4s} {'lam':>5s} {'th_req':>8s} {'th_formula':>11s} {'diff':>8s} {'%':>7s}")
for name, lam, th_fit, th_req, _, _ in rows:
    diff = th_req - th_fit
    print(f"{name:>4s} {lam:>5.2f} {th_req:>8.3f} {th_fit:>11.3f} "
          f"{diff:>+8.3f} {100*diff/th_fit:>+6.1f}%")

lam_c   = np.array([r[1] for r in rows])
th_req_c= np.array([r[3] for r in rows])
ok = np.isfinite(th_req_c)
coef, cov = np.polyfit(lam_c[ok], th_req_c[ok], 1, cov=True)
slope_c, intercept_c = coef
slope_se = float(np.sqrt(cov[0,0]))
print(f"\nCanonical-only theta_eff(lam) fit (n={int(ok.sum())}):")
print(f"  theta_0 = {intercept_c:+.3f}")
print(f"  A       = {slope_c:+.3f} +/- {slope_se:.3f}")
print(f"  Sample  theta_0 = {theta0_fit:+.3f}, A = {A_fit:+.3f}")
sigma = abs(slope_c - A_fit)/slope_se if slope_se > 0 else float("inf")
print(f"  A difference: {slope_c - A_fit:+.3f}, {sigma:.1f} sigma")

print(f"\n=== Leave-one-out slope stability (does one material set the sign?) ===")
print(f"{'dropped':>8s} {'A_canon':>9s} {'+/-':>7s} {'sign vs sample':>15s}")
for i, (name, *_rest) in enumerate(rows):
    keep = ok.copy(); keep[i] = False
    if keep.sum() < 3: continue
    c, cv = np.polyfit(lam_c[keep], th_req_c[keep], 1, cov=True)
    same = "same" if np.sign(c[0]) == np.sign(A_fit) else "OPPOSITE"
    print(f"{name:>8s} {c[0]:>+9.3f} {np.sqrt(cv[0,0]):>7.3f} {same:>15s}")

signs = []
for i in range(len(rows)):
    keep = ok.copy(); keep[i] = False
    if keep.sum() >= 3:
        c, _ = np.polyfit(lam_c[keep], th_req_c[keep], 1, cov=True)
        signs.append(np.sign(c[0]))
n_flip = sum(1 for s in signs if s != np.sign(A_fit))

print(f"\n=== DECISION ===")
print(f"  sigma difference vs sample: {sigma:.1f}")
print(f"  RMSE: baseline {rmse_ad:.1f}% -> formula {rmse_thfit:.1f}%  "
      f"({'better' if rmse_thfit < rmse_ad else 'WORSE'})")
print(f"  Formula improves {n_better}/{len(rows)} canonical materials")
print(f"  Sign flips when {n_flip}/{len(signs)} single materials are dropped")
if sigma < 2 and rmse_thfit <= rmse_ad and n_flip <= len(signs)//4:
    print("  Canonical A consistent AND formula improves the fit.")
    print("  theta_eff(lam) survives the canonical test.")
elif sigma < 2 and rmse_thfit > rmse_ad:
    print(f"  Canonical A is statistically consistent ({sigma:.1f} sigma), BUT the")
    print(f"  formula makes canonical predictions worse ({rmse_ad:.1f}% -> "
          f"{rmse_thfit:.1f}%), and the slope sign flips with {n_flip} of "
          f"{len(signs)} single deletions.")
    print("  VERDICT: UNDER-POWERED NULL. These 7 rows cannot discriminate a")
    print("  prefactor drift; they do not support the formula either.")
elif sigma >= 2:
    print(f"  Canonical A differs from the sample at {sigma:.1f} sigma.")
    print("  theta_eff(lam) does not generalise to canonical metals.")
