"""T41: Test theta_eff(lambda) = 1.282 - 0.174*lambda against canonical
superconductors NOT in the training CSV. Pb is the McMillan calibration
material -- it MUST fit at theta=1.2 or the whole theta_eff(lam) claim is
an overfit of the hydride/DFT sample."""
import numpy as np
from scipy import stats

def ad(l, w, m, theta=1.2):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

# Canonical superconductors: lambda, omega_log (K), Tc (K), mu*
# From Carbotte 1990 and material-specific Eliashberg studies
CANON = [
    ("Al",  0.43, 200,  1.18, 0.10),
    ("Sn",  0.72, 150,  3.72, 0.10),
    ("Nb",  1.00, 240,  9.26, 0.11),
    ("V",   0.80, 350,  5.38, 0.11),
    ("Ta",  0.70, 250,  4.48, 0.11),
    ("Pb",  1.55,  60,  7.20, 0.10),
    ("Hg",  1.62,  80,  4.15, 0.10),
]

theta0_fit, A_fit = 1.282, -0.174
print(f"Testing theta_eff(lam) = {theta0_fit:.3f} + ({A_fit:.3f})*lam")
print(f"{'mat':>4s} {'lam':>5s} {'wlog':>5s} {'Tc_obs':>7s} {'Tc_AD':>7s} {'Tc_fit':>7s} "
      f"{'th_AD':>6s} {'th_fit':>7s} {'err_AD%':>8s} {'err_fit%':>9s}")
rows = []
for name, lam, wl, tc_obs, mu in CANON:
    tc_ad = ad(lam, wl, mu, 1.2)
    th_fit = theta0_fit + A_fit*lam
    tc_fit = ad(lam, wl, mu, th_fit)
    err_ad = 100*(tc_ad - tc_obs)/tc_obs
    err_fit = 100*(tc_fit - tc_obs)/tc_obs
    rows.append((name, lam, tc_obs, tc_ad, tc_fit, err_ad, err_fit))
    print(f"{name:>4s} {lam:>5.2f} {wl:>5.0f} {tc_obs:>7.2f} {tc_ad:>7.2f} {tc_fit:>7.2f} "
          f"{1.2:>6.2f} {th_fit:>7.3f} {err_ad:>+8.1f} {err_fit:>+9.1f}")

# RMSE comparison
errs_ad = np.array([r[5] for r in rows])
errs_fit = np.array([r[6] for r in rows])
rmse_ad = float(np.sqrt(np.mean(errs_ad**2)))
rmse_fit = float(np.sqrt(np.mean(errs_fit**2)))
print(f"\nRMSE (Tc prediction error, %):")
print(f"  Baseline AD (theta=1.2): {rmse_ad:.2f}%")
print(f"  theta_eff(lambda) fit:   {rmse_fit:.2f}%")

# Critical: Pb specifically
pb = [r for r in rows if r[0] == "Pb"][0]
print(f"\nPb specifically (McMillan calibration material):")
print(f"  Tc_obs  = {pb[2]:.2f} K")
print(f"  Tc_AD   = {pb[3]:.2f} K  (err {pb[5]:+.1f}%)")
print(f"  Tc_fit  = {pb[4]:.2f} K  (err {pb[6]:+.1f}%)")
if abs(pb[6]) > abs(pb[5]):
    print(f"  -> theta_eff(lambda) makes Pb WORSE. The formula is overfitting")
    print(f"     the hydride+DFT mix, not a universal AD correction.")
elif abs(pb[6]) > 5:
    print(f"  -> theta_eff(lambda) mispredicts Pb by >5%. Formula is not universal.")
else:
    print(f"  -> theta_eff(lambda) improves Pb. Formula is consistent with McMillan.")

# Verdict
print(f"\n=== DECISION ===")
if rmse_fit < rmse_ad and abs(pb[6]) < abs(pb[5]):
    print("  Formula IMPROVES canonical materials AND Pb. Universal correction survives.")
    print("  This is publishable as an AD refinement.")
elif rmse_fit > rmse_ad:
    print(f"  Formula WORSENS canonical materials ({rmse_fit:.1f}% vs {rmse_ad:.1f}% baseline).")
    print("  The theta_eff(lambda) fit is a data-composition artifact, not physics.")
    print("  DO NOT PUBLISH as physics. Publish as data-quality audit only.")
else:
    print("  Mixed. Formula helps some, hurts others. Ambiguous -- check T42.")
