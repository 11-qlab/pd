"""Post-Meta-Wall calibration of the McMillan formula.

1. Fit observed ratio Tc_obs / Tc_AllenDynes from 242 experimental rows.
2. Invert the McMillan formula to recover lambda_eff per row.
3. Extract Delta_lambda_vertex(lambda) = lambda_eff - lambda.
4. Fit Delta_lambda_vertex = c * lambda^p to get the vertex-correction scaling.
5. Predict Tc for Mg0.7Ca0.3PdH3 and LaH4 with the calibrated formula.
"""
import numpy as np
from scipy import stats, optimize
import sys
sys.path.insert(0, "/root/projects/genesis/purediscover")
from purediscover.quantum_scientist.datasets import DATASETS


def mc(lam, wlog, mu, lam_eff=None):
    L = lam if lam_eff is None else lam_eff
    denom = L - mu * (1 + 0.62 * L)
    if denom <= 0:
        return 0.0
    return (wlog / 1.2) * np.exp(np.clip(-1.04 * (1 + L) / denom, -50, 50))


def invert(lam, wlog, mu, tc_target):
    """Find lambda_eff such that mc(lam_eff) = tc_target."""
    f = lambda L: (mc(lam, wlog, mu, L) - tc_target) ** 2
    res = optimize.minimize_scalar(f, bounds=(0.05, 15.0), method='bounded')
    return res.x if res.success else lam


def load_242():
    lam_all, wlog_all, mu_all, tc_all = [], [], [], []
    for name in ["hydrides_real", "hydrides_experimental_verified"]:
        d = DATASETS[name]()
        X, y = d["X"], d["y"]
        lam = X[:, 0]
        wlog = X[:, 1] * 11.6045 if X[:, 1].max() < 300 else X[:, 1]
        mu = X[:, 2]
        pred = np.array([mc(l, w, m) for l, w, m in zip(lam, wlog, mu)])
        mask = np.isfinite(pred) & (pred > 0) & (y > 0)
        lam_all.append(lam[mask]); wlog_all.append(wlog[mask])
        mu_all.append(mu[mask]); tc_all.append(y[mask])
    return map(np.concatenate, [lam_all, wlog_all, mu_all, tc_all])


lam, wlog, mu, tc = load_242()
print(f"n = {len(tc)} combined experimental rows")

# Empirical ratio fit
tc_ad = np.array([mc(l, w, m) for l, w, m in zip(lam, wlog, mu)])
ratio = tc / tc_ad
s, i, r, p, _ = stats.linregress(lam, ratio)
print(f"\nRatio fit: r(λ) = {s:+.4f}·λ + {i:+.4f}   "
      f"r² = {r**2:.3f}   p = {p:.2e}")

# Invert McMillan to get lambda_eff per row
lam_eff = np.array([invert(l, w, m, t) for l, w, m, t in zip(lam, wlog, mu, tc)])
delta_lam = lam_eff - lam

# Fit Delta_lambda = c * lambda^p
mask = np.isfinite(delta_lam) & (lam > 0) & (lam < 5) & (delta_lam > -2) & (delta_lam < 5)
log_lam = np.log(lam[mask])
log_dl = np.log(np.abs(delta_lam[mask]) + 1e-9)
s2, i2, r2, p2, _ = stats.linregress(log_lam, log_dl)
c = np.exp(i2)
print(f"\nDelta_lambda_vertex = {c:.4f} · λ^{s2:.3f}   "
      f"(r² = {r2**2:.3f} on |Δλ| in log-log)")
print(f"  interpreted as: vertex correction ~ λ^{s2:.2f}")

# Predictions — use literature adiabatic AD as reference, multiply by r(λ)
print("\n" + "=" * 60)
print("PREDICTIONS (using calibrated ratio)")
print("=" * 60)

compound_params = [
    ("Mg0.7Ca0.3PdH3", 3.20, 800.0, 0.10, "295 K (published post-MW)"),
    ("LaH4",           1.70, 1000.0, 0.10, "115 K (published anharmonic)"),
    ("CeH18",          2.80, 919.0, 0.10, "329 K (Eliashberg, unmeasured)"),
    ("ThH18",          2.13, 1331.0, 0.10, "321 K (Eliashberg, unmeasured)"),
    ("LaH18",          2.46, 1156.0, 0.10, "271 K (Eliashberg, unmeasured)"),
]

print(f"\n{'compound':20s}  {'λ':>5s}  {'Tc_AD':>8s}  {'r(λ)':>7s}  "
      f"{'Tc_pred':>8s}  {'published':>22s}")
for name, L, W, M, ref in compound_params:
    tc_ad_i = mc(L, W, M)
    r_i = s * L + i
    tc_pred = tc_ad_i * r_i
    print(f"{name:20s}  {L:>5.2f}  {tc_ad_i:>8.1f}  {r_i:>7.3f}  "
          f"{tc_pred:>8.1f}  {ref:>22s}")
