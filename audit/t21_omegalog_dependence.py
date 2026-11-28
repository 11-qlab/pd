"""T21: Vertex correction predicts dl ~ lambda * (omega_0/eps_F)^n.
If eps_F is roughly fixed per material, dl/lambda should grow with omega_log.
This test does NOT use any class labels — it is classification-free."""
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

def classify_physics(tc, wlog):
    if tc > 50 and wlog > 500:  return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

rows = list(csv.DictReader(open("audit/experimental.csv")))
lam = np.array([float(r["lambda"]) for r in rows])
wl  = np.array([float(r["omega_log"]) for r in rows])
mu  = np.array([float(r["mu_star"]) for r in rows])
tc  = np.array([float(r["Tc_K"]) for r in rows])
cls = np.array([classify_physics(t, w) for t, w in zip(tc, wl)])

tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wl,mu)])
mk = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
lam, wl, mu, tc, tc_ad, cls = lam[mk], wl[mk], mu[mk], tc[mk], tc_ad[mk], cls[mk]
le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wl,mu,tc)])
dl = le - lam
mk = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
lam, wl, dl, cls = lam[mk], wl[mk], dl[mk], cls[mk]
print(f"Filtered rows for omega_log regression: n={len(lam)}")

def ols(X, y, label):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = float(np.sum(resid**2) / dof)
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full_like(beta, np.nan)
    print(f"\n{label} (n={len(y)})")
    names = ["log(lambda)", "log(omega_log)", "const"]
    for i, nm in enumerate(names[:X.shape[1]]):
        t = beta[i] / se[i] if se[i] > 0 else float("nan")
        print(f"  {nm:16s}  beta = {beta[i]:+9.4f} ± {se[i]:7.4f}   t = {t:+8.2f}")
    return beta, se

# Hypothesis A: dl/lambda is power law in lambda and omega_log
y = dl / lam
X = np.column_stack([np.log(lam), np.log(wl), np.ones(len(lam))])
beta, se = ols(X, y, "H_A: dl/lambda ~ lambda^a * omega_log^b")

print("\n=== DECISION on H_A ===")
b, bse = beta[1], se[1]
if b > 0 and b / bse > 2:
    print(f"  omega_log exponent b = {b:+.3f} (t={b/bse:+.2f}) -> SIGNIFICANT POSITIVE")
    print("  VERTEX SIGNATURE: dl grows with omega_log. Consistent with nonadiabatic/vertex mechanism.")
    print("  Physical reading: dl/lambda ~ omega_log^b, expected b ~ 1 for first-order vertex.")
elif abs(b / bse) < 2:
    print(f"  omega_log exponent b = {b:+.3f} (t={b/bse:+.2f}) -> NOT SIGNIFICANT")
    print("  NO omega_log dependence. Vertex mechanism is FALSIFIED by this test.")
    print("  Correction is purely lambda-dependent — no known mechanism predicts this.")
else:
    print(f"  omega_log exponent b = {b:+.3f} (t={b/bse:+.2f}) -> NEGATIVE significant")
    print("  Anti-vertex: dl DECREASES with omega_log. Correction is stronger for LOW omega.")
    print("  This points to a lattice-instability or anharmonic channel, not vertex.")

# Stratified check by class to see if b is consistent
print("\n=== Same regression per physics class ===")
for cname in ["hydride_like", "conventional", "anomalous"]:
    m = (cls == cname)
    if m.sum() < 10: 
        print(f"  {cname}: n={m.sum()} — skip")
        continue
    y_c = dl[m] / lam[m]
    X_c = np.column_stack([np.log(lam[m]), np.log(wl[m]), np.ones(m.sum())])
    beta_c, se_c = ols(X_c, y_c, f"  [{cname}]")

# Multivariate with interaction: does omega_log matter controlling for class?
print("\n=== Control for class: dl/lambda = a*log(lam) + b*log(wl) + class dummies ===")
dummy_hyd = (cls == "hydride_like").astype(float)
dummy_ano = (cls == "anomalous").astype(float)
X_c = np.column_stack([np.log(lam), np.log(wl), dummy_hyd, dummy_ano, np.ones(len(lam))])
beta_c, se_c = ols(X_c, dl/lam, "  with class dummies")
b_ctl = beta_c[1]
print("\n=== DECISION on controlled test ===")
if b_ctl / se_c[1] > 2 and b_ctl > 0:
    print(f"  omega_log exponent STILL positive and significant (b={b_ctl:+.3f}).")
    print("  VERTEX SIGNATURE SURVIVES class control.")
elif abs(b_ctl / se_c[1]) < 2:
    print(f"  omega_log exponent not significant after class control (b={b_ctl:+.3f}).")
    print("  The omega_log signal is really a class-composition artifact.")
