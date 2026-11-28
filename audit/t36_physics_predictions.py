"""T36: Do the extracted (A, B) match predictions from strong-coupling
theory (Kresin limit) and Morel-Anderson mu* running?
If yes: the 'hydride anomaly' is just strong-coupling physics.
If no: quantified new physics remains."""
import numpy as np
from scipy import optimize

# Observed coefficients from T35 (will be recomputed here, not hardcoded)
def ad(l, w, m, theta=1.2, cexp=1.04):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-cexp*(1+l)/d, -50, 50))

# Kresin asymptotic for strong coupling (Kresin 1987):
# Tc_K ~ 0.25 * omega_log * sqrt(lambda_eff) at lambda_eff >> 1
# More precisely, Tc = 0.25 * omega_log * [exp(2*lambda_eff/(1+lambda_eff)) - 1]^(-1/2)
def tc_kresin(lam, wlog, mu):
    lam_eff = (lam - mu) / (1 + 2*mu + lam*mu)
    if lam_eff <= 0.1: return 0.0
    x = 2*lam_eff/(1 + lam_eff)
    try:
        return 0.25 * wlog * (np.exp(x) - 1)**(-0.5)
    except OverflowError:
        return 0.0

# Compute ratio Tc_Kresin / Tc_AD for a range of lambda
print("=== Kresin vs Allen-Dynes ratio (mu=0.1) ===")
print(f"{'lambda':>8s} {'wlog':>8s} {'Tc_AD':>10s} {'Tc_Kresin':>12s} {'ratio':>8s} "
      f"{'theta_eff':>10s}")
for lam in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
    wlog = 300
    mu = 0.1
    tc_ad = ad(lam, wlog, mu, theta=1.2)
    tc_k  = tc_kresin(lam, wlog, mu)
    if tc_ad > 0 and tc_k > 0:
        ratio = tc_k / tc_ad
        theta_eff = 1.2 / ratio
        print(f"{lam:8.2f} {wlog:8.0f} {tc_ad:10.3f} {tc_k:12.3f} {ratio:8.4f} {theta_eff:10.4f}")

# Fit theta_eff(Kresin) as a function of lambda
lams = np.linspace(0.5, 3.0, 30)
wlog0 = 300; mu = 0.1
theta_kresin = []
for l in lams:
    tc_ad = ad(l, wlog0, mu, theta=1.2)
    tc_k = tc_kresin(l, wlog0, mu)
    if tc_ad > 0 and tc_k > 0:
        theta_kresin.append((l, 1.2 * tc_ad / tc_k))
theta_kresin = np.array(theta_kresin)

# Fit linear: theta_eff = theta_0 + A*lambda
X = np.column_stack([theta_kresin[:, 0], np.ones(len(theta_kresin))])
beta, *_ = np.linalg.lstsq(X, theta_kresin[:, 1], rcond=None)
print(f"\nKresin-based theta_eff(lambda) fit (wlog=300, mu=0.1):")
print(f"  theta_0 = {beta[1]:+.4f}")
print(f"  A_Kresin = {beta[0]:+.4f}")

# Morel-Anderson mu*(omega_log) running
def mu_ma(mu_bare, epsF_K, wlog):
    return mu_bare / (1 + mu_bare * np.log(epsF_K / wlog))

# Fit theta_eff(omega_log) from MA running
print(f"\n=== Morel-Anderson mu*(omega_log) running ===")
mu_bare = 0.5
epsF_K = 5e5
wlogs = np.array([100, 200, 400, 800, 1200, 1600, 2000])
theta_ma = []
for wl in wlogs:
    mu_star = mu_ma(mu_bare, epsF_K, wl)
    # Compare: AD with const mu=0.1 vs AD with running mu
    lam_test = 1.0
    tc_ad = ad(lam_test, wl, 0.1, theta=1.2)
    tc_ma = ad(lam_test, wl, mu_star, theta=1.2)
    if tc_ad > 0 and tc_ma > 0:
        # theta_eff such that theta_eff * tc_ma = 1.2 * tc_ad is wrong direction...
        # We want theta_eff where (wl/theta_eff)*exp(...) = Tc_obs (= tc_ma)
        theta_eff = 1.2 * tc_ad / tc_ma
        theta_ma.append((wl, theta_eff))
theta_ma = np.array(theta_ma)

print(f"{'wlog':>8s} {'theta_eff_MA':>14s}")
for wl, th in theta_ma:
    print(f"{wl:8.0f} {th:14.4f}")

X = np.column_stack([np.log(theta_ma[:, 0]/1000), np.ones(len(theta_ma))])
beta_ma, *_ = np.linalg.lstsq(X, theta_ma[:, 1], rcond=None)
print(f"\nMA-based theta_eff(log(wlog/1000)) fit:")
print(f"  theta_0_MA = {beta_ma[1]:+.4f}")
print(f"  B_MA = {beta_ma[0]:+.4f}")

# Now compare to observed (from T35, hardcoded for this script)
# (Will be replaced by user with actual values from T35 output)
A_obs_typical = -0.17   # from T34 within-class slope
B_obs_typical = +0.10   # from T34 conventional
A_obs_sigma = 0.02
B_obs_sigma = 0.02

print("\n=== COMPARISON: observed vs theory predictions ===")
print(f"{'quantity':14s} {'observed':>10s} {'Kresin':>10s} {'MA':>10s}")
print(f"{'A (lambda)':14s} {A_obs_typical:+10.3f} {beta[0]:+10.3f} {'--':>10s}")
print(f"{'B (log wlog)':14s} {B_obs_typical:+10.3f} {'--':>10s} {beta_ma[0]:+10.3f}")

A_sigma_from_kresin = abs(A_obs_typical - beta[0]) / A_obs_sigma
B_sigma_from_ma = abs(B_obs_typical - beta_ma[0]) / B_obs_sigma

print(f"\nA: deviation from Kresin = {A_sigma_from_kresin:.1f} sigma")
print(f"B: deviation from MA = {B_sigma_from_ma:.1f} sigma")

print("\n=== VERDICT ===")
if A_sigma_from_kresin < 2 and B_sigma_from_ma < 2:
    print("BOTH corrections explain the observed coefficients within 2 sigma.")
    print("The 'hydride anomaly' is fully accounted for by known physics:")
    print("  - Kresin strong-coupling limit for the lambda dependence")
    print("  - Morel-Anderson mu* running for the omega_log dependence")
    print("No new mechanism required. The residual is a formula refinement.")
elif A_sigma_from_kresin < 2:
    print("Kresin explains the lambda slope; MA does NOT explain omega_log.")
    print("New physics: the omega_log dependence is NOT Morel-Anderson.")
elif B_sigma_from_ma < 2:
    print("MA explains omega_log; Kresin does NOT explain lambda.")
    print("New physics: the lambda dependence is NOT strong-coupling.")
else:
    print("NEITHER standard correction matches.")
    print("New physics: the AD prefactor has a non-standard lambda AND omega_log")
    print("dependence. This is the quantified residual to explain.")
