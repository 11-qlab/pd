"""T12: Is the residual slope constant, increasing, or turning over?
Polaron-crossover predicts a NEGATIVE quadratic curvature at high lambda.
Pure higher-power power law predicts MONOTONE INCREASING slope."""
import csv, numpy as np
from scipy import optimize, stats

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

rows = list(csv.DictReader(open("audit/experimental.csv")))
lam = np.array([float(r["lambda"]) for r in rows])
wlog = np.array([float(r["omega_log"]) for r in rows])
mu = np.array([float(r["mu_star"]) for r in rows])
tc = np.array([float(r["Tc_K"]) for r in rows])

tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
mask = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
lam, wlog, mu, tc, tc_ad = lam[mask], wlog[mask], mu[mask], tc[mask], tc_ad[mask]

ratio = tc / tc_ad
resid = ratio - 1.0

# ---- Global quadratic fit resid = a + b*lam + c*lam^2
coef, cov = np.polyfit(lam, resid, 2, cov=True)
a, b, c = coef
sa, sb, sc = np.sqrt(np.diag(cov))
t_c = c / sc
print("=== Global quadratic fit resid = a + b*lam + c*lam^2 ===")
print(f"  a = {a:+.4f} ± {sa:.4f}")
print(f"  b = {b:+.4f} ± {sb:.4f}")
print(f"  c = {c:+.4f} ± {sc:.4f}   t_curv = {t_c:+.2f}")
if c < 0 and abs(t_c) > 2:
    print("  VERDICT: TURNOVER. Negative, significant curvature. Polaron/saturation supported.")
elif c > 0 and abs(t_c) > 2:
    print("  VERDICT: CONVEX MONOTONE. Pure higher-order power law favored.")
else:
    print("  VERDICT: Curvature not significant. Linear power-law tail sufficient.")

# ---- Quantile-bin local slopes
print("\n=== Quantile-bin local slopes of resid vs lam ===")
n_bins = 4
qs = np.quantile(lam, np.linspace(0, 1, n_bins+1))
print(f"{'bin':>3s} {'lam_lo':>7s} {'lam_hi':>7s} {'n':>4s} {'<lam>':>7s} {'<resid>':>9s} {'slope':>9s} {'se':>8s}")
bin_data = []
for i in range(n_bins):
    lo, hi = qs[i], qs[i+1]
    mk = (lam >= lo) & (lam <= hi) if i == n_bins-1 else (lam >= lo) & (lam < hi)
    if mk.sum() < 5: continue
    s, ic, r, p, se = stats.linregress(lam[mk], resid[mk])
    bin_data.append((lam[mk].mean(), s, se))
    print(f"{i:3d} {lo:7.3f} {hi:7.3f} {mk.sum():4d} {lam[mk].mean():7.3f} {resid[mk].mean():+9.4f} {s:+9.4f} {se:8.4f}")

if len(bin_data) >= 3:
    xs = np.array([x[0] for x in bin_data])
    ys = np.array([x[1] for x in bin_data])
    ws = 1.0 / np.maximum(np.array([x[2] for x in bin_data]), 1e-6)**2
    slope_of_slopes = np.sum(ws*(xs-xs.mean())*(ys-ys.mean())) / np.sum(ws*(xs-xs.mean())**2)
    print(f"\n  d(local_slope)/d(<lam>) = {slope_of_slopes:+.5f}")
    if slope_of_slopes < 0:
        print("  VERDICT: Local slope DECREASES. Turnover direction → polaron crossover.")
    else:
        print("  VERDICT: Local slope INCREASES. Accelerating power law → no turnover.")
