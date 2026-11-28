"""T16: For each class, fit a single mu* that best explains Tc.
Then check whether the within-class residual slope goes to zero.
If yes -> the class residual was a mu* calibration offset, not vertex physics.
If no  -> vertex physics is required to explain the class-dependent residual."""
import csv, numpy as np
from scipy import optimize, stats

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def classify(src):
    s = src.lower()
    for k in ["hydride","h3s","lah","yh","h2s","h2","ceh","thh","superhydride",
              "im3m","fmmm","p63","sulfur","phosphine","gpa","im-3m"]:
        if k in s: return "hydride"
    if "eliashberg" in s: return "eliashberg_calc"
    return "conventional"

rows = list(csv.DictReader(open("audit/experimental.csv")))
classes = {}
for r in rows:
    classes.setdefault(classify(r["source"]), []).append(r)

def fit_mu(rs):
    lam = np.array([float(r["lambda"]) for r in rs])
    w   = np.array([float(r["omega_log"]) for r in rs])
    tc  = np.array([float(r["Tc_K"]) for r in rs])
    def loss(mu):
        pred = np.array([ad(l, wi, mu) for l, wi in zip(lam, w)])
        mk = (pred > 0) & (tc > 0)
        if mk.sum() < 5: return 1e10
        return float(np.mean((np.log(pred[mk]) - np.log(tc[mk]))**2))
    opt = optimize.minimize_scalar(loss, bounds=(0.02, 0.5), method="bounded")
    return opt.x, lam, w, tc

def resid_slope(lam, tc, mu, w):
    pred = np.array([ad(l, wi, mu) for l, wi in zip(lam, w)])
    mk = (pred > 0) & (tc > 0)
    if mk.sum() < 5: return None
    ratio = tc[mk] / pred[mk]
    s, i, r, p, se = stats.linregress(lam[mk], ratio)
    return dict(n=int(mk.sum()), slope=s, se=se, r2=r**2,
                mean_ratio=float(ratio.mean()))

print(f"{'class':18s} {'n':>4s} {'mu*_refit':>10s} {'slope_@mu*_refit':>18s} {'r2':>7s} {'<ratio>':>10s}")
print(f"{'class (mu=0.10)':18s} {'n':>4s} {'':>10s} {'slope_@mu=0.10':>18s} {'r2':>7s} {'<ratio>':>10s}")
for c_name, rs in classes.items():
    mu_opt, lam, w, tc = fit_mu(rs)
    r_fit  = resid_slope(lam, tc, mu_opt, w)
    r_univ = resid_slope(lam, tc, 0.10,   w)
    if r_fit and r_univ:
        print(f"{c_name:18s} {r_fit['n']:4d} {mu_opt:>10.3f} "
              f"{r_fit['slope']:+9.4f}±{r_fit['se']:.4f} {r_fit['r2']:7.3f} "
              f"{r_fit['mean_ratio']:+10.4f}")
        print(f"{'  vs universal':18s} {r_univ['n']:4d} {'mu=0.10':>10s} "
              f"{r_univ['slope']:+9.4f}±{r_univ['se']:.4f} {r_univ['r2']:7.3f} "
              f"{r_univ['mean_ratio']:+10.4f}")

# Now test per-class mu* null: with per-class mu*, are all slopes ~0?
print("\n=== DECISION ===")
for c_name, rs in classes.items():
    mu_opt, lam, w, tc = fit_mu(rs)
    r = resid_slope(lam, tc, mu_opt, w)
    if r is None: continue
    verdict = ("mu* refit absorbs residual (CALIBRATION ARTIFACT)"
               if abs(r["slope"]) < 0.10 and r["r2"] < 0.10
               else "mu* refit FAILS to absorb residual (PHYSICS REQUIRED)")
    print(f"{c_name:18s} slope_after_mu*={r['slope']:+.4f}  {verdict}")
