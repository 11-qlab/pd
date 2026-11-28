"""T14: Formal model selection across competing functional forms.
Adjudicates: does the data prefer a NEGATIVE lambda^4 term (polaron
saturation) or a POSITIVE lambda^4 term (monotone acceleration)?"""
import csv, numpy as np
from scipy import optimize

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
lam, tc, tc_ad = lam[mask], tc[mask], tc_ad[mask]
ratio = tc / tc_ad

def fit_model(model_fn, p0):
    try:
        popt, _ = optimize.curve_fit(model_fn, lam, ratio, p0=p0, maxfev=20000)
        pred = model_fn(lam, *popt)
        rss = float(np.sum((ratio - pred)**2))
        n = len(lam)
        k = len(popt)
        aic = 2*k + n*np.log(rss/n)
        bic = k*np.log(n) + n*np.log(rss/n)
        return dict(popt=popt, rss=rss, aic=aic, bic=bic, k=k, n=n)
    except Exception:
        return None

models = {
    "M0  1+c*lam^2":          (lambda l, c:       1 + c*l**2,           [0.02]),
    "M1  1+c*lam^3":          (lambda l, c:       1 + c*l**3,           [0.005]),
    "M2  1+c*lam^4":          (lambda l, c:       1 + c*l**4,           [0.001]),
    "M3  1+c*lam^5":          (lambda l, c:       1 + c*l**5,           [0.0001]),
    "M4  1+c*lam^2-d*lam^4":  (lambda l, c, d:    1 + c*l**2 - d*l**4,  [0.05, 0.002]),
    "M5  1+c*lam^2+d*lam^4":  (lambda l, c, d:    1 + c*l**2 + d*l**4,  [0.02, 0.001]),
    "M6  1+c*lam^2+d*lam^5":  (lambda l, c, d:    1 + c*l**2 + d*l**5,  [0.02, 0.0005]),
    "M7  exp(c*lam^2)":       (lambda l, c:       np.exp(c*l**2),       [0.01]),
}
print(f"{'model':24s} {'k':>3s} {'RSS':>10s} {'AIC':>10s} {'BIC':>10s} {'dAIC':>9s}")
results = {}
for name, (fn, p0) in models.items():
    res = fit_model(fn, p0)
    if res: results[name] = res

best_aic = min(r["aic"] for r in results.values())
for name, r in results.items():
    print(f"{name:24s} {r['k']:3d} {r['rss']:10.4f} {r['aic']:10.3f} {r['bic']:10.3f} {r['aic']-best_aic:+9.3f}")

print("\nBest AIC:", min(results, key=lambda k: results[k]["aic"]))
print("Best BIC:", min(results, key=lambda k: results[k]["bic"]))

# Decisive pairwise test
if "M4  1+c*lam^2-d*lam^4" in results and "M5  1+c*lam^2+d*lam^4" in results:
    r4 = results["M4  1+c*lam^2-d*lam^4"]
    r5 = results["M5  1+c*lam^2+d*lam^4"]
    print(f"\n  M4 (saturation, -d*lam^4): c={r4['popt'][0]:+.4f}, d={r4['popt'][1]:+.5f}, AIC={r4['aic']:.2f}")
    print(f"  M5 (monotone,  +d*lam^4):  c={r5['popt'][0]:+.4f}, d={r5['popt'][1]:+.5f}, AIC={r5['aic']:.2f}")
    if r4["aic"] < r5["aic"]:
        print("  VERDICT: Negative lam^4 preferred → SATURATION / polaron-crossover signature.")
    else:
        print("  VERDICT: Positive lam^4 preferred → MONOTONE acceleration. No turnover.")
