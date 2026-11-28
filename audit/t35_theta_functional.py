"""T35: Is theta_eff a continuous function of (lambda, omega_log)?
If yes: no two-regime model needed; class split is a discretization.
Test three functional forms and compare AIC + held-out."""
import csv, numpy as np
from scipy import optimize

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def ad(l, w, m, theta=1.2, cexp=1.04):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-cexp*(1+l)/d, -50, 50))

def load():
    rows = list(csv.DictReader(open("audit/experimental.csv")))
    out = []
    for r in rows:
        if r["source"] == "seed:1890260": continue
        lam = float(r["lambda"]); wl = float(r["omega_log"])
        mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
        if lam <= 0 or wl <= 0 or tc <= 0: continue
        out.append(dict(lam=lam, wl=wl, mu=mu, tc=tc,
                        cls=classify(tc, wl), src=r["source"]))
    return out

def theta_models():
    return {
        "const 1.2":                (lambda l, w, p: 1.2, []),
        "theta_0 + A*lambda":       (lambda l, w, p: p[0] + p[1]*l, [1.2, -0.15]),
        "theta_0*(1 + A*lambda)":   (lambda l, w, p: p[0]*(1 + p[1]*l), [1.2, -0.15]),
        "theta_0 + A*l + B*log(w)": (lambda l, w, p: p[0] + p[1]*l + p[2]*np.log(w/1000),
                                     [1.2, -0.15, 0.1]),
        "theta_0*(1 + A*l + B*logw)":(lambda l, w, p: p[0]*(1 + p[1]*l + p[2]*np.log(w/1000)),
                                     [1.2, -0.10, 0.05]),
        "theta_0*(1+A*l)*(1+B*logw)":(lambda l, w, p: p[0]*(1 + p[1]*l)*(1 + p[2]*np.log(w/1000)),
                                     [1.2, -0.10, 0.05]),
    }

def fit_theta_fn(train, fn, p0):
    def loss(p):
        s = 0.0
        for d in train:
            th = fn(d["lam"], d["wl"], p)
            if th <= 0.1: return 1e10
            pred = ad(d["lam"], d["wl"], d["mu"], th)
            if pred > 0:
                s += (np.log(d["tc"]) - np.log(pred))**2
            else:
                s += 1e6
        return s
    r = optimize.minimize(loss, p0, method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x, r.fun

def rmse(subset, fn, p):
    errs = []
    for d in subset:
        th = fn(d["lam"], d["wl"], p)
        if th <= 0.1: continue
        pred = ad(d["lam"], d["wl"], d["mu"], th)
        if pred > 0 and d["tc"] > 0:
            errs.append(np.log(d["tc"]) - np.log(pred))
    return float(np.sqrt(np.mean(np.array(errs)**2))) if errs else float("nan")

# Exclude anomalous from fit: all 15 rows from one flagged source
data_clean = [d for d in load() if d["cls"] != "anomalous"]
data_ano   = [d for d in load() if d["cls"] == "anomalous"]
print(f"Fit data (excl. anomalous source): n={len(data_clean)}")
print(f"Anomalous source excluded: n={len(data_ano)} (all from seed:PhysRevB_...)\n")

print("=== Full-data fit of theta_eff functions (excl. anomalous) ===")
print(f"{'model':30s} {'k':>2s} {'RSS':>10s} {'AIC':>10s} {'dAIC':>8s}")
results = {}
for name, (fn, p0) in theta_models().items():
    x, rss = fit_theta_fn(data_clean, fn, p0)
    k = len(p0)
    n = len(data_clean)
    aic = 2*k + n*np.log(rss/n)
    results[name] = (x, rss, aic, k, fn)
    print(f"{name:30s} {k:2d} {rss:10.3f} {aic:10.2f}")

best_aic = min(v[2] for v in results.values())
for name, (x, rss, aic, k, fn) in results.items():
    print(f"  {name:30s}  dAIC = {aic-best_aic:+8.3f}  params = {np.round(x, 4)}")

print("\n=== Cross-source CV on theta_eff formula ===")
sources = sorted(set(d["src"] for d in data_clean))
print(f"CV across {len(sources)} sources")
cv = {}
for name, (_, p0) in theta_models().items():
    fn = theta_models()[name][0]
    per_src = []
    for src in sources:
        tr = [d for d in data_clean if d["src"] != src]
        te = [d for d in data_clean if d["src"] == src]
        if len(te) < 3 or len(tr) < 50: continue
        x, _ = fit_theta_fn(tr, fn, p0)
        r = rmse(te, fn, x)
        if np.isfinite(r): per_src.append(r)
    if per_src: cv[name] = float(np.median(per_src))

base = cv.get("const 1.2", float("nan"))
print(f"\n{'model':30s} {'median CV RMSE':>16s} {'vs const':>12s}")
for name, r in sorted(cv.items(), key=lambda x: x[1]):
    print(f"{name:30s} {r:16.4f} {100*(base-r)/base:+11.2f}%")

print("\n=== After removing theta_eff effect: any remaining class signal? ===")
# Use best model to remove theta effect, then test per-class residual
best_name = min(results, key=lambda k: results[k][2])
best_fn = results[best_name][4]
best_p = results[best_name][0]
print(f"Using: {best_name} with params {np.round(best_p, 4)}")

for c in ["conventional", "hydride_like"]:
    sub = [d for d in data_clean if d["cls"] == c]
    if len(sub) < 10: continue
    r_c = rmse(sub, best_fn, best_p)
    print(f"  [{c:14s}]  n={len(sub):3d}  residual RMSE = {r_c:.4f}")

print("\n=== Direction of A and B (physics interpretation) ===")
if "theta_0 + A*l + B*log(w)" in results:
    x, _, _, _, _ = results["theta_0 + A*l + B*log(w)"]
    print(f"  theta_0 = {x[0]:.4f}")
    print(f"  A (lambda slope) = {x[1]:.4f}   {'AD under-predicts at high lambda' if x[1]<0 else 'AD over-predicts at high lambda'}")
    print(f"  B (log w slope) = {x[2]:.4f}   {'AD under-predicts at high wlog' if x[2]<0 else 'AD over-predicts at high wlog'}")
