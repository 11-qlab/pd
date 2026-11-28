"""T38: Fixed T35. What is the exact lambda-dependence of theta_eff?
Test theta_eff = theta_0 + A*lambda^p for p in {0.5, 1, 1.5, 2, 3}.
Compare AIC + held-out CV."""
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
    # Exclude anomalous: all 15 rows from flagged source
    return [d for d in out if d["cls"] != "anomalous"]

def theta_fn_pow(lam, p_coef):
    """theta_eff = theta_0 + A * lambda^p"""
    th0, A, p = p_coef
    return th0 + A * lam**p

def fit_pow(train, p_fixed=None):
    if p_fixed is not None:
        def loss(x):
            th0, A = x
            s = 0.0
            for d in train:
                th = th0 + A * d["lam"]**p_fixed
                if th <= 0.1: return 1e10
                pred = ad(d["lam"], d["wl"], d["mu"], th)
                if pred > 0:
                    s += (np.log(d["tc"]) - np.log(pred))**2
                else:
                    s += 1e6
            return s
        r = optimize.minimize(loss, [1.3, -0.15], method="Nelder-Mead",
                              options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
        return np.r_[r.x, p_fixed], r.fun
    def loss(x):
        s = 0.0
        for d in train:
            th = theta_fn_pow(d["lam"], x)
            if th <= 0.1: return 1e10
            pred = ad(d["lam"], d["wl"], d["mu"], th)
            if pred > 0:
                s += (np.log(d["tc"]) - np.log(pred))**2
            else:
                s += 1e6
        return s
    r = optimize.minimize(loss, [1.3, -0.15, 1.0], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=30000))
    return r.x, r.fun

def rmse(subset, p_coef):
    errs = []
    for d in subset:
        th = theta_fn_pow(d["lam"], p_coef)
        if th <= 0.1: continue
        pred = ad(d["lam"], d["wl"], d["mu"], th)
        if pred > 0 and d["tc"] > 0:
            errs.append(np.log(d["tc"]) - np.log(pred))
    return float(np.sqrt(np.mean(np.array(errs)**2))) if errs else float("nan")

data = load()
sources = sorted(set(d["src"] for d in data))
print(f"Clean data: n={len(data)}, sources={len(sources)}\n")

print("=== Full-data fit: theta_eff = theta_0 + A * lambda^p ===")
print(f"{'p':>5s} {'theta_0':>10s} {'A':>10s} {'RSS':>10s} {'AIC':>10s} {'dAIC':>8s}")
results = {}
for p in [0.5, 1.0, 1.5, 2.0, 3.0, "free"]:
    if p == "free":
        x, rss = fit_pow(data, p_fixed=None)
        p_eff = x[2]
        name = f"free(p={p_eff:.2f})"
        k = 3
    else:
        x, rss = fit_pow(data, p_fixed=p)
        p_eff = p
        name = f"{p:.1f}"
        k = 2
    aic = 2*k + len(data)*np.log(rss/len(data))
    results[name] = (x, rss, aic, p_eff, k)
    print(f"{name:>10s} {x[0]:>10.4f} {x[1]:>10.4f} {rss:>10.3f} {aic:>10.2f}")

best_aic = min(v[2] for v in results.values())
print("\nWith dAIC ranking:")
for name, (x, rss, aic, p_eff, k) in sorted(results.items(), key=lambda kv: kv[1][2]):
    print(f"  {name:20s}  dAIC = {aic-best_aic:+8.3f}")

print("\n=== Held-out source CV ===")
print(f"{'p':>10s} {'const-CV':>10s} {'pow-CV':>10s} {'improvement':>12s}")
# Constant baseline
per_src_const = []
for src in sources:
    tr = [d for d in data if d["src"] != src]
    te = [d for d in data if d["src"] == src]
    if len(te) < 3 or len(tr) < 50: continue
    r_const = rmse(te, [1.2, 0.0, 1.0])
    per_src_const.append(r_const)
med_const = float(np.median(per_src_const))

for p in [0.5, 1.0, 1.5, 2.0, 3.0, "free"]:
    per_src = []
    for src in sources:
        tr = [d for d in data if d["src"] != src]
        te = [d for d in data if d["src"] == src]
        if len(te) < 3 or len(tr) < 50: continue
        p_fixed = None if p == "free" else p
        x, _ = fit_pow(tr, p_fixed=p_fixed)
        r = rmse(te, x)
        if np.isfinite(r): per_src.append(r)
    if per_src:
        med = float(np.median(per_src))
        print(f"{str(p):>10s} {med_const:>10.4f} {med:>10.4f} {100*(med_const-med)/med_const:>+11.2f}%")

print("\n=== DECISION ===")
best_p_name = min(results, key=lambda k: results[k][2])
best_p_eff = results[best_p_name][3]
print(f"Best power: p_eff = {best_p_eff:.2f}")
if abs(best_p_eff - 1.0) < 0.2:
    print("  -> LAMBDA-LINEAR correction preferred. theta_eff = theta_0 - A*lambda")
    print("  Physical: prefactor decreases linearly with coupling strength.")
elif abs(best_p_eff - 2.0) < 0.3:
    print("  -> LAMBDA-QUADRATIC preferred. theta_eff = theta_0 - A*lambda^2")
elif abs(best_p_eff - 0.5) < 0.2:
    print("  -> SQRT-LAMBDA preferred. theta_eff = theta_0 - A*sqrt(lambda)")
    print("  Physical: Kramers-Kronig-style renormalization.")
else:
    print(f"  -> p = {best_p_eff:.2f} does not match standard exponents.")
    print("  This is a genuinely new lambda-dependence.")
