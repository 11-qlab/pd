"""T31: Falsifier for any surviving correction. Train on N-1 sources, predict the
held-out source's Tc. If the correction is real, the prediction improves over
baseline AD. If not, the correction is overfitting."""
import csv, numpy as np
from scipy import optimize

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def ad(l, w, m, theta=1.2, alpha=1.0, cexp=1.04):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta)**alpha * np.exp(np.clip(-cexp*(1+l)/d, -50, 50))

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

def fit_params(train, free):
    def loss(params):
        th, al, ce = 1.2, 1.0, 1.04
        i = 0
        if "theta" in free: th = params[i]; i += 1
        if "alpha" in free: al = params[i]; i += 1
        if "cexp"  in free: ce = params[i]; i += 1
        rss = 0.0
        for d in train:
            pred = ad(d["lam"], d["wl"], d["mu"], th, al, ce)
            if pred > 0:
                rss += (np.log(d["tc"]) - np.log(pred))**2
            else:
                rss += 1e6
        return rss
    p0 = []
    if "theta" in free: p0.append(1.2)
    if "alpha" in free: p0.append(1.0)
    if "cexp"  in free: p0.append(1.04)
    if not p0: return dict(theta=1.2, alpha=1.0, cexp=1.04)
    r = optimize.minimize(loss, p0, method="Nelder-Mead",
                          options=dict(xatol=1e-6, fatol=1e-8, maxiter=5000))
    out = dict(theta=1.2, alpha=1.0, cexp=1.04)
    i = 0
    if "theta" in free: out["theta"] = r.x[i]; i += 1
    if "alpha" in free: out["alpha"] = r.x[i]; i += 1
    if "cexp"  in free: out["cexp"]  = r.x[i]; i += 1
    return out

data = load()
sources = sorted(set(d["src"] for d in data))
models = {
    "baseline":     [],
    "theta free":   ["theta"],
    "cexp free":    ["cexp"],
    "theta+cexp":   ["theta", "cexp"],
    "all three":    ["theta", "alpha", "cexp"],
}

print(f"Held-out source CV. n_total={len(data)}, sources={len(sources)}")
print(f"{'model':14s} {'median_logRMSE':>16s} {'improvement_over_baseline':>28s}")
results = {name: [] for name in models}
for src in sources:
    train = [d for d in data if d["src"] != src]
    test  = [d for d in data if d["src"] == src]
    if len(test) < 3 or len(train) < 50: continue
    for name, free in models.items():
        p = fit_params(train, free)
        errs = []
        for d in test:
            pred = ad(d["lam"], d["wl"], d["mu"],
                     p["theta"], p["alpha"], p["cexp"])
            if pred > 0 and d["tc"] > 0:
                errs.append(np.log(d["tc"]) - np.log(pred))
        if errs:
            results[name].append(np.sqrt(np.mean(np.array(errs)**2)))

print(f"\nPer-model median log-RMSE on held-out sources:")
base = np.median(results["baseline"]) if results["baseline"] else None
print(f"{'model':14s} {'median_logRMSE':>16s}")
for name in models:
    arr = np.array(results[name])
    if len(arr) == 0: continue
    med = np.median(arr)
    impr = f"{100*(base-med)/base:+.2f}%" if base else ""
    print(f"{name:14s} {med:16.4f} {impr:>28s}")

print("\n=== DECISION ===")
print("If any formula modification improves held-out log-RMSE by >5%:")
print("  -> The modification is real, not overfitting. Publish as AD refinement.")
print("If all modifications give <= 2% improvement:")
print("  -> The 'correction' does not generalize. The residual is fitting noise.")
print("If baseline RMSE is itself > 0.3 (30% Tc error):")
print("  -> AD is fundamentally wrong for this dataset. Need a new framework,")
print("     not a parameter tweak. THIS would be the actual new physics claim.")
print()
print("Baseline log-RMSE interpretation:")
print("  < 0.1  : AD accurate to <10%")
print("  0.1-0.2: AD acceptable")
print("  0.2-0.3: AD marginal")
print("  > 0.3  : AD FAILS for this dataset")
