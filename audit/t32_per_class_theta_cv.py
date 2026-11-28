"""T32: does per-class theta generalize better than global theta?
If yes, the two regimes are real, not a fit trick."""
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

def fit_theta(train, cexp=1.04):
    def loss(th):
        s = 0.0
        for d in train:
            pred = ad(d["lam"], d["wl"], d["mu"], th, cexp)
            if pred > 0: s += (np.log(d["tc"]) - np.log(pred))**2
        return s
    r = optimize.minimize_scalar(loss, bounds=(0.3, 4.0), method="bounded")
    return r.x

def fit_theta_per_class(train, cexp=1.04):
    out = {}
    for c in ["conventional", "hydride_like", "anomalous"]:
        sub = [d for d in train if d["cls"] == c]
        if len(sub) < 5:
            out[c] = 1.2
        else:
            out[c] = fit_theta(sub, cexp)
    return out

def predict(model, d, cexp=1.04):
    if isinstance(model, dict):
        th = model.get(d["cls"], 1.2)
    else:
        th = model
    return ad(d["lam"], d["wl"], d["mu"], th, cexp)

data = load()
sources = sorted(set(d["src"] for d in data))
print(f"CV across {len(sources)} sources, n={len(data)}\n")

models = {
    "baseline (theta=1.2)":   lambda tr: 1.2,
    "global theta":           lambda tr: fit_theta(tr),
    "per-class theta":        lambda tr: fit_theta_per_class(tr),
}
per_src = {m: [] for m in models}
for src in sources:
    tr = [d for d in data if d["src"] != src]
    te = [d for d in data if d["src"] == src]
    if len(te) < 3 or len(tr) < 50: continue
    for name, trainer in models.items():
        m = trainer(tr)
        errs = []
        for d in te:
            pred = predict(m, d)
            if pred > 0 and d["tc"] > 0:
                errs.append(np.log(d["tc"]) - np.log(pred))
        if errs:
            per_src[name].append(np.sqrt(np.mean(np.array(errs)**2)))

print(f"{'model':22s} {'median RMSE':>14s} {'vs baseline':>14s}")
base = np.median(per_src["baseline (theta=1.2)"])
for name in models:
    if not per_src[name]: continue
    med = np.median(per_src[name])
    print(f"{name:22s} {med:14.4f} {100*(base-med)/base:+13.2f}%")

# Report what per-class theta actually converged to
full_per_class = fit_theta_per_class(data)
print(f"\nPer-class theta on full data:")
for c, th in full_per_class.items():
    n = len([d for d in data if d["cls"] == c])
    print(f"  {c:14s}  n={n:3d}  theta = {th:.4f}")

# Test the prediction: two regimes are DISTINCT, not just "one theta"
# Compare per-class against per-class-SHUFFLED (label shuffled within data)
rng = np.random.default_rng(7)
shuffled = []
for d in data:
    dd = dict(d); dd["cls"] = rng.choice(["conventional", "hydride_like"])
    shuffled.append(dd)
shuf_theta = fit_theta_per_class(shuffled)
print(f"\nShuffled-label theta (control):")
for c, th in shuf_theta.items():
    print(f"  {c:14s}  theta = {th:.4f}")
print("If real-theta vs shuffled-theta differ by > 0.1, class is the right predictor.")
