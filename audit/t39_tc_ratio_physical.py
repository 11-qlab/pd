"""T39: Reformulate without theta. Test the ratio directly:
Tc_obs/Tc_AD = 1 + c*lambda^p (free p) -- what is p?
Then test standard strong-coupling formulas against the data."""
import csv, numpy as np
from scipy import optimize, stats

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def ad(l, w, m, theta=1.2, cexp=1.04):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-cexp*(1+l)/d, -50, 50))

def kresin(lam, wlog, mu):
    lam_eff = (lam - mu) / (1 + 2*mu + lam*mu)
    if lam_eff <= 0.1: return 0.0
    x = 2*lam_eff/(1 + lam_eff)
    try:
        return 0.25 * wlog * (np.exp(min(x, 50)) - 1)**(-0.5)
    except OverflowError:
        return 0.0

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
    return [d for d in out if d["cls"] != "anomalous"]

data = load()

# Ratio approach: Tc_obs / Tc_AD(1.2) -- fit 1 + c*lambda^p
def ratio_fit(subset, p_fixed=None):
    lam = np.array([d["lam"] for d in subset])
    tc  = np.array([d["tc"]  for d in subset])
    wl  = np.array([d["wl"]  for d in subset])
    mu  = np.array([d["mu"]  for d in subset])
    tc_ad = np.array([ad(l, w, m) for l, w, m in zip(lam, wl, mu)])
    mk = (tc_ad > 0) & (tc > 0)
    lam, tc_ad, tc = lam[mk], tc_ad[mk], tc[mk]
    ratio = tc / tc_ad
    if p_fixed is None:
        # Fit log(ratio-1) = log(c) + p*log(lambda)
        m2 = (ratio > 1.0) & (lam > 0.3)  # need ratio > 1 for log
        if m2.sum() < 20:
            return None, None, None
        s, i, r, pv, se_p = stats.linregress(np.log(lam[m2]), np.log(ratio[m2] - 1 + 1e-6))
        return s, pv, r
    else:
        # Fit c with p fixed: minimize (ratio - 1 - c*lambda^p)^2 weighted
        def loss(c):
            return float(np.sum((ratio - 1 - c*lam**p_fixed)**2))
        r = optimize.minimize_scalar(loss, bounds=(0.01, 1.0), method="bounded")
        c = r.x
        rss = r.fun
        return c, p_fixed, rss

print("=== Tc_obs/Tc_AD = 1 + c * lambda^p (free p via log-linear) ===")
s, p_eff, r2 = ratio_fit(data, p_fixed=None)
if s is not None:
    print(f"  log(ratio-1) slope vs log(lambda):")
    print(f"    p_eff = {s:+.4f}")
    print(f"    R²    = {r2**2:.3f}")
    print(f"  Interpretation:")
    if 0.8 < s < 1.2:
        print("    p ≈ 1: ratio grows LINEARLY in lambda")
    elif 1.3 < s < 1.7:
        print("    p ≈ 1.5: ratio grows as lambda^1.5")
    elif 1.7 < s < 2.3:
        print("    p ≈ 2: ratio grows as lambda²")
    elif s < 0.8:
        print("    p < 1: sub-linear in lambda")
    else:
        print(f"    p = {s:.2f}: higher-order lambda dependence")

print("\n=== Fixed-p fits for comparison ===")
print(f"{'p':>5s} {'c':>10s} {'RSS':>12s}")
for p in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    c, pv, rss = ratio_fit(data, p_fixed=p)
    print(f"{p:>5.1f} {c:>10.4f} {rss:>12.3f}")

print("\n=== Physics candidates for the correction factor ===")
# For each candidate, compute Tc = Tc_AD(1.2) * f(lam) and residual
candidates = {
    "AD baseline (f=1)":         lambda lam, wl, mu: 1.0,
    "AD + vertex f=1+0.5*lam":   lambda lam, wl, mu: 1.0 + 0.5*lam,
    "AD + f=(1+lam)^0.3":        lambda lam, wl, mu: (1+lam)**0.3,
    "AD + f=exp(0.1*lam)":       lambda lam, wl, mu: np.exp(0.1*lam),
    "AD + f=1/(1-0.15*lam)":     lambda lam, wl, mu: 1.0/(1 - 0.15*lam) if lam < 6 else 1e10,
    "Kresin asymptotic":         lambda lam, wl, mu: kresin(lam, wl, mu) / max(ad(lam, wl, mu), 1e-10),
    "AD + f=1+0.15*lam^1.5":     lambda lam, wl, mu: 1.0 + 0.15*lam**1.5,
    "AD + f=1+0.08*lam^2":       lambda lam, wl, mu: 1.0 + 0.08*lam**2,
}

print(f"\n{'candidate':30s} {'n_ok':>5s} {'RMSE_log':>10s} {'median_ratio':>14s}")
def score_candidate(data, f):
    errs = []
    ratios = []
    for d in data:
        tc_ad = ad(d["lam"], d["wl"], d["mu"])
        if tc_ad <= 0: continue
        fac = f(d["lam"], d["wl"], d["mu"])
        if not np.isfinite(fac) or fac <= 0: continue
        tc_pred = tc_ad * fac
        if tc_pred > 0 and d["tc"] > 0:
            errs.append(np.log(d["tc"]) - np.log(tc_pred))
            ratios.append(d["tc"] / tc_pred)
    if not errs: return 0, float("nan"), float("nan")
    return len(errs), float(np.sqrt(np.mean(np.array(errs)**2))), float(np.median(ratios))

for name, f in candidates.items():
    n, rmse, med = score_candidate(data, f)
    print(f"{name:30s} {n:>5d} {rmse:>10.4f} {med:>14.4f}")

print("\n=== Which candidate has the lowest RMSE? ===")
scores = {name: score_candidate(data, f) for name, f in candidates.items()}
best = min(scores, key=lambda k: scores[k][1] if np.isfinite(scores[k][1]) else 1e10)
print(f"  Best: {best}  (RMSE={scores[best][1]:.4f})")
baseline = scores["AD baseline (f=1)"][1]
print(f"  Baseline: {baseline:.4f}")
print(f"  Improvement: {100*(baseline-scores[best][1])/baseline:+.2f}%")

# Significance: delta-chi² test
n = scores[best][0]
delta = n * (baseline**2 - scores[best][1]**2)
print(f"  delta-chi² = {delta:.1f}, dof≈{n} -> highly significant if > 3.84")
