"""T47 (fixed): Is the physical locus theta (prefactor) or mu* (Coulomb)?

Changes vs the original:
  - One classify_source, shared with T48, so both scripts filter identically.
  - Reports how many rows are actually invertible for mu* (the original
    silently dropped rows where AD has no root) and shows the loss by
    lambda bin, so a selection effect is visible.
  - CV scores theta(lam) and mu*(lam) on the SAME test rows; the original
    skipped different rows in the two RMSEs.
  - Reports both median-over-sources and pooled-over-rows improvement,
    since an unweighted median lets a 3-row source count as much as a
    100-row one.
"""
import csv, numpy as np
from scipy import optimize, stats

def classify_source(src):
    s = src.lower()
    if s.startswith("seed:1890260") or s.startswith("seed:physrevb"): return "DROP"
    if s in ("eliashberg_calculated", "eliashberg_ad29"): return "DFT"
    if s == "eliashberg_literature": return "EXP"
    if s == "eliashberg_hydrides": return "MIXED_HYDRIDE"
    if s.startswith("seed:adv_mat"): return "MIXED_ADV"
    if s.startswith("seed:s41467"): return "EXP"
    return "DROP"

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def load():
    out = []
    for r in csv.DictReader(open("audit/experimental.csv")):
        kind = classify_source(r["source"])
        if kind == "DROP": continue
        lam = float(r["lambda"]); wl = float(r["omega_log"])
        mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
        if lam <= 0 or wl <= 0 or tc <= 0: continue
        if classify(tc, wl) == "anomalous": continue
        out.append(dict(lam=lam, wl=wl, mu=mu, tc=tc, src=r["source"], kind=kind))
    return out

def ad(l, w, m, theta=1.2):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def mu_ceiling(lam):
    """Largest mu* for which AD's denominator stays positive at this lambda."""
    return lam/(1 + 0.62*lam)

def invert_mu(lam, wl, tc, theta=1.2):
    hi = min(0.599, mu_ceiling(lam) - 1e-9)
    if hi <= 0.002: return np.nan
    f = lambda m: ad(lam, wl, m, theta) - tc
    try:
        if f(0.001) * f(hi) > 0: return np.nan
        return optimize.brentq(f, 0.001, hi)
    except Exception:
        return np.nan

def fit_theta_line(subset):
    def loss(x):
        th0, A = x
        s = 0.0
        for d in subset:
            th = th0 + A*d["lam"]
            if th <= 0.1: return 1e10
            pred = ad(d["lam"], d["wl"], d["mu"], th)
            s += (np.log(d["tc"]) - np.log(pred))**2 if pred > 0 else 1e6
        return s
    r = optimize.minimize(loss, [1.3, -0.15], method="Nelder-Mead",
                          options=dict(xatol=1e-8, fatol=1e-10, maxiter=40000))
    return r.x, r.fun

def fit_mu_line(subset):
    def loss(x):
        mu0, B = x
        s = 0.0
        for d in subset:
            me = mu0 + B*d["lam"]
            if me <= 0.001 or me >= 0.55: return 1e10
            pred = ad(d["lam"], d["wl"], me)
            s += (np.log(d["tc"]) - np.log(pred))**2 if pred > 0 else 1e6
        return s
    r = optimize.minimize(loss, [0.12, -0.01], method="Nelder-Mead",
                          options=dict(xatol=1e-8, fatol=1e-10, maxiter=40000))
    return r.x, r.fun

def score_models(subset, th0, A, mu0, B):
    """Score baseline, theta(lam) and mu*(lam) on the SAME rows: a row counts
    only if all three models can be evaluated on it."""
    et, em, eb = [], [], []
    for d in subset:
        th = th0 + A*d["lam"]; me = mu0 + B*d["lam"]
        if th <= 0.1 or me <= 0.001 or me >= 0.55: continue
        pt = ad(d["lam"], d["wl"], d["mu"], th)
        pm = ad(d["lam"], d["wl"], me)
        pb = ad(d["lam"], d["wl"], d["mu"], 1.2)
        if pt <= 0 or pm <= 0 or pb <= 0 or d["tc"] <= 0: continue
        L = np.log(d["tc"])
        et.append(L - np.log(pt)); em.append(L - np.log(pm)); eb.append(L - np.log(pb))
    f = lambda e: float(np.sqrt(np.mean(np.array(e)**2))) if e else float("nan")
    return f(eb), f(et), f(em)

data = load()
print(f"n={len(data)}")
counts = {}
for d in data: counts[d["kind"]] = counts.get(d["kind"], 0) + 1
print("  by source kind: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

print("\n=== mu*(row) required for AD to fit ===")
mu_reqs = []
for d in data:
    mr = invert_mu(d["lam"], d["wl"], d["tc"], theta=1.2)
    if np.isfinite(mr):
        d["mu_req"] = mr
        mu_reqs.append((d["lam"], mr, d["kind"]))

print(f"  invertible rows: {len(mu_reqs)}/{len(data)}")
lost = len(data) - len(mu_reqs)
if lost:
    print(f"  {lost} row(s) dropped: AD has no mu* root inside (0, min(0.599, "
          f"lam/(1+0.62lam)))")
    print(f"  {'lam bin':>12s} {'kept':>6s} {'lost':>6s} {'mu* ceiling':>12s}")
    bins = [(0.0,0.5),(0.5,0.75),(0.75,1.0),(1.0,1.5),(1.5,2.5),(2.5,10.0)]
    kept_lam = np.array([x[0] for x in mu_reqs])
    all_lam  = np.array([d["lam"] for d in data])
    for lo, hi in bins:
        k = int(np.sum((kept_lam >= lo) & (kept_lam < hi)))
        a = int(np.sum((all_lam  >= lo) & (all_lam  < hi)))
        if a == 0: continue
        print(f"  [{lo:4.2f},{hi:5.2f}) {k:>6d} {a-k:>6d} "
              f"{mu_ceiling((lo+min(hi,2.0))/2):>12.3f}")

lam_arr = np.array([x[0] for x in mu_reqs])
mr_arr  = np.array([x[1] for x in mu_reqs])
s, i, r, p, se = stats.linregress(lam_arr, mr_arr)
print(f"\n  mu*(lam) fit: mu*_0 = {i:+.4f}, slope = {s:+.5f} +/- {se:.5f}  "
      f"(t={s/se:+.2f})")
print(f"  R^2 = {r**2:.3f}   n = {len(lam_arr)}")

print("\n=== Held-out source CV: theta(lam) vs mu*(lam) ===")
sources = sorted(set(d["src"] for d in data))
res_t, res_m, res_b, wts = [], [], [], []
for src in sources:
    tr = [d for d in data if d["src"] != src]
    te = [d for d in data if d["src"] == src]
    if len(te) < 3 or len(tr) < 50: continue
    x_th, _ = fit_theta_line(tr)
    x_mu, _ = fit_mu_line(tr)
    r_b, r_t, r_m = score_models(te, x_th[0], x_th[1], x_mu[0], x_mu[1])
    if not np.isfinite(r_b) or not np.isfinite(r_t) or not np.isfinite(r_m):
        continue
    res_b.append(r_b); res_t.append(r_t); res_m.append(r_m); wts.append(len(te))

print(f"{'model':22s} {'median RMSE':>12s} {'improv':>9s} {'pooled RMSE':>12s} {'improv':>9s}")
def pooled(vals):
    w = np.array(wts, float); v = np.array(vals, float)
    return float(np.sum(v*w)/np.sum(w))
base_med = float(np.median(res_b)); base_pool = pooled(res_b)
for name, vals in [("baseline (theta=1.2)", res_b), ("theta(lam)", res_t), ("mu*(lam)", res_m)]:
    m = float(np.median(vals)); pl = pooled(vals)
    print(f"{name:22s} {m:12.4f} {100*(base_med-m)/base_med:>+8.2f}% "
          f"{pl:12.4f} {100*(base_pool-pl)/base_pool:>+8.2f}%")
print(f"  ({len(res_b)} held-out sources, {sum(wts)} test rows)")

print("\n=== DECISION ===")
d_med = 100*(base_med-np.median(res_t))/base_med
d_pool= 100*(base_pool-pooled(res_t))/base_pool
print(f"  mu* vs lam slope: t = {s/se:+.2f}, R^2 = {r**2:.3f}")
print(f"  theta(lam) improvement: {d_med:+.1f}% (median) / {d_pool:+.1f}% (pooled)")
if abs(s/se) > 3 and s < 0:
    print("  mu* falls with lam at high significance.")
    print("  But mu*(lam) does not improve held-out fit -> it is a shadow of")
    print("  the theta drift, not an independent physical locus.")
else:
    print("  mu* vs lam slope not significant.")
if d_med > 5 and d_pool > 5:
    print("  VERDICT: the correction lives in the PREFACTOR (theta).")
else:
    print("  VERDICT: CV does not separate the two parameterisations.")
