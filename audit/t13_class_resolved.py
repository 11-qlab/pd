"""T13: If the correction comes from a nonadiabatic vertex, its amplitude
scales with omega_0/epsilon_F. Hydrides have much lower epsilon_F than
conventional metals. So hydride c2 should be MUCH larger at fixed lambda."""
import csv, numpy as np
from scipy import optimize, stats

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def invert(l, w, m, tc):
    if tc <= 0: return np.nan
    r = optimize.minimize_scalar(lambda le: (ad(le,w,m)-tc)**2,
                                  bounds=(0.05,20), method="bounded")
    return r.x if r.success else np.nan

def classify(src):
    s = src.lower()
    hydride_kw = ["hydride","h3s","lah","yh","h2s","h2","ceh","thh","superhydride",
                  "im3m","fmmm","p63","sulfur","phosphine","gpa","im-3m"]
    for k in hydride_kw:
        if k in s: return "hydride"
    if "eliashberg" in s: return "eliashberg_calc"
    return "conventional"

rows = list(csv.DictReader(open("audit/experimental.csv")))
for r in rows:
    r["_class"] = classify(r["source"])

def fit_subset(subset):
    if len(subset) < 8: return None
    lam = np.array([float(r["lambda"]) for r in subset])
    wlog = np.array([float(r["omega_log"]) for r in subset])
    mu = np.array([float(r["mu_star"]) for r in subset])
    tc = np.array([float(r["Tc_K"]) for r in subset])
    tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
    mask = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
    lam, wlog, mu, tc, tc_ad = lam[mask], wlog[mask], mu[mask], tc[mask], tc_ad[mask]
    if len(lam) < 8: return None
    ratio = tc / tc_ad
    s, ic, r, p, se = stats.linregress(lam, ratio)
    le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wlog,mu,tc)])
    dl = le - lam
    mk = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
    if mk.sum() < 5: return None
    c2 = np.sum(dl[mk] * lam[mk]**2) / np.sum(lam[mk]**4)
    return dict(n=len(lam), mean_lam=lam.mean(), slope=s, slope_se=se,
                r2=r**2, c2=c2, mean_wlog=wlog.mean())

print(f"{'class':18s} {'n':>4s} {'<lam>':>7s} {'<wlog>':>8s} {'slope':>9s} {'se':>8s} {'r2':>7s} {'c2':>9s}")
for c_name in ["conventional", "hydride", "eliashberg_calc"]:
    sub = [r for r in rows if r["_class"] == c_name]
    f = fit_subset(sub)
    if f:
        print(f"{c_name:18s} {f['n']:4d} {f['mean_lam']:7.3f} {f['mean_wlog']:8.1f} "
              f"{f['slope']:+9.4f} {f['slope_se']:8.4f} {f['r2']:7.3f} {f['c2']:+9.4f}")
    else:
        print(f"{c_name:18s} -- insufficient rows --")

conv = [r for r in rows if r["_class"] == "conventional"]
hyd  = [r for r in rows if r["_class"] == "hydride"]
rng = np.random.default_rng(7)

def boot_c2(subset, B=300):
    out = []
    for _ in range(B):
        idx = rng.integers(0, len(subset), len(subset))
        f = fit_subset([subset[i] for i in idx])
        if f: out.append(f["c2"])
    return np.array(out)

if len(conv) > 15 and len(hyd) > 15:
    bc = boot_c2(conv, 300)
    bh = boot_c2(hyd, 300)
    print(f"\nBootstrap c2 (300 resamples):")
    print(f"  conventional: median={np.median(bc):+.4f}  16-84%: [{np.percentile(bc,16):+.4f}, {np.percentile(bc,84):+.4f}]")
    print(f"  hydride:      median={np.median(bh):+.4f}  16-84%: [{np.percentile(bh,16):+.4f}, {np.percentile(bh,84):+.4f}]")
    if np.percentile(bh, 16) > np.percentile(bc, 84):
        print("  VERDICT: hydride c2 > conventional at >84% confidence.")
        print("  Vertex mechanism (scales as omega0/eps_F) is VIABLE.")
    elif np.percentile(bc, 16) > np.percentile(bh, 84):
        print("  VERDICT: conventional c2 > hydride. Vertex mechanism DISFAVORED.")
    else:
        print("  VERDICT: Distributions overlap. Cannot distinguish vertex vs. non-vertex at current n.")
