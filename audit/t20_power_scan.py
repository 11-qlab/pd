"""T20: T7 only tested p=4,5,6. Vertex correction is p=1 (Delta_lambda ~ lambda).
Fill the gap p=0..7. Direct least-squares fit per p, per class."""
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

def classify_physics(tc, wlog):
    if tc > 50 and wlog > 500:  return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def dl_for(rs):
    lam = np.array([float(r["lambda"]) for r in rs])
    wl  = np.array([float(r["omega_log"]) for r in rs])
    mu  = np.array([float(r["mu_star"]) for r in rs])
    tc  = np.array([float(r["Tc_K"]) for r in rs])
    tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wl,mu)])
    mk = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
    if mk.sum() < 5: return None, None, None
    lam, wl, mu, tc, tc_ad = lam[mk], wl[mk], mu[mk], tc[mk], tc_ad[mk]
    le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wl,mu,tc)])
    dl = le - lam
    mk2 = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
    return lam[mk2], dl[mk2], wl[mk2]

rows = list(csv.DictReader(open("audit/experimental.csv")))
buckets = {}
for r in rows:
    c = classify_physics(float(r["Tc_K"]), float(r["omega_log"]))
    buckets.setdefault(c, []).append(r)

print("Class sizes:", {k: len(v) for k, v in buckets.items()})

print(f"\n{'class':14s} {'p':>3s} {'c_p':>11s} {'R^2':>7s} {'RSS':>10s}")
best_per_class = {}
for c_name, rs in sorted(buckets.items()):
    lam, dl, wl = dl_for(rs)
    if lam is None: continue
    if len(lam) < 8:
        print(f"{c_name:14s}  -- insufficient filtered rows (n={len(lam)}) --")
        continue
    ss_tot = float(np.sum((dl - dl.mean())**2))
    best = None
    for p in range(0, 8):
        xp = lam**p
        denom = float(np.sum(xp**2))
        if denom < 1e-12: continue
        c = float(np.sum(dl * xp) / denom)
        rss = float(np.sum((dl - c * xp)**2))
        r2 = 1.0 - rss / ss_tot
        print(f"{c_name:14s} {p:3d} {c:+11.5f} {r2:7.3f} {rss:10.4f}")
        if best is None or rss < best[1]: best = (p, rss, r2, c)
    print(f"{c_name:14s}  BEST: p={best[0]}, R^2={best[2]:.3f}")
    best_per_class[c_name] = best
    print()

print("=== DECISION ===")
for c, (p, rss, r2, cc) in best_per_class.items():
    if p <= 1:
        print(f"{c:14s} best p={p}  -> FIRST-ORDER (vertex-like) signature SUPPORTED")
    elif p == 2:
        print(f"{c:14s} best p={p}  -> lambda^2 dominant, no higher-order signature")
    elif p >= 3:
        print(f"{c:14s} best p={p}  -> higher-power effective scaling (unusual)")
