"""T24: Because T23 shows omega_log matters, the earlier lambda-power fits (T20)
were confounded. Residualize dl/lambda on log(omega_log), then rerun the
power scan. If the p=3 disappears after removing omega_log, the 'power law'
was really a hidden omega_log dependence."""
import csv, numpy as np
from scipy import optimize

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

rows = list(csv.DictReader(open("audit/experimental.csv")))
by_class = {}
for r in rows:
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
    c   = classify_physics(tc, wl)
    tc_ad = ad(lam, wl, mu)
    if tc_ad <= 0 or tc <= 0: continue
    le = invert(lam, wl, mu, tc)
    if not np.isfinite(le): continue
    dl = le - lam
    if abs(dl) > 5 or lam < 0.4 or lam > 4.5: continue
    by_class.setdefault(c, []).append(dict(lam=lam, wl=wl, dl=dl, y=dl/lam))

def fit_p(lam, y, p_range=range(0, 8)):
    ss_tot = float(np.sum((y - y.mean())**2))
    best = None
    print(f"    {'p':>2s} {'c':>10s} {'R^2':>7s} {'RSS':>10s}")
    for p in p_range:
        xp = lam**p
        c = float(np.sum(y * xp) / np.sum(xp**2))
        rss = float(np.sum((y - c*xp)**2))
        r2 = 1.0 - rss/ss_tot
        print(f"    {p:2d} {c:+10.4f} {r2:7.3f} {rss:10.4f}")
        if best is None or rss < best[1]: best = (p, rss, r2, c)
    print(f"    BEST p={best[0]}, R^2={best[2]:.3f}")
    return best

for c, items in sorted(by_class.items()):
    lam = np.array([it["lam"] for it in items])
    wl  = np.array([it["wl"]  for it in items])
    y   = np.array([it["y"]   for it in items])
    if len(lam) < 15: continue
    print(f"\n=== {c} (n={len(lam)}) ===")
    print("  BEFORE omega_log residualization:")
    fit_p(lam, y)
    # Residualize on log(wl)
    X = np.column_stack([np.log(wl), np.ones(len(wl))])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_res = y - X @ beta
    print(f"  AFTER removing log(wl) (b = {beta[0]:+.4f}):")
    fit_p(lam, y_res)
