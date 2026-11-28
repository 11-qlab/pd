"""T49: audit checks on the surviving claim.

  1. Raw source labels, case-sensitive: settles the 30 vs 59 DFT count.
  2. Rows that NO positive mu* can fit at theta=1.2 (observed Tc above AD's
     mu*=0 ceiling). These structurally require a prefactor change.
  3. Per-source held-out CV: is theta(lam)'s win driven by one source?
  4. Same CV restricted to lambda <= 2.5, where mu* is a fair rival.
"""
import csv
import numpy as np
from scipy import optimize

def ad(l, w, m, theta=1.2):
    d = l - m*(1 + 0.62*l)
    if d <= 0:
        return 0.0
    return (w/theta) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def classify_source(src):
    s = src.lower()
    if s.startswith("seed:1890260") or s.startswith("seed:physrevb"):
        return "DROP"
    if s in ("eliashberg_calculated", "eliashberg_ad29"):
        return "DFT"
    if s == "eliashberg_literature":
        return "EXP"
    if s == "eliashberg_hydrides":
        return "MIXED_HYDRIDE"
    if s.startswith("seed:adv_mat"):
        return "MIXED_ADV"
    if s.startswith("seed:s41467"):
        return "EXP"
    return "DROP"

def classify(tc, wlog):
    if tc > 50 and wlog > 500:
        return "hydride_like"
    if tc < 50 and wlog < 700:
        return "conventional"
    return "anomalous"

rows = []
for r in csv.DictReader(open("audit/experimental.csv")):
    k = classify_source(r["source"])
    if k == "DROP":
        continue
    L = float(r["lambda"])
    W = float(r["omega_log"])
    M = float(r["mu_star"])
    T = float(r["Tc_K"])
    if L <= 0 or W <= 0 or T <= 0:
        continue
    if classify(T, W) == "anomalous":
        continue
    rows.append(dict(lam=L, wl=W, mu=M, tc=T, src=r["source"], kind=k))

print("=== 1. raw source labels (case-sensitive) ===")
raw = {}
for r in rows:
    raw[r["src"]] = raw.get(r["src"], 0) + 1
for s, n in sorted(raw.items(), key=lambda x: -x[1]):
    print("  %4d  %-34r -> %s" % (n, s, classify_source(s)))

print("")
print("=== 2. rows no positive mu* can fit at theta=1.2 ===")
print("   (observed Tc exceeds AD's mu*=0 maximum)")
struct = [r for r in rows if ad(r["lam"], r["wl"], 0.0, 1.2) < r["tc"]]
print("  %d/%d rows" % (len(struct), len(rows)))
if struct:
    ls = np.array([r["lam"] for r in struct])
    print("  lambda range of those rows: [%.2f, %.2f], median %.2f"
          % (ls.min(), ls.max(), np.median(ls)))
    alll = np.array([r["lam"] for r in rows])
    print("  %12s %11s %6s" % ("lam bin", "structural", "total"))
    for lo, hi in [(0,0.75),(0.75,1.0),(1.0,1.5),(1.5,2.0),(2.0,2.5),(2.5,10)]:
        a = int(np.sum((alll >= lo) & (alll < hi)))
        b = int(np.sum((ls >= lo) & (ls < hi)))
        if a:
            print("  [%4.2f,%5.2f) %11d %6d" % (lo, hi, b, a))

def _loss_theta(x, sub):
    th0, A = x
    th = np.array([th0 + A*d["lam"] for d in sub])
    if np.any(th <= 0.1):
        return 1e10
    pred = np.array([ad(d["lam"], d["wl"], d["mu"], t) for d, t in zip(sub, th)])
    ltc = np.array([np.log(d["tc"]) for d in sub])
    ok = pred > 0
    r = ltc[ok] - np.log(pred[ok])
    return float(np.sum(r*r) + 1e6*np.sum(~ok))

def _loss_mu(x, sub):
    mu0, B = x
    me = np.array([mu0 + B*d["lam"] for d in sub])
    if np.any(me <= 0.001) or np.any(me >= 0.55):
        return 1e10
    pred = np.array([ad(d["lam"], d["wl"], m) for d, m in zip(sub, me)])
    ltc = np.array([np.log(d["tc"]) for d in sub])
    ok = pred > 0
    r = ltc[ok] - np.log(pred[ok])
    return float(np.sum(r*r) + 1e6*np.sum(~ok))

def fit_theta(sub):
    return optimize.minimize(_loss_theta, [1.3, -0.15], args=(sub,),
                             method="Nelder-Mead",
                             options=dict(xatol=1e-8, fatol=1e-10,
                                          maxiter=40000)).x

def fit_mu(sub):
    return optimize.minimize(_loss_mu, [0.12, -0.01], args=(sub,),
                             method="Nelder-Mead",
                             options=dict(xatol=1e-8, fatol=1e-10,
                                          maxiter=40000)).x

def score(sub, th0, A, mu0, B):
    et, em, eb = [], [], []
    for d in sub:
        th = th0 + A*d["lam"]
        me = mu0 + B*d["lam"]
        if th <= 0.1 or me <= 0.001 or me >= 0.55:
            continue
        pt = ad(d["lam"], d["wl"], d["mu"], th)
        pm = ad(d["lam"], d["wl"], me)
        pb = ad(d["lam"], d["wl"], d["mu"], 1.2)
        if min(pt, pm, pb) <= 0 or d["tc"] <= 0:
            continue
        L = np.log(d["tc"])
        et.append(L - np.log(pt))
        em.append(L - np.log(pm))
        eb.append(L - np.log(pb))
    def f(e):
        return float(np.sqrt(np.mean(np.array(e)**2))) if e else float("nan")
    return f(eb), f(et), f(em)

print("")
print("=== 3. per-source held-out CV ===")
print("  %-30s %4s %7s %7s %7s %8s" % ("held-out source", "n", "base",
                                      "theta", "mu*", "th gain"))
wins = 0
tot = 0
for s in sorted(set(r["src"] for r in rows)):
    te = [r for r in rows if r["src"] == s]
    tr = [r for r in rows if r["src"] != s]
    if len(te) < 3 or len(tr) < 50:
        continue
    xt = fit_theta(tr)
    xm = fit_mu(tr)
    rb, rt, rm = score(te, xt[0], xt[1], xm[0], xm[1])
    if not np.isfinite(rb):
        continue
    tot += 1
    gain = 100*(rb-rt)/rb
    if gain > 0:
        wins += 1
    print("  %-30s %4d %7.4f %7.4f %7.4f %+7.1f%%"
          % (s[:30], len(te), rb, rt, rm, gain))
print("")
print("  theta(lam) beats baseline on %d/%d held-out sources" % (wins, tot))

print("")
print("=== 4. CV restricted to lambda <= 2.5 (fair mu* contest) ===")
cut = [r for r in rows if r["lam"] <= 2.5]
print("  rows with lambda <= 2.5: %d/%d" % (len(cut), len(rows)))
rb_l, rt_l, rm_l = [], [], []
for s in sorted(set(r["src"] for r in cut)):
    te = [r for r in cut if r["src"] == s]
    tr = [r for r in cut if r["src"] != s]
    if len(te) < 3 or len(tr) < 50:
        continue
    xt = fit_theta(tr)
    xm = fit_mu(tr)
    rb, rt, rm = score(te, xt[0], xt[1], xm[0], xm[1])
    if np.isfinite(rb):
        rb_l.append(rb)
        rt_l.append(rt)
        rm_l.append(rm)
if rb_l:
    b = np.median(rb_l)
    print("  baseline %.4f | theta(lam) %.4f (%+.1f%%) | mu*(lam) %.4f (%+.1f%%)"
          % (b, np.median(rt_l), 100*(b-np.median(rt_l))/b,
             np.median(rm_l), 100*(b-np.median(rm_l))/b))
else:
    print("  not enough sources")
