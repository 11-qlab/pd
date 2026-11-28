"""T51: does the data need theta to depend on lambda at all?

The missing control. T46-T50 all use AD(theta=1.2) as the baseline, but a
constant theta fitted once to the data is a 1-parameter rival that could
absorb much of the drift. This compares, on identical rows and the same loss:

  M0  theta = 1.2 fixed                    (0 params)
  M1  theta = const                        (1 param)
  M2  theta = th0 + A*lam                  (2 params)
  M3  theta = th0 + A*lam + C*lam^2        (3 params)
  M4  mu*   = mu0 + B*lam                  (2 params)

Reports in-sample log-RMSE, AIC, BIC, and held-out-source CV for each.
If M1 is within noise of M2, the lambda-drift claim is not supported.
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

LAM = np.array([r["lam"] for r in rows])
WL = np.array([r["wl"] for r in rows])
MU = np.array([r["mu"] for r in rows])
LTC = np.log(np.array([r["tc"] for r in rows]))
SRC = np.array([r["src"] for r in rows])

def theta_of(kind, x, lam):
    if kind == "M0":
        return np.full_like(lam, 1.2)
    if kind == "M1":
        return np.full_like(lam, x[0])
    if kind == "M2":
        return x[0] + x[1]*lam
    if kind == "M3":
        return x[0] + x[1]*lam + x[2]*lam*lam
    raise ValueError(kind)

def mu_of(x, lam):
    return x[0] + x[1]*lam

def resid(kind, x, idx):
    lam, wl, mu, ltc = LAM[idx], WL[idx], MU[idx], LTC[idx]
    if kind == "M4":
        me = mu_of(x, lam)
        if np.any(me <= 0.001) or np.any(me >= 0.55):
            return None
        d = lam - me*(1 + 0.62*lam)
        safe = np.where(d > 0, d, 1.0)
        pred = np.where(d > 0, (wl/1.2)*np.exp(np.clip(-1.04*(1+lam)/safe, -50, 50)), 0.0)
    else:
        th = theta_of(kind, x, lam)
        if np.any(th <= 0.1):
            return None
        d = lam - mu*(1 + 0.62*lam)
        safe = np.where(d > 0, d, 1.0)
        pred = np.where(d > 0, (wl/th)*np.exp(np.clip(-1.04*(1+lam)/safe, -50, 50)), 0.0)
    ok = pred > 0
    if not np.any(ok):
        return None
    return ltc[ok] - np.log(pred[ok]), int(np.sum(~ok))

def loss(x, kind, idx):
    out = resid(kind, x, idx)
    if out is None:
        return 1e10
    r, nbad = out
    return float(np.sum(r*r) + 1e6*nbad)

STARTS = {
    "M1": [1.2],
    "M2": [1.3, -0.15],
    "M3": [1.3, -0.15, 0.0],
    "M4": [0.12, -0.01],
}

def fit(kind, idx):
    if kind == "M0":
        return np.array([])
    return optimize.minimize(loss, STARTS[kind], args=(kind, idx),
                             method="Nelder-Mead",
                             options=dict(xatol=1e-8, fatol=1e-10,
                                          maxiter=40000)).x

def rss(kind, x, idx):
    out = resid(kind, x, idx)
    if out is None:
        return float("nan")
    return float(np.sum(out[0]**2))

def logrmse(kind, x, idx):
    out = resid(kind, x, idx)
    if out is None or len(out[0]) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(out[0]**2)))

ALL = np.arange(len(rows))
K = {"M0": 0, "M1": 1, "M2": 2, "M3": 3, "M4": 2}
NAME = {"M0": "theta = 1.2 fixed", "M1": "theta = const",
        "M2": "theta = th0 + A*lam", "M3": "theta = th0 + A*lam + C*lam^2",
        "M4": "mu* = mu0 + B*lam"}

print("n = %d" % len(rows))
print("")
print("%-30s %3s %10s %10s %10s   %s"
      % ("model", "k", "log-RMSE", "AIC", "BIC", "fitted"))
print("-" * 100)

fits = {}
n = len(ALL)
for kind in ["M0", "M1", "M2", "M3", "M4"]:
    x = fit(kind, ALL)
    fits[kind] = x
    r = rss(kind, x, ALL)
    aic = n*np.log(r/n) + 2*K[kind]
    bic = n*np.log(r/n) + K[kind]*np.log(n)
    par = " ".join("%+.4f" % v for v in x) if len(x) else "-"
    print("%-30s %3d %10.4f %10.1f %10.1f   %s"
          % (NAME[kind], K[kind], logrmse(kind, x, ALL), aic, bic, par))

print("")
print("=== held-out-source CV (log-RMSE on the unseen source) ===")
print("%-30s %6s %10s %10s" % ("model", "sources", "median", "pooled"))
print("-" * 62)
for kind in ["M0", "M1", "M2", "M3", "M4"]:
    vals, wts = [], []
    for s in sorted(set(SRC.tolist())):
        te = np.where(SRC == s)[0]
        tr = np.where(SRC != s)[0]
        if len(te) < 3 or len(tr) < 50:
            continue
        x = fit(kind, tr)
        v = logrmse(kind, x, te)
        if np.isfinite(v):
            vals.append(v)
            wts.append(len(te))
    if not vals:
        continue
    w = np.array(wts, float)
    pooled = float(np.sum(np.array(vals)*w)/np.sum(w))
    print("%-30s %6d %10.4f %10.4f" % (NAME[kind], len(vals),
                                       np.median(vals), pooled))

print("")
print("=== VERDICT ===")
g12 = 100*(logrmse("M1", fits["M1"], ALL) - logrmse("M2", fits["M2"], ALL))/logrmse("M1", fits["M1"], ALL)
bic21 = (n*np.log(rss("M1", fits["M1"], ALL)/n) + np.log(n)) - (n*np.log(rss("M2", fits["M2"], ALL)/n) + 2*np.log(n))
print("  M2 beats M1 (constant theta) by %.1f%% in-sample" % g12)
print("  BIC(M1) - BIC(M2) = %+.1f  (>10 means M2 is decisively better)" % bic21)
g23 = 100*(logrmse("M2", fits["M2"], ALL) - logrmse("M3", fits["M3"], ALL))/logrmse("M2", fits["M2"], ALL)
print("  M3 (quadratic) beats M2 by %.1f%% in-sample -> %s"
      % (g23, "curvature needed" if g23 > 3 else "linear form is enough"))
if g12 > 5 and bic21 > 10:
    print("  VERDICT: the lambda-dependence is required, not just a recalibration.")
else:
    print("  VERDICT: a constant theta absorbs the drift; the claim is NOT supported.")
