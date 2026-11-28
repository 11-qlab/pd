"""T50: robustness of A = d(theta)/d(lambda) across subsets.

For each subset: refit theta_eff(lam) = th0 + A*lam, bootstrap A, and report
how much it improves on AD(theta=1.2). Answers the referee question "does the
result depend on the hydride rows / the DFT rows / the high-lambda tail?".
"""
import csv
import os
import numpy as np
from scipy import optimize

N_BOOT = int(os.environ.get("N_BOOT", "300"))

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

def structural(r):
    return ad(r["lam"], r["wl"], 0.0, 1.2) < r["tc"]

LAM = np.array([r["lam"] for r in rows])
WL  = np.array([r["wl"]  for r in rows])
MU  = np.array([r["mu"]  for r in rows])
LTC = np.log(np.array([r["tc"] for r in rows]))
STRUCT = np.array([ad(r["lam"], r["wl"], 0.0, 1.2) < r["tc"] for r in rows])
KIND = np.array([r["kind"] for r in rows])

def _loss(x, idx):
    th0, A = x
    lam, wl, mu, ltc = LAM[idx], WL[idx], MU[idx], LTC[idx]
    th = th0 + A*lam
    if np.any(th <= 0.1):
        return 1e10
    d = lam - mu*(1 + 0.62*lam)
    safe = np.where(d > 0, d, 1.0)
    pred = np.where(d > 0, (wl/th)*np.exp(np.clip(-1.04*(1+lam)/safe, -50, 50)), 0.0)
    bad = pred <= 0
    r = np.where(bad, 0.0, ltc - np.log(np.where(bad, 1.0, pred)))
    return float(np.sum(r*r) + 1e6*np.sum(bad))

def fit(idx):
    return optimize.minimize(_loss, [1.3, -0.15], args=(idx,),
                             method="Nelder-Mead",
                             options=dict(xatol=1e-8, fatol=1e-10,
                                          maxiter=20000)).x

def logrmse(idx, th0, A):
    th = th0 + A*LAM[idx]
    d = LAM[idx] - MU[idx]*(1 + 0.62*LAM[idx])
    safe = np.where(d > 0, d, 1.0)
    pred = np.where(d > 0, (WL[idx]/th)*np.exp(np.clip(-1.04*(1+LAM[idx])/safe, -50, 50)), 0.0)
    ok = (pred > 0) & (th > 0.1)
    if not np.any(ok):
        return float("nan")
    return float(np.sqrt(np.mean((LTC[idx][ok] - np.log(pred[ok]))**2)))

SUBSETS = [
    ("all rows",           lambda i: True),
    ("lambda <= 2.5",      lambda i: LAM[i] <= 2.5),
    ("lambda <= 2.0",      lambda i: LAM[i] <= 2.0),
    ("no hydride rows",    lambda i: KIND[i] != "MIXED_HYDRIDE"),
    ("no DFT rows",        lambda i: KIND[i] != "DFT"),
    ("EXP only",           lambda i: KIND[i] == "EXP"),
    ("exclude structural", lambda i: not STRUCT[i]),
    ("structural only",    lambda i: STRUCT[i]),
    ("hydrides only",      lambda i: KIND[i] == "MIXED_HYDRIDE"),
]

rng = np.random.default_rng(42)
print("%-20s %5s %14s %9s %22s %8s %8s"
      % ("subset", "n", "lambda range", "A", "95% CI on A", "th0", "gain%"))
print("-" * 92)

for name, keep in SUBSETS:
    idx = np.array([i for i in range(len(rows)) if keep(i)])
    if len(idx) < 8:
        print("%-20s %5d  (too few rows)" % (name, len(idx)))
        continue
    x = fit(idx)
    boot = np.array([fit(idx[rng.integers(0, len(idx), len(idx))])[1]
                     for _ in range(N_BOOT)])
    lo, hi = np.percentile(boot, 2.5), np.percentile(boot, 97.5)
    base = logrmse(idx, 1.2, 0.0)
    mine = logrmse(idx, x[0], x[1])
    gain = 100*(base-mine)/base if base > 0 else float("nan")
    print("%-20s %5d  [%5.2f,%5.2f] %+9.3f  [%+7.3f,%+7.3f] %+8.3f %+7.1f%%"
          % (name, len(idx), LAM[idx].min(), LAM[idx].max(), x[1], lo, hi, x[0], gain))

print("-" * 92)
print("gain% = reduction in log-RMSE vs AD(theta=1.2)")
print("A is stable if the CI keeps its sign and the magnitude in every row")
