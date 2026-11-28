"""T30: Which AD formula component is responsible for the post-MA residual?
Tests (in order of parsimony):
  A. free AD prefactor exponent alpha
  B. free AD exponent coefficient c
  C. free mu_bare, eps_F per class
  D. log-quadratic residual after all corrections
seed:1890260 excluded (internal sd=268K)."""
import csv, numpy as np
from scipy import optimize, stats

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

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

def ad(l, w, m, theta=1.2, alpha=1.0, cexp=1.04):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta)**alpha * np.exp(np.clip(-cexp*(1+l)/d, -50, 50))

def fit_global(data, free=(), theta=1.2, alpha=1.0, cexp=1.04, mu=0.10):
    """Fit whichever params are in `free`."""
    def loss(params):
        th, al, ce = theta, alpha, cexp
        i = 0
        if "theta" in free: th = params[i]; i += 1
        if "alpha" in free: al = params[i]; i += 1
        if "cexp"  in free: ce = params[i]; i += 1
        rss = 0.0
        for d in data:
            pred = ad(d["lam"], d["wl"], mu, th, al, ce)
            if pred > 0:
                rss += (np.log(d["tc"]) - np.log(pred))**2
        return rss
    p0 = []
    if "theta" in free: p0.append(1.2)
    if "alpha" in free: p0.append(1.0)
    if "cexp"  in free: p0.append(1.04)
    if not p0:
        return None, loss([]), []
    res = optimize.minimize(loss, p0, method="Nelder-Mead",
                            options=dict(xatol=1e-6, fatol=1e-9, maxiter=20000))
    # Hessian for SEs
    n = len(data); k = len(p0)
    rss = res.fun
    sigma2 = rss / (n - k)
    hess = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            hi = np.zeros(k); hj = np.zeros(k)
            eps = 1e-4
            hi[i] = eps; hj[j] = eps
            hess[i,j] = (loss(res.x + hi + hj) - loss(res.x + hi - hj)
                        - loss(res.x - hi + hj) + loss(res.x - hi - hj))/(4*eps*eps)
    try:
        cov = 2*sigma2*np.linalg.inv(hess)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    return res.x, rss, se

data = load()
print(f"Rows loaded: n={len(data)}")
n = len(data)
aic_base = None

print("\n=== Baseline: standard AD (theta=1.2, alpha=1, cexp=1.04, mu=0.10) ===")
_, rss0, _ = fit_global(data)
aic0 = 2*0 + n*np.log(rss0/n)
print(f"  RSS (log-space) = {rss0:.2f}   AIC = {aic0:.3f}")

tests = [
    ("A: free theta",         ["theta"],  dict()),
    ("A': free alpha",        ["alpha"],  dict()),
    ("B: free cexp",          ["cexp"],   dict()),
    ("A+B: theta+cexp",       ["theta","cexp"], dict()),
    ("A'+B: alpha+cexp",      ["alpha","cexp"], dict()),
    ("A+A'+B: all three",     ["theta","alpha","cexp"], dict()),
]
for name, free, kw in tests:
    x, rss, se = fit_global(data, free=free, **kw)
    if x is None: continue
    k = len(free)
    aic = 2*k + n*np.log(rss/n)
    line = f"  {name:22s}  k={k}  RSS={rss:10.2f}  AIC={aic:9.3f}  dAIC={aic-aic0:+8.3f}"
    print(line)
    names = free
    for i, nm in enumerate(names):
        t = x[i]/se[i] if se[i] > 0 else float("nan")
        print(f"      {nm:8s} = {x[i]:+9.5f}  ± {se[i]:.5f}   t = {t:+7.2f}")

print("\n=== Per-class free theta/cexp (tests two-scale hypothesis) ===")
print("Two-scale: hydride has TWO phonon scales, conventional has ONE.")
print("If hydride theta differs from conventional theta, two-scale is INDICATED.")
for cname in ["conventional", "hydride_like"]:
    sub = [d for d in data if d["cls"] == cname]
    if len(sub) < 10: continue
    print(f"\n  [{cname}] n={len(sub)}")
    for name, free in [("theta", ["theta"]),
                       ("cexp",  ["cexp"]),
                       ("alpha", ["alpha"])]:
        x, rss, se = fit_global(sub, free=free)
        if x is None: continue
        t = x[0]/se[0] if se[0] > 0 else float("nan")
        print(f"    {name:6s} = {x[0]:+9.5f} ± {se[0]:.5f}   t = {t:+7.2f}")

print("\n=== Log-quadratic residual after MA refit (from T29) ===")
# Refit global MA, then test residual shape
def ma_mu(mu_bare, log_epsF, wl):
    return mu_bare / (1 + mu_bare*(log_epsF - np.log(wl)))

def fit_ma(dat):
    def loss(p):
        mu_b, log_e = p
        if mu_b <= 0 or mu_b >= 0.7: return 1e10
        s = 0.0
        for d in dat:
            m = ma_mu(mu_b, log_e, d["wl"])
            pred = ad(d["lam"], d["wl"], m)
            if pred > 0:
                s += (np.log(d["tc"]) - np.log(pred))**2
            else:
                s += 1e6
        return s
    r = optimize.minimize(loss, [0.4, np.log(1e5)], method="Nelder-Mead",
                          options=dict(xatol=1e-6, fatol=1e-8, maxiter=20000))
    return r.x

mu_b, log_e = fit_ma(data)
print(f"  Global MA: mu_bare={mu_b:.3f}, eps_F={np.exp(log_e):.3e} K")

resid = []
for d in data:
    m = ma_mu(mu_b, log_e, d["wl"])
    pred = ad(d["lam"], d["wl"], m)
    if pred > 0 and d["tc"] > 0:
        resid.append((np.log(d["wl"]), d["tc"]/pred - 1.0, d["cls"]))

x = np.array([r[0] for r in resid])
y = np.array([r[1] for r in resid])
X = np.column_stack([x, x**2, np.ones(len(x))])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ beta
rss = float(np.sum((y-pred)**2))
sigma2 = rss/(len(y)-3)
cov = sigma2*np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
print(f"\n  resid = b1*ln(wl) + b2*ln(wl)^2 + b0")
for nm, b, s in zip(["b1","b2","b0"], beta, se):
    print(f"    {nm:3s} = {b:+10.5f} ± {s:.5f}  t = {b/s:+7.2f}")
if abs(beta[1]/se[1]) > 2:
    print(f"  QUADRATIC SIGNIFICANT (t={beta[1]/se[1]:+.2f}): residual is not log-linear.")
    print("  This is consistent with TWO-SCALE phonon spectrum.")
else:
    print(f"  QUADRATIC NOT significant (t={beta[1]/se[1]:+.2f}): residual is log-linear.")
    print("  Consistent with a single continuous correction, not two-scale.")

print("\n=== DECISION ===")
# Key numbers
_, rss0, _ = fit_global(data)
print(f"  Baseline AIC = {aic0:.2f}")
print("  If any single-parameter AD modification cuts dAIC by >10:")
print("    -> AD formula itself is wrong; no new physics required.")
print("  If log-quadratic in ln(omega_log) is significant at >2 sigma:")
print("    -> residual requires two-scale spectrum, NOT a formula fix.")
print("  If neither:")
print("    -> residual is robust and unexplained by standard corrections.")
