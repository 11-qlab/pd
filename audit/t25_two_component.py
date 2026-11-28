"""T25: Formal fit of Delta_Tc = c_M*Tc + c_A*[hydride].
Nested model comparison: c_A=0 vs c_A free vs c_A class-specific.
This is the actual new-physics test, not another power law."""
import csv, numpy as np
from scipy import optimize

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def classify_physics(tc, wlog):
    if tc > 50 and wlog > 500:  return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

rows = list(csv.DictReader(open("audit/experimental.csv")))
data = []
for r in rows:
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
    tc_ad = ad(lam, wl, mu)
    if tc_ad <= 0 or tc <= 0: continue
    c = classify_physics(tc, wl)
    data.append(dict(lam=lam, wl=wl, mu=mu, tc=tc, tc_ad=tc_ad,
                     extra=tc - tc_ad, cls=c, src=r["source"]))

def fit_model(y, Tc, cls, cols):
    n = len(y)
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(np.sum((y - X @ beta)**2))
    k = X.shape[1]
    aic = 2*k + n*np.log(rss/n)
    bic = k*np.log(n) + n*np.log(rss/n)
    return beta, rss, aic, bic, k, n

y   = np.array([d["extra"] for d in data])
Tc  = np.array([d["tc"]    for d in data])
cls = np.array([d["cls"]   for d in data])
is_hyd = (cls == "hydride_like").astype(float)
is_ano = (cls == "anomalous").astype(float)

print("=== Nested models for Delta_Tc ===")
print(f"{'model':44s} {'k':>2s} {'RSS':>12s} {'AIC':>10s} {'BIC':>10s}")
models = {}
# M0: constant only
beta, rss, aic, bic, k, n = fit_model(y, Tc, cls, [np.ones(len(y))])
models["M0: Delta_Tc = c0"] = (beta, rss, aic, bic, k)
print(f"{'M0: Delta_Tc = c0':44s} {k:2d} {rss:12.4f} {aic:10.3f} {bic:10.3f}")

# M1: multiplicative only
beta, rss, aic, bic, k, n = fit_model(y, Tc, cls, [Tc, np.ones(len(y))])
models["M1: Delta_Tc = c_M*Tc + c0"] = (beta, rss, aic, bic, k)
print(f"{'M1: Delta_Tc = c_M*Tc + c0':44s} {k:2d} {rss:12.4f} {aic:10.3f} {bic:10.3f}")

# M2: shared c_M, hydride-only additive
beta, rss, aic, bic, k, n = fit_model(y, Tc, cls, [Tc, is_hyd, np.ones(len(y))])
models["M2: c_M*Tc + c_A*[hyd] + c0"] = (beta, rss, aic, bic, k)
print(f"{'M2: c_M*Tc + c_A*[hyd] + c0':44s} {k:2d} {rss:12.4f} {aic:10.3f} {bic:10.3f}")
print(f"    c_M={beta[0]:+.4f}  c_A_hyd={beta[1]:+9.3f}  c0={beta[2]:+8.3f}")

# M3: class-specific multiplicative + additive (fully per-class)
X3 = np.column_stack([Tc*is_hyd, Tc*(1-is_hyd), is_hyd, (cls=="conventional").astype(float), is_ano, np.ones(len(y))])
beta3, *_ = np.linalg.lstsq(X3, y, rcond=None)
rss3 = float(np.sum((y - X3 @ beta3)**2))
k3 = X3.shape[1]
aic3 = 2*k3 + n*np.log(rss3/n)
bic3 = k3*np.log(n) + n*np.log(rss3/n)
models["M3: per-class c_M and c_A"] = (beta3, rss3, aic3, bic3, k3)
print(f"{'M3: per-class c_M and c_A':44s} {k3:2d} {rss3:12.4f} {aic3:10.3f} {bic3:10.3f}")
print(f"    hyd: c_M={beta3[0]:+.4f} c_A={beta3[2]:+9.3f}")
print(f"    conv: c_M={beta3[1]:+.4f}")

# M4: c_M * Tc + c_A * lambda * [hyd]  (tests whether additive is really additive)
lams = np.array([d["lam"] for d in data])
X4 = np.column_stack([Tc, is_hyd*lams, is_hyd, np.ones(len(y))])
beta4, *_ = np.linalg.lstsq(X4, y, rcond=None)
rss4 = float(np.sum((y - X4 @ beta4)**2))
k4 = X4.shape[1]
aic4 = 2*k4 + n*np.log(rss4/n)
models["M4: c_M*Tc + c_A*lam*[hyd] + c0"] = (beta4, rss4, aic4, 0, k4)
print(f"{'M4: c_M*Tc + c_A*lam*[hyd] + c0':44s} {k4:2d} {rss4:12.4f} {aic4:10.3f}")

print("\n=== Decision ===")
best_aic = min(v[2] for v in models.values())
for name, (beta, rss, aic, bic, k) in models.items():
    print(f"  {name:44s}  dAIC = {aic-best_aic:+8.3f}")

# M2 is the target model. Check if c_A is significant via bootstrap.
print("\nBootstrap (M2) for c_A:")
rng = np.random.default_rng(42)
cA_boot = []
cM_boot = []
for _ in range(500):
    idx = rng.integers(0, len(y), len(y))
    Xb = np.column_stack([Tc[idx], is_hyd[idx], np.ones(len(idx))])
    bb, *_ = np.linalg.lstsq(Xb, y[idx], rcond=None)
    cM_boot.append(bb[0]); cA_boot.append(bb[1])
cA_boot = np.array(cA_boot); cM_boot = np.array(cM_boot)
print(f"  c_M: median={np.median(cM_boot):+.4f}  95% CI=[{np.percentile(cM_boot,2.5):+.4f}, {np.percentile(cM_boot,97.5):+.4f}]")
print(f"  c_A: median={np.median(cA_boot):+8.3f}  95% CI=[{np.percentile(cA_boot,2.5):+8.3f}, {np.percentile(cA_boot,97.5):+8.3f}]")
if np.percentile(cA_boot, 2.5) > 0:
    print("  VERDICT: c_A > 0 at 95% confidence -> hydride-specific additive channel REQUIRED")
else:
    print("  VERDICT: c_A consistent with 0 -> no hydride-specific channel")
