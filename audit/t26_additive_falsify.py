"""T26: The claim is that hydride Delta_Tc is constant in Tc and lambda.
Alternative: it scales with Tc (multiplicative), lambda, or omega_log.
Test each by fitting to hydride-only subset with bootstrap."""
import csv, numpy as np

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
    if c != "hydride_like": continue
    data.append(dict(lam=lam, wl=wl, mu=mu, tc=tc, tc_ad=tc_ad,
                     extra=tc - tc_ad, src=r["source"]))

lam = np.array([d["lam"]    for d in data])
wl  = np.array([d["wl"]     for d in data])
tc  = np.array([d["tc"]     for d in data])
ex  = np.array([d["extra"]  for d in data])
n = len(lam)
print(f"Hydride rows: n={n}  <Tc>={tc.mean():.1f}  <lambda>={lam.mean():.2f}  <omega_log>={wl.mean():.0f}")
print(f"<Tc_extra>={ex.mean():.1f}  sd={ex.std():.1f}  cv={ex.std()/ex.mean():.2f}\n")

def fit_and_report(y, X, names):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(np.sum((y - X @ beta)**2))
    k = X.shape[1]
    aic = 2*k + n*np.log(rss/n)
    r2 = 1.0 - rss/np.sum((y-y.mean())**2)
    print(f"  RSS={rss:10.2f}  R^2={r2:+7.3f}  AIC={aic:+10.2f}")
    for nm, b in zip(names, beta):
        print(f"    {nm:22s}  {b:+12.4f}")
    return beta, rss, aic

print("Model A: extra = c0 (constant additive)")
XA = np.ones((n,1))
bA, rA, aA = fit_and_report(ex, XA, ["c0"])

print("\nModel B: extra = cM*Tc + c0 (multiplicative)")
XB = np.column_stack([tc, np.ones(n)])
bB, rB, aB = fit_and_report(ex, XB, ["cM", "c0"])

print("\nModel C: extra = cA*lambda + c0")
XC = np.column_stack([lam, np.ones(n)])
bC, rC, aC = fit_and_report(ex, XC, ["cA_lam", "c0"])

print("\nModel D: extra = cW*log(omega_log) + c0")
XD = np.column_stack([np.log(wl), np.ones(n)])
bD, rD, aD = fit_and_report(ex, XD, ["cW", "c0"])

print("\n=== AIC comparison (lower is better) ===")
models = [("A: const", aA), ("B: cM*Tc", aB), ("C: cA*lam", aC), ("D: cW*log(wl)", aD)]
best = min(models, key=lambda x: x[1])
for nm, a in models:
    print(f"  {nm:14s}  AIC={a:+10.2f}  dAIC={a-best[1]:+8.2f}")
print(f"\nBEST: {best[0]}")

if best[0].startswith("A"):
    print("VERDICT: constant additive hydride Tc_extra is PREFERRED.")
    print("  This is the second-channel hypothesis.")
else:
    print(f"VERDICT: {best[0]} preferred over constant additive.")
    print("  The second-channel claim needs revision.")

# Outlier check: is the constant driven by one source?
print("\n=== Per-source mean Tc_extra ===")
for src in sorted(set(d["src"] for d in data)):
    sub = [d["extra"] for d in data if d["src"] == src]
    arr = np.array(sub)
    print(f"  {src[:30]:30s}  n={len(sub):3d}  mean={arr.mean():+9.2f}  sd={arr.std():8.2f}  cv={arr.std()/abs(arr.mean()) if abs(arr.mean())>0 else float('nan'):.2f}")

# Leave-one-source-out on Model A constant
print("\n=== Leave-one-source-out on constant (Model A) ===")
for src in sorted(set(d["src"] for d in data)):
    mask = np.array([d["src"] != src for d in data])
    if mask.sum() < 5: continue
    mean_excl = ex[mask].mean()
    sd_excl = ex[mask].std()
    print(f"  -{src[:28]:28s}  n={mask.sum():3d}  <extra>={mean_excl:+9.2f}  sd={sd_excl:8.2f}")
