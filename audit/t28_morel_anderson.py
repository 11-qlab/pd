"""T28: Is the entire AD residual just Morel-Anderson mu*(omega_log)?
Invert AD for mu*_req per row. If MA holds, 1/mu*_req ~ -ln(omega_log) with slope -1.
Slope != -1 -> retardation scale is NOT omega_log -> new physics.
seed:1890260 excluded (sd=268K within 9 rows = data corruption)."""
import csv, numpy as np
from scipy import optimize, stats

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def invert_mu(lam, wlog, tc):
    if tc <= 0 or lam <= 0 or wlog <= 0: return np.nan
    try:
        return optimize.brentq(lambda m: ad(lam, wlog, m) - tc, 0.001, 0.599)
    except ValueError:
        return np.nan

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

rows = list(csv.DictReader(open("audit/experimental.csv")))
data = []
for r in rows:
    if r["source"] == "seed:1890260": continue
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu = float(r["mu_star"]); tc = float(r["Tc_K"])
    if ad(lam, wl, mu) <= 0 or tc <= 0: continue
    mr = invert_mu(lam, wl, tc)
    if not np.isfinite(mr): continue
    data.append(dict(lam=lam, wl=wl, tc=tc, mu_req=mr, cls=classify(tc, wl)))

print(f"Rows after excluding seed:1890260: n={len(data)}")

print("\n=== Per-class test: 1/mu*_req vs ln(omega_log) ===")
print("Morel-Anderson predicts slope = -1.000 exactly.")
print(f"{'class':14s} {'n':>4s} {'<wlog>':>8s} {'<mu_req>':>10s} {'slope':>10s} {'se':>7s} {'R2':>6s}")
for cname in ["conventional", "hydride_like"]:
    sub = [d for d in data if d["cls"] == cname]
    if len(sub) < 8: continue
    wl = np.array([d["wl"] for d in sub])
    mr = np.array([d["mu_req"] for d in sub])
    s, i, r, p, se = stats.linregress(np.log(wl), 1/mr)
    print(f"{cname:14s} {len(sub):4d} {wl.mean():8.0f} {mr.mean():10.4f} "
          f"{s:+10.3f} {se:7.3f} {r**2:6.3f}")
    if abs(s + 1) < 2*se:
        print(f"  -> slope consistent with -1 (Morel-Anderson CONFIRMED)")
    elif s / se < -2:
        print(f"  -> slope negative but != -1 (retardation scale mismatch)")
    else:
        print(f"  -> slope near zero (Morel-Anderson RULED OUT)")

# Global fit
wl  = np.array([d["wl"] for d in data])
mr  = np.array([d["mu_req"] for d in data])
cls = np.array([d["cls"] for d in data])
is_hyd = (cls == "hydride_like").astype(float)
X = np.column_stack([np.log(wl), is_hyd, np.ones(len(wl))])
y = 1/mr
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta
dof = len(y) - 3
cov = float(np.sum(resid**2)/dof) * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))

print(f"\n=== Global: 1/mu*_req = a*ln(wlog) + b*is_hyd + c, n={len(data)} ===")
for nm, b, s in zip(["ln(wlog)", "is_hyd", "const"], beta, se):
    print(f"  {nm:10s}  beta = {b:+9.4f}  ± {s:.4f}  t = {b/s:+7.2f}")

print(f"\nMorel-Anderson prediction: slope = -1.000")
print(f"Observed slope: {beta[0]:+.3f} ± {se[0]:.3f}")
dev = (beta[0] + 1) / se[0]
print(f"Deviation from -1: {dev:+.2f} sigma")

print("\n=== VERDICT ===")
if abs(dev) < 2:
    print("  Morel-Anderson CONFIRMED. The residual has no new physics content.")
    print("  The whole audit reduces to: AD formula uses a constant mu*,")
    print("  but reality has mu*(omega_log). One known correction explains all.")
    print("  Paper: 'AD Tc residual in hydrides is Morel-Anderson mu* renormalization'")
else:
    print(f"  Morel-Anderson RULED OUT at {abs(dev):.1f} sigma.")
    print(f"  Retardation scale is NOT omega_log. This is the actual new physics.")
    mu_bare_assumed = 0.5
    log_epsF = beta[2] - 1.0/mu_bare_assumed
    epsF_eV = np.exp(log_epsF) / 11600.0
    print(f"  Effective epsilon_F (assume mu_bare=0.5): {epsF_eV:.3f} eV")
