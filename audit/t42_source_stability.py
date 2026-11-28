"""T42: Is theta_eff(lambda) driven by a specific source category?
Fit theta_eff separately on:
  - experimental-only rows
  - DFT-only rows
  - leaving out each source family
If (theta0, A) is stable, the correction is physical. If it shifts wildly,
the correction is composition-specific to your dataset."""
import csv, numpy as np
from scipy import optimize

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def ad(l, w, m, theta=1.2):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def load():
    out = []
    for r in csv.DictReader(open("audit/experimental.csv")):
        if r["source"] == "seed:1890260": continue
        lam = float(r["lambda"]); wl = float(r["omega_log"])
        mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
        if lam <= 0 or wl <= 0 or tc <= 0: continue
        c = classify(tc, wl)
        if c == "anomalous": continue
        src = r["source"]
        is_dft = "eliashberg" in src or "seed:" in src
        out.append(dict(lam=lam, wl=wl, mu=mu, tc=tc, src=src,
                        is_dft=is_dft, cls=c))
    return out

def fit_theta_line(subset):
    def loss(x):
        th0, A = x
        s = 0.0
        for d in subset:
            th = th0 + A*d["lam"]
            if th <= 0.1: return 1e10
            pred = ad(d["lam"], d["wl"], d["mu"], th)
            if pred > 0: s += (np.log(d["tc"]) - np.log(pred))**2
            else: s += 1e6
        return s
    r = optimize.minimize(loss, [1.3, -0.15], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x, r.fun

def report(label, subset):
    if len(subset) < 20:
        print(f"  {label:30s} n={len(subset):4d}  -- too few --")
        return None
    x, rss = fit_theta_line(subset)
    # bootstrap SE
    rng = np.random.default_rng(7)
    th0s, As = [], []
    for _ in range(200):
        idx = rng.integers(0, len(subset), len(subset))
        try:
            xb, _ = fit_theta_line([subset[i] for i in idx])
            th0s.append(xb[0]); As.append(xb[1])
        except Exception: pass
    print(f"  {label:30s} n={len(subset):4d}  theta0={x[0]:.3f}±{np.std(th0s):.3f}  "
          f"A={x[1]:+.3f}±{np.std(As):.3f}")
    return x

data = load()
print(f"Total clean rows: n={len(data)}\n")
print("=== Fit theta_eff(lam) on subsets ===")
report("ALL", data)
report("experimental-only", [d for d in data if not d["is_dft"]])
report("DFT-only",          [d for d in data if d["is_dft"]])
report("conventional only", [d for d in data if d["cls"] == "conventional"])
report("hydride only",      [d for d in data if d["cls"] == "hydride_like"])

print("\n=== Leave-one-source-out ===")
sources = sorted(set(d["src"] for d in data))
fits = {}
for src in sources:
    sub = [d for d in data if d["src"] != src]
    res = report(f"-{src[:26]}", sub)
    if res is not None: fits[src] = res

if fits:
    As = np.array([v[1] for v in fits.values()])
    th0s = np.array([v[0] for v in fits.values()])
    print(f"\nAcross leave-one-source-out fits:")
    print(f"  theta0 range: [{th0s.min():.3f}, {th0s.max():.3f}]   std = {th0s.std():.4f}")
    print(f"  A range:      [{As.min():+.3f}, {As.max():+.3f}]   std = {As.std():.4f}")
    cv_A = As.std() / abs(As.mean())
    print(f"  CV(A) = {cv_A:.3f}")
    if cv_A < 0.15:
        print("  -> Coefficients STABLE under source removal. Physical correction.")
    elif cv_A < 0.30:
        print("  -> Coefficients moderately stable. Probably physical, small contamination.")
    else:
        print("  -> Coefficients UNSTABLE. Correction is source-composition artifact.")

print("\n=== Experimental-only vs DFT-only coefficient comparison ===")
# Deliberate contradiction test
def coef(d):
    x, _ = fit_theta_line(d)
    return x
try:
    x_conv = coef([d for d in data if d["cls"] == "conventional"])
    x_hyd  = coef([d for d in data if d["cls"] == "hydride_like"])
    print(f"  conventional: theta0={x_conv[0]:.3f}, A={x_conv[1]:+.3f}")
    print(f"  hydride:      theta0={x_hyd[0]:.3f}, A={x_hyd[1]:+.3f}")
    d_A = abs(x_conv[1] - x_hyd[1])
    print(f"  |A_conv - A_hyd| = {d_A:.4f}")
    if d_A < 0.1:
        print("  -> Same A in both classes. Correction is universal (class-independent).")
    else:
        print("  -> Different A by class. Correction is class-specific (likely DFT contamination).")
except Exception as e:
    print(f"  Fit error: {e}")
