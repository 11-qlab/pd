"""T37: Falsifier for the theta_eff formula.
1. Held-out source CV -- does formula improve over constant theta?
2. Prediction intervals for future hydrides (MgB2 as control).
3. Does it explain the anomalous group (or is that data corruption)?"""
import csv, numpy as np
from scipy import optimize

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def ad(l, w, m, theta=1.2, cexp=1.04):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-cexp*(1+l)/d, -50, 50))

def theta_formula(lam, wlog, p):
    th0, A, B = p
    return th0 * (1 + A*lam + B*np.log(wlog/1000))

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

def fit_theta_formula(train):
    def loss(p):
        s = 0.0
        for d in train:
            th = theta_formula(d["lam"], d["wl"], p)
            if th <= 0.1: return 1e10
            pred = ad(d["lam"], d["wl"], d["mu"], th)
            if pred > 0:
                s += (np.log(d["tc"]) - np.log(pred))**2
            else:
                s += 1e6
        return s
    r = optimize.minimize(loss, [1.2, -0.10, 0.05], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x

def rmse(subset, p):
    errs = []
    for d in subset:
        th = theta_formula(d["lam"], d["wl"], p)
        if th <= 0.1: continue
        pred = ad(d["lam"], d["wl"], d["mu"], th)
        if pred > 0 and d["tc"] > 0:
            errs.append(np.log(d["tc"]) - np.log(pred))
    return float(np.sqrt(np.mean(np.array(errs)**2))) if errs else float("nan")

data = load()
clean = [d for d in data if d["cls"] != "anomalous"]
ano   = [d for d in data if d["cls"] == "anomalous"]
sources = sorted(set(d["src"] for d in clean))

print("=== Held-out source CV: theta formula vs constant theta ===")
print(f"Sources: {sources}\n")
results = {"const theta=1.2": [], "theta formula": []}
per_src_improvement = {}
for src in sources:
    tr = [d for d in clean if d["src"] != src]
    te = [d for d in clean if d["src"] == src]
    if len(te) < 3 or len(tr) < 50: continue
    r_const = rmse(te, [1.2, 0, 0])
    p = fit_theta_formula(tr)
    r_formula = rmse(te, p)
    results["const theta=1.2"].append(r_const)
    results["theta formula"].append(r_formula)
    per_src_improvement[src] = (r_const, r_formula)

print(f"{'source':32s} {'const RMSE':>12s} {'formula RMSE':>14s} {'improvement':>14s}")
for src, (rc, rf) in per_src_improvement.items():
    impr = 100*(rc-rf)/rc if rc > 0 else float("nan")
    print(f"{src[:32]:32s} {rc:12.4f} {rf:14.4f} {impr:+13.2f}%")

med_const = np.median(results["const theta=1.2"])
med_formula = np.median(results["theta formula"])
print(f"\nMedian across sources:")
print(f"  const:   {med_const:.4f}")
print(f"  formula: {med_formula:.4f}")
print(f"  improvement: {100*(med_const-med_formula)/med_const:+.2f}%")

print("\n=== Fit on full clean data ===")
p_full = fit_theta_formula(clean)
print(f"theta_eff = {p_full[0]:.4f} * (1 + {p_full[1]:+.4f}*lambda + {p_full[2]:+.4f}*log(wlog/1000))")

print("\n=== Does it explain the anomalous group? ===")
if len(ano) >= 5:
    r_ano_const = rmse(ano, [1.2, 0, 0])
    r_ano_formula = rmse(ano, p_full)
    print(f"Anomalous source (n={len(ano)}):")
    print(f"  const theta RMSE: {r_ano_const:.4f}")
    print(f"  formula RMSE:     {r_ano_formula:.4f}")
    print(f"  improvement: {100*(r_ano_const-r_ano_formula)/r_ano_const:+.2f}%")
    if r_ano_formula < 0.15:
        print("  -> formula FIXES the anomalous group. It's not corruption.")
    elif r_ano_formula > 0.3:
        print("  -> formula does NOT fix anomalous group. Likely data corruption.")
    else:
        print("  -> intermediate; anomalous group is marginal fit.")

print("\n=== Prediction intervals for future hydrides ===")
print("Given formula, predict Tc for hypothetical hydrides:")
print(f"{'lambda':>8s} {'wlog':>8s} {'theta_eff':>10s} {'Tc_AD':>10s} {'Tc_formula':>12s} {'ratio':>8s}")
for lam in [1.5, 2.0, 2.5, 3.0]:
    for wl in [800, 1200, 1600]:
        th = theta_formula(lam, wl, p_full)
        tc_ad = ad(lam, wl, 0.1, 1.2)
        tc_f  = ad(lam, wl, 0.1, th)
        ratio = tc_f / tc_ad if tc_ad > 0 else float("nan")
        print(f"{lam:8.1f} {wl:8.0f} {th:10.3f} {tc_ad:10.1f} {tc_f:12.1f} {ratio:8.3f}")

print("\n=== Prediction intervals for MgB2 (control) ===")
# MgB2: lambda ~ 0.87, omega_log ~ 600 K, Tc = 39 K
lam_mgb2 = 0.87; wl_mgb2 = 600; tc_mgb2 = 39
th_mgb2 = theta_formula(lam_mgb2, wl_mgb2, p_full)
tc_pred = ad(lam_mgb2, wl_mgb2, 0.1, th_mgb2)
tc_baseline = ad(lam_mgb2, wl_mgb2, 0.1, 1.2)
print(f"  MgB2: lambda={lam_mgb2}, wlog={wl_mgb2}, observed Tc={tc_mgb2} K")
print(f"  theta_eff = {th_mgb2:.4f}")
print(f"  Tc (AD const theta): {tc_baseline:.1f} K")
print(f"  Tc (theta formula):  {tc_pred:.1f} K")
print(f"  Observed:            {tc_mgb2:.1f} K")
if abs(tc_pred - tc_mgb2) < abs(tc_baseline - tc_mgb2):
    print(f"  Formula IMPROVES prediction (reduces error by "
          f"{abs(tc_baseline-tc_mgb2)-abs(tc_pred-tc_mgb2):.1f} K)")
else:
    print(f"  Formula WORSENS prediction. Two-scale claim may be wrong direction.")

print("\n=== DECISION ===")
if med_formula < 0.9 * med_const:
    print("  Formula generalizes to held-out sources. Real improvement.")
    print("  Paper claim: AD prefactor varies as theta(lambda, omega_log).")
else:
    print("  Formula does NOT generalize. Overfitting to full-sample structure.")
    print("  The (A, B) coefficients are not a universal correction.")

print("\nControl predictions (physics falsifier):")
print("  MgB2 should be near theta_eff ~ 1.15 if two-scale is right")
print("  (MgB2 has two bands with ~2.25 frequency ratio, 'mild two-scale')")
print("  Future superhydrides at lambda=2, wlog=1200 should show")
print(f"  theta_eff = {theta_formula(2.0, 1200, p_full):.3f} -> Tc_AD * "
      f"{ad(2,1200,0.1,theta_formula(2,1200,p_full))/ad(2,1200,0.1,1.2):.3f}")
print("  If measured theta differs by > 0.1 from prediction, NEW PHYSICS.")
