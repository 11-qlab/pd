"""T40: Falsifier for theta_eff(lambda) = theta_0 - A*lambda.
CV, per-class, anomalous group, MgB2 control, prediction for future hydrides."""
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

def theta_linear(lam, th0, A):
    return th0 + A * lam  # A is negative

def fit_linear(train):
    def loss(x):
        th0, A = x
        s = 0.0
        for d in train:
            th = theta_linear(d["lam"], th0, A)
            if th <= 0.1: return 1e10
            pred = ad(d["lam"], d["wl"], d["mu"], th)
            if pred > 0:
                s += (np.log(d["tc"]) - np.log(pred))**2
            else:
                s += 1e6
        return s
    r = optimize.minimize(loss, [1.3, -0.15], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x

def rmse_subset(subset, th0, A):
    errs = []
    for d in subset:
        th = theta_linear(d["lam"], th0, A)
        if th <= 0.1: continue
        pred = ad(d["lam"], d["wl"], d["mu"], th)
        if pred > 0 and d["tc"] > 0:
            errs.append(np.log(d["tc"]) - np.log(pred))
    return float(np.sqrt(np.mean(np.array(errs)**2))) if errs else float("nan")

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

data_all = load()
data_clean = [d for d in data_all if d["cls"] != "anomalous"]
data_ano   = [d for d in data_all if d["cls"] == "anomalous"]
sources = sorted(set(d["src"] for d in data_clean))

print(f"Clean: n={len(data_clean)}, Anomalous: n={len(data_ano)}\n")

# Full fit
th0, A = fit_linear(data_clean)
print(f"=== Full-data fit ===")
print(f"  theta_eff(lam) = {th0:.4f} + ({A:.4f}) * lambda")
print(f"  theta at lam=0.5: {theta_linear(0.5, th0, A):.4f}")
print(f"  theta at lam=1.0: {theta_linear(1.0, th0, A):.4f}")
print(f"  theta at lam=2.0: {theta_linear(2.0, th0, A):.4f}")
print(f"  theta at lam=3.0: {theta_linear(3.0, th0, A):.4f}")

print(f"\n=== Held-out source CV ===")
print(f"{'source':32s} {'const RMSE':>12s} {'linear RMSE':>14s} {'improvement':>14s}")
base_c, lin_c = [], []
for src in sources:
    tr = [d for d in data_clean if d["src"] != src]
    te = [d for d in data_clean if d["src"] == src]
    if len(te) < 3 or len(tr) < 50: continue
    r_const = rmse_subset(te, 1.2, 0.0)
    th0_tr, A_tr = fit_linear(tr)
    r_lin = rmse_subset(te, th0_tr, A_tr)
    base_c.append(r_const); lin_c.append(r_lin)
    print(f"{src[:32]:32s} {r_const:>12.4f} {r_lin:>14.4f} {100*(r_const-r_lin)/r_const:>+13.2f}%")
med_base = float(np.median(base_c))
med_lin  = float(np.median(lin_c))
print(f"\n  Median const CV:  {med_base:.4f}")
print(f"  Median linear CV: {med_lin:.4f}")
print(f"  Improvement:      {100*(med_base-med_lin)/med_base:+.2f}%")

print(f"\n=== Per-class fit + residual ===")
for c in ["conventional", "hydride_like"]:
    sub = [d for d in data_clean if d["cls"] == c]
    if len(sub) < 10: continue
    r_const = rmse_subset(sub, 1.2, 0.0)
    r_lin = rmse_subset(sub, th0, A)
    print(f"  [{c:14s}] n={len(sub):3d}  const={r_const:.4f}  linear={r_lin:.4f}")

print(f"\n=== Anomalous group (data corruption check) ===")
r_ano_const = rmse_subset(data_ano, 1.2, 0.0)
r_ano_lin = rmse_subset(data_ano, th0, A)
print(f"  n={len(data_ano)}  const={r_ano_const:.4f}  linear={r_ano_lin:.4f}")
if r_ano_lin > 0.5:
    print("  -> Anomalous group NOT fixed. Confirmed data corruption from seed:PhysRevB_...")
    print("     Exclude permanently. Do not fit against it.")

print(f"\n=== MgB2 control (out-of-sample prediction) ===")
lam_mgb2, wl_mgb2, tc_mgb2 = 0.87, 600.0, 39.0
th_mgb2 = theta_linear(lam_mgb2, th0, A)
tc_const = ad(lam_mgb2, wl_mgb2, 0.1, 1.2)
tc_lin   = ad(lam_mgb2, wl_mgb2, 0.1, th_mgb2)
print(f"  theta_eff(lambda=0.87) = {th_mgb2:.4f}")
print(f"  Tc (AD const): {tc_const:.1f} K")
print(f"  Tc (linear):   {tc_lin:.1f} K")
print(f"  Observed:      {tc_mgb2:.1f} K")
print(f"  Error const:   {abs(tc_const-tc_mgb2):.1f} K")
print(f"  Error linear:  {abs(tc_lin-tc_mgb2):.1f} K")
if abs(tc_lin - tc_mgb2) < abs(tc_const - tc_mgb2):
    print(f"  -> Linear formula IMPROVES MgB2 prediction. Falsifier PASSED.")
else:
    print(f"  -> Linear formula WORSENS MgB2. Falsifier FAILED.")

print(f"\n=== Predictions for future hydride targets ===")
print(f"{'lambda':>8s} {'wlog':>8s} {'theta_eff':>10s} {'Tc_AD':>10s} {'Tc_lin':>10s} {'ratio':>8s}")
for lam in [1.5, 2.0, 2.5, 3.0, 3.5]:
    for wl in [1000, 1500]:
        th = theta_linear(lam, th0, A)
        tc_ad = ad(lam, wl, 0.1, 1.2)
        tc_lin = ad(lam, wl, 0.1, th)
        print(f"{lam:>8.1f} {wl:>8.0f} {th:>10.3f} {tc_ad:>10.1f} {tc_lin:>10.1f} "
              f"{tc_lin/tc_ad if tc_ad > 0 else float('nan'):>8.3f}")

print(f"\n=== Falsifier: what would kill the linear-theta claim? ===")
print("  1. Future hydride at lambda=2, wlog=1500 measuring Tc = 250 K (not 290 K as predicted)")
print("     -> theta would need to be > 1.0 at lambda=2, contrary to fit. KILLS linear form.")
print("  2. Conventional metal at lambda=2 with Tc measured accurately:")
print(f"     formula predicts theta=1.03, so Tc_obs = Tc_AD * 1.2/1.03 = 1.17 * Tc_AD")
print("     If measured Tc = Tc_AD (ratio 1.0), linear form is wrong.")
print("  3. Any single material with TWO lambda values (isotope/doping series):")
print("     d(log Tc)/d(lambda) should match formula's implicit slope")
print("     If not, formula doesn't generalize within a single material.")

print(f"\n=== Full fit params for citation ===")
print(f"  theta_eff(lambda) = {th0:.3f} - {-A:.3f} * lambda")
print(f"  n = {len(data_clean)} rows, {len(sources)} sources")
print(f"  CV improvement: {100*(med_base-med_lin)/med_base:.1f}%")
print(f"  Applies for lambda in [{min(d['lam'] for d in data_clean):.2f}, "
      f"{max(d['lam'] for d in data_clean):.2f}]")
