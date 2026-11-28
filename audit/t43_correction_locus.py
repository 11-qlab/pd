"""T43: The theta_eff(lambda) fit multiplies Tc by 1.2/theta_eff. But the same
data can be fit by modifying the EXPONENT instead of the prefactor. These are
different physics:
  - prefactor correction -> Tc scales with a factor, spectrum is fine
  - exponent correction  -> Coulomb/vertex effect, AD formula structure is wrong
Test which locus the correction actually lives in using held-out CV."""
import csv, numpy as np
from scipy import optimize

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def ad_base(l, w, m):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/1.2) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def load():
    out = []
    for r in csv.DictReader(open("audit/experimental.csv")):
        if r["source"] == "seed:1890260": continue
        lam = float(r["lambda"]); wl = float(r["omega_log"])
        mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
        if lam <= 0 or wl <= 0 or tc <= 0: continue
        c = classify(tc, wl)
        if c == "anomalous": continue
        out.append(dict(lam=lam, wl=wl, mu=mu, tc=tc, src=r["source"], cls=c))
    return out

# Model A: prefactor correction -> theta_eff = theta0 + A*lam
def pred_A(d, p):
    th = p[0] + p[1]*d["lam"]
    if th <= 0.1: return 0.0
    return (d["wl"]/th) * np.exp(np.clip(-1.04*(1+d["lam"])/(d["lam"]-d["mu"]*(1+0.62*d["lam"])), -50, 50))

# Model B: exponent correction -> exp_arg -= c * lam^q
def pred_B(d, p):
    d_arg = d["lam"] - d["mu"]*(1+0.62*d["lam"])
    if d_arg <= 0: return 0.0
    exponent = -1.04*(1+d["lam"])/d_arg
    exponent += -p[0]*d["lam"]**p[1]   # extra term in exponent
    return (d["wl"]/1.2) * np.exp(np.clip(exponent, -50, 50))

# Model C: pure multiplicative factor -> Tc = Tc_AD * (1 + c*lam^p)
def pred_C(d, p):
    base = ad_base(d["lam"], d["wl"], d["mu"])
    if base <= 0: return 0.0
    f = 1.0 + p[0]*d["lam"]**p[1]
    if f <= 0: return 0.0
    return base * f

def fit(model, train, p0):
    def loss(p):
        s = 0.0
        for d in train:
            pred = model(d, p)
            if pred > 0:
                s += (np.log(d["tc"]) - np.log(pred))**2
            else:
                s += 1e6
        return s
    r = optimize.minimize(loss, p0, method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x

def rmse(model, subset, p):
    errs = []
    for d in subset:
        pred = model(d, p)
        if pred > 0 and d["tc"] > 0:
            errs.append(np.log(d["tc"]) - np.log(pred))
    return float(np.sqrt(np.mean(np.array(errs)**2))) if errs else float("nan")

data = load()
sources = sorted(set(d["src"] for d in data))

models = {
    "A: theta_eff=th0+A*lam":  (pred_A, [1.3, -0.15]),
    "B: exp + c*lam^p":        (pred_B, [0.05, 1.0]),
    "C: Tc_AD*(1+c*lam^p)":    (pred_C, [0.08, 2.0]),
}
print("=== Held-out source CV: three correction loci ===")
print(f"{'model':28s} {'const RMSE':>12s} {'model RMSE':>12s} {'improvement':>14s}")
base_med = None
for name, (model, p0) in models.items():
    per_src_base, per_src_model = [], []
    for src in sources:
        tr = [d for d in data if d["src"] != src]
        te = [d for d in data if d["src"] == src]
        if len(te) < 3 or len(tr) < 50: continue
        # baseline
        r_b = rmse(lambda d, p: ad_base(d["lam"], d["wl"], d["mu"]), te, None)
        # fitted model
        p_fit = fit(model, tr, p0)
        r_m = rmse(model, te, p_fit)
        if np.isfinite(r_b) and np.isfinite(r_m):
            per_src_base.append(r_b)
            per_src_model.append(r_m)
    if per_src_model:
        med_b = float(np.median(per_src_base))
        med_m = float(np.median(per_src_model))
        if base_med is None: base_med = med_b
        print(f"{name:28s} {med_b:>12.4f} {med_m:>12.4f} "
              f"{100*(med_b-med_m)/med_b:>+13.2f}%")

print("\n=== Fit on full data: reported coefficients ===")
for name, (model, p0) in models.items():
    p_fit = fit(model, data, p0)
    print(f"  {name:28s}  params = {np.round(p_fit, 4)}")

print("\n=== DECISION ===")
print("If model A and model C tie on CV, both corrections are equivalent")
print("over lambda in [0.4, 4.4]. Only extrapolation (T41 canonical materials)")
print("can distinguish them.")
print("If model B wins strongly, the correction is in the Coulomb/vertex")
print("exponent -- a different physical origin than prefactor.")
print("If model A wins cleanly, the correction is prefactor-like -- formula")
print("structure is right, prefactor is wrong.")
