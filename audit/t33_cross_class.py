"""T33: Train on conventional only, predict hydride Tc, and vice versa.
If cross-prediction fails badly, the two regimes are structurally distinct."""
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

def fit_theta(subset):
    def loss(th):
        s = 0.0
        for d in subset:
            p = ad(d["lam"], d["wl"], d["mu"], th)
            if p > 0: s += (np.log(d["tc"]) - np.log(p))**2
        return s
    r = optimize.minimize_scalar(loss, bounds=(0.3, 4.0), method="bounded")
    return r.x

def rmse(subset, theta):
    errs = []
    for d in subset:
        p = ad(d["lam"], d["wl"], d["mu"], theta)
        if p > 0 and d["tc"] > 0:
            errs.append(np.log(d["tc"]) - np.log(p))
    return float(np.sqrt(np.mean(np.array(errs)**2))) if errs else float("nan")

rows = list(csv.DictReader(open("audit/experimental.csv")))
data = []
for r in rows:
    if r["source"] == "seed:1890260": continue
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
    if lam <= 0 or wl <= 0 or tc <= 0: continue
    data.append(dict(lam=lam, wl=wl, mu=mu, tc=tc, cls=classify(tc, wl)))

conv = [d for d in data if d["cls"] == "conventional"]
hyd  = [d for d in data if d["cls"] == "hydride_like"]

print(f"Conventional: n={len(conv)}   Hydride: n={len(hyd)}\n")

th_conv = fit_theta(conv)
th_hyd  = fit_theta(hyd)
th_all  = fit_theta(data)
print(f"theta trained on conventional only: {th_conv:.4f}")
print(f"theta trained on hydride only:      {th_hyd:.4f}")
print(f"theta trained on everything:        {th_all:.4f}\n")

print("Cross-prediction RMSE (log space):")
print(f"  theta_conv on conventional:  {rmse(conv, th_conv):.4f}")
print(f"  theta_conv on hydride:       {rmse(hyd,  th_conv):.4f}   <- cross")
print(f"  theta_hyd  on hydride:       {rmse(hyd,  th_hyd):.4f}")
print(f"  theta_hyd  on conventional:  {rmse(conv, th_hyd):.4f}   <- cross")
print(f"  theta_all  on everything:    {rmse(data, th_all):.4f}")

# Falsifier: if cross-RMSE is only ~10% worse than within-RMSE, one theta is OK.
def ratio(w_in, c_out):
    return c_out / w_in

print("\nCross/within RMSE ratio (higher = more distinct):")
r_conv_on_hyd = rmse(hyd,  th_conv) / rmse(hyd,  th_hyd)
r_hyd_on_conv = rmse(conv, th_hyd)  / rmse(conv, th_conv)
print(f"  theta_conv mispredicted hydride by {r_conv_on_hyd:.2f}x its own noise")
print(f"  theta_hyd mispredicted conventional by {r_hyd_on_conv:.2f}x its own noise")
print()
if r_conv_on_hyd > 1.5 and r_hyd_on_conv > 1.5:
    print("VERDICT: cross-prediction fails by >50% in both directions.")
    print("  theta is NOT exchangeable between classes -> two regimes are real.")
elif r_conv_on_hyd < 1.2 and r_hyd_on_conv < 1.2:
    print("VERDICT: cross-prediction works. ONE theta might suffice.")
else:
    print("VERDICT: mixed. Check T34.")
