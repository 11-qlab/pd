"""T29: After refitting mu* to Morel-Anderson, is any residual left?
If residual -> 0: no new physics. If residual stays: new physics = the rest."""
import csv, numpy as np
from scipy import optimize

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def invert_mu(lam, wlog, tc):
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
    lam = float(r["lambda"]); wl = float(r["omega_log"]); tc = float(r["Tc_K"])
    mr = invert_mu(lam, wl, tc)
    if not np.isfinite(mr): continue
    data.append(dict(lam=lam, wl=wl, tc=tc, mu_req=mr, cls=classify(tc, wl)))

wl = np.array([d["wl"] for d in data])
mr = np.array([d["mu_req"] for d in data])

def ma_mu(params, wl):
    mu_bare, log_epsF = params
    return mu_bare / (1 + mu_bare*(log_epsF - np.log(wl)))

def loss(p): return float(np.sum((mr - ma_mu(p, wl))**2))
res = optimize.minimize(loss, [0.5, np.log(10*11600)], method="Nelder-Mead")
mu_bare, log_epsF = res.x
epsF_eV = np.exp(log_epsF)/11600.0
print(f"Global MA fit (excluding seed:1890260): mu_bare={mu_bare:.3f}, eps_F={epsF_eV:.2f} eV")

print(f"\n{'class':14s} {'n':>4s} {'<Tc_extra_raw>':>14s} {'<Tc_extra_MA>':>14s} {'sd_MA':>8s} {'<rel_MA>':>9s}")
for cname in ["conventional", "hydride_like"]:
    sub = [d for d in data if d["cls"] == cname]
    if len(sub) < 5: continue
    ex_raw = np.array([d["tc"] - ad(d["lam"], d["wl"], 0.10) for d in sub])
    ex_ma  = np.array([d["tc"] - ad(d["lam"], d["wl"], ma_mu(res.x, d["wl"])) for d in sub])
    rel    = ex_ma / np.array([d["tc"] for d in sub])
    print(f"{cname:14s} {len(sub):4d} {ex_raw.mean():+14.2f} {ex_ma.mean():+14.2f} "
          f"{ex_ma.std():8.2f} {rel.mean():+9.3f}")

print("\n=== Residual structure after Morel-Anderson ===")
print("If sd_MA / sd_raw << 1: MA absorbs the signal -> no new physics.")
print("If sd_MA ~ sd_raw:      MA does NOT absorb -> residual IS the new physics.")

# Look at residual after MA as function of lambda, omega_log, class
ex_ma = np.array([d["tc"] - ad(d["lam"], d["wl"], ma_mu(res.x, d["wl"])) for d in data])
rel_ma = ex_ma / np.array([d["tc"] for d in data])
print("\nRemaining structure in relative residual after MA correction:")
import scipy.stats as st
for xname, x in [("ln(lambda)", np.log([d["lam"] for d in data])),
                  ("ln(omega_log)", np.log([d["wl"] for d in data]))]:
    s, i, r, p, se = st.linregress(x, rel_ma)
    print(f"  {xname:15s}  slope = {s:+9.4f} ± {se:.4f}  (t={s/se:+.2f})  R2 = {r**2:.3f}")
    if abs(s/se) < 2:
        print(f"    -> no residual dependence on {xname}")
    else:
        print(f"    -> residual STILL depends on {xname}. More physics remains.")
