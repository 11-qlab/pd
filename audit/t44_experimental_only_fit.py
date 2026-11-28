"""T44: Fix the DFT/experiment classifier, then refit theta_eff(lam) on:
  (a) DFT-computed rows only
  (b) experimental rows only
  (c) both
If coefficients match, the fit is universal. If DFT-only fits but experimental
does not (or coefficients differ), theta_eff(lam) is DFT systematics."""
import csv, numpy as np
from scipy import optimize

def classify_tc_type(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def classify_source_method(src):
    """Explicit per-source classification based on file semantics."""
    s = src.lower()
    # Explicit DFT / Eliashberg-computed sources
    if s == "eliashberg_calculated": return "DFT"
    if s == "eliashberg_ad29":       return "DFT"
    # Experimental compilations of Eliashberg fits to measured data
    if s == "eliashberg_literature": return "EXP"
    if s == "eliashberg_hydrides":   return "MIXED_hydride"
    # Paper supplementary files (Adv Mater 2025, Nat Commun 2020)
    if s.startswith("seed:adv_mat"):        return "MIXED_adv"
    if s.startswith("seed:s41467"):         return "EXP"       # Nat Commun paper
    if s.startswith("seed:physrevb"):       return "ANOMALOUS" # flagged T27, excluded
    if s == "seed:1890260":                 return "ANOMALOUS" # flagged T27, excluded
    return "UNKNOWN"

def ad(l, w, m, theta=1.2):
    d = l - m*(1+0.62*l)
    if d <= 0: return 0.0
    return (w/theta) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def load():
    out = []
    for r in csv.DictReader(open("audit/experimental.csv")):
        src = r["source"]
        method = classify_source_method(src)
        if method == "ANOMALOUS": continue
        lam = float(r["lambda"]); wl = float(r["omega_log"])
        mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
        if lam <= 0 or wl <= 0 or tc <= 0: continue
        c = classify_tc_type(tc, wl)
        if c == "anomalous": continue
        out.append(dict(lam=lam, wl=wl, mu=mu, tc=tc, cls=c,
                        src=src, method=method))
    return out

def fit_line(subset):
    def loss(x):
        th0, A = x
        s = 0.0
        for d in subset:
            th = th0 + A*d["lam"]
            if th <= 0.1: return 1e10
            pred = ad(d["lam"], d["wl"], d["mu"], th)
            if pred > 0:
                s += (np.log(d["tc"]) - np.log(pred))**2
            else:
                s += 1e6
        return s
    r = optimize.minimize(loss, [1.3, -0.15], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x, r.fun

def bootstrap_se(subset, B=200):
    if len(subset) < 15: return None
    rng = np.random.default_rng(7)
    th0s, As = [], []
    for _ in range(B):
        idx = rng.integers(0, len(subset), len(subset))
        try:
            x, _ = fit_line([subset[i] for i in idx])
            th0s.append(x[0]); As.append(x[1])
        except Exception: pass
    return np.std(th0s), np.std(As)

def report(label, subset):
    if len(subset) < 10:
        print(f"  {label:24s}  n={len(subset):4d}  -- insufficient --")
        return None
    x, rss = fit_line(subset)
    se = bootstrap_se(subset)
    if se:
        print(f"  {label:24s}  n={len(subset):4d}  theta0={x[0]:.3f}±{se[0]:.3f}  "
              f"A={x[1]:+.3f}±{se[1]:.3f}  RSS={rss:.3f}")
    else:
        print(f"  {label:24s}  n={len(subset):4d}  theta0={x[0]:.3f}  A={x[1]:+.3f}  RSS={rss:.3f}")
    return x

data = load()
print(f"Total clean rows (anomalous excluded): n={len(data)}")
print("\nSource method breakdown:")
from collections import Counter
methods = Counter(d["method"] for d in data)
for m, n in sorted(methods.items()):
    print(f"  {m:20s}  n={n}")

print("\n=== theta_eff(lam) fit by source method ===")
fits = {}
fits["ALL"] = report("ALL", data)
fits["DFT-only"] = report("DFT-only",
    [d for d in data if d["method"] in ("DFT",)])
fits["EXP-only"] = report("EXP-only",
    [d for d in data if d["method"] in ("EXP",)])
fits["DFT + EXP_mixed"] = report("DFT + EXP_mixed",
    [d for d in data if d["method"] in ("DFT", "MIXED_hydride", "MIXED_adv")])
fits["EXP + mixed"] = report("EXP + mixed (all non-DFT)",
    [d for d in data if d["method"] != "DFT"])
fits["EXP + MIXED_adv (pure)"] = report("EXP + MIXED_adv",
    [d for d in data if d["method"] in ("EXP", "MIXED_adv")])

print("\n=== DECISION ===")
dft = fits["DFT-only"]; exp = fits["EXP-only"]
if dft is None or exp is None:
    print("  One class too small. Cannot compare.")
elif abs(dft[0]-exp[0]) < 0.10 and abs(dft[1]-exp[1]) < 0.05:
    print(f"  DFT-only fit (th0={dft[0]:.3f}, A={dft[1]:+.3f}) matches")
    print(f"  EXP-only fit (th0={exp[0]:.3f}, A={exp[1]:+.3f}).")
    print("  -> Correction is UNIVERSAL across methods. Physics survives.")
elif abs(dft[1]-exp[1]) > 0.10:
    print(f"  DFT-only A = {dft[1]:+.3f}")
    print(f"  EXP-only A = {exp[1]:+.3f}")
    print(f"  -> Coefficients DIFFER by {abs(dft[1]-exp[1]):.3f}.")
    print(f"  -> theta_eff(lam) is a DFT SYSTEMATICS description, not physics.")
    print(f"  -> The dataset is DFT-dominated; fit at λ~3 reflects DFT bias, not Tc physics.")
else:
    print("  Ambiguous: coefficients are similar but not identical.")
