"""T45: If theta_eff(lam) is DFT systematics, then directly:
delta_Tc(lambda) = Tc_DFT - Tc_obs, plotted as function of lambda, should
show a systematic pattern (DFT over/under-predicts systematically with lam).
This is the publishable finding -- DFT is biased as a function of coupling strength."""
import csv, numpy as np
from scipy import stats

def classify_tc_type(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def classify_source_method(src):
    s = src.lower()
    if s in ("eliashberg_calculated","eliashberg_ad29"): return "DFT"
    if s == "eliashberg_literature":  return "EXP"
    if s == "eliashberg_hydrides":    return "MIXED_hydride"
    if s.startswith("seed:adv_mat"):  return "MIXED_adv"
    if s.startswith("seed:s41467"):   return "EXP"
    return "ANOMALOUS"

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2) * np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

# Load with DFT flag
data = []
for r in csv.DictReader(open("audit/experimental.csv")):
    method = classify_source_method(r["source"])
    if method == "ANOMALOUS": continue
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu = float(r["mu_star"]); tc = float(r["Tc_K"])
    if lam <= 0 or wl <= 0 or tc <= 0: continue
    cls = classify_tc_type(tc, wl)
    if cls == "anomalous": continue
    tc_ad = ad(lam, wl, mu)
    if tc_ad <= 0: continue
    data.append(dict(lam=lam, wl=wl, tc=tc, tc_ad=tc_ad,
                     is_dft=(method == "DFT"), cls=cls, src=r["source"]))

print(f"Total clean: n={len(data)}")
print(f"  DFT rows: {sum(1 for d in data if d['is_dft'])}")
print(f"  Non-DFT rows: {sum(1 for d in data if not d['is_dft'])}\n")

# Baseline: what does AD predict vs what does each row say
# We don't have matched DFT-vs-experimental pairs in this dataset.
# But we can measure: in DFT rows, how far is Tc_obs from Tc_AD(DFT params)?
# In non-DFT rows, same. If DFT rows deviate MORE from AD than non-DFT rows,
# that's evidence of DFT-specific Tc bias.

print("=== AD residual (log Tc_obs/Tc_AD) by DFT vs non-DFT ===")
for flag_name, subset in [("DFT", [d for d in data if d["is_dft"]]),
                          ("non-DFT", [d for d in data if not d["is_dft"]])]:
    if len(subset) < 5: continue
    ratios = np.array([d["tc"]/d["tc_ad"] for d in subset])
    log_r = np.log(ratios)
    print(f"  {flag_name:8s} n={len(subset):4d}  <log(Tc/Tc_AD)> = {log_r.mean():+.4f}  "
          f"sd = {log_r.std():.4f}")

# Statistical comparison
from scipy import stats
dft_r = np.log(np.array([d["tc"]/d["tc_ad"] for d in data if d["is_dft"]]))
non_r = np.log(np.array([d["tc"]/d["tc_ad"] for d in data if not d["is_dft"]]))
if len(dft_r) > 5 and len(non_r) > 5:
    t, p = stats.ttest_ind(dft_r, non_r, equal_var=False)
    print(f"\n  Welch t-test DFT vs non-DFT:  t={t:+.3f}  p={p:.4f}")
    if p < 0.05:
        print("  -> DFT rows differ significantly from non-DFT.")
        print("     theta_eff(lam) may be capturing this DFT offset.")

# The lam-resolved bias: does log(Tc_obs/Tc_AD) grow with lam in DFT rows?
print("\n=== Is AD residual correlated with lambda? (by method) ===")
print(f"{'class':14s} {'n':>4s} {'slope':>10s} {'se':>7s} {'R2':>6s} {'verdict':>14s}")
for flag_name, subset in [("DFT", [d for d in data if d["is_dft"]]),
                          ("non-DFT", [d for d in data if not d["is_dft"]])]:
    if len(subset) < 10: continue
    lam = np.array([d["lam"] for d in subset])
    lr  = np.log(np.array([d["tc"]/d["tc_ad"] for d in subset]))
    s, i, r, p, se = stats.linregress(lam, lr)
    verdict = ("STRONG" if abs(s/se) > 3 else
               ("weak" if abs(s/se) > 1.5 else "none"))
    print(f"{flag_name:14s} {len(subset):4d} {s:+10.4f} {se:7.4f} {r**2:6.3f} {verdict:>14s}")

# Key: is the fit theta_eff(lam) just capturing DFT-specific lam bias?
print("\n=== Does theta_eff(lam) work on non-DFT rows alone? ===")
from scipy import optimize

def fit_line(subset):
    def loss(x):
        th0, A = x
        s = 0.0
        for d in subset:
            th = th0 + A*d["lam"]
            if th <= 0.1: return 1e10
            pred = (d["wl"]/th)*np.exp(np.clip(-1.04*(1+d["lam"])/
                   (d["lam"]-d["mu_star_bug"]*(1+0.62*d["lam"]))
                   if d["lam"]-d["mu_star_bug"]*(1+0.62*d["lam"]) > 0 else 1e-6, -50, 50))
            if pred > 0: s += (np.log(d["tc"]) - np.log(pred))**2
            else: s += 1e6
        return s
    r = optimize.minimize(loss, [1.3, -0.15], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x, r.fun

# Simpler: fix the bug -- we don't have mu_star_bug. Use direct formula.
def fit_theta_line(subset):
    def loss(x):
        th0, A = x
        s = 0.0
        for d in subset:
            th = th0 + A*d["lam"]
            if th <= 0.1: return 1e10
            d_arg = d["lam"] - 0.1*(1+0.62*d["lam"])
            if d_arg <= 0: s += 1e6; continue
            pred = (d["wl"]/th) * np.exp(np.clip(-1.04*(1+d["lam"])/d_arg, -50, 50))
            s += (np.log(d["tc"]) - np.log(pred))**2
        return s
    r = optimize.minimize(loss, [1.3, -0.15], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    return r.x, r.fun

for flag_name, subset in [("DFT", [d for d in data if d["is_dft"]]),
                          ("non-DFT", [d for d in data if not d["is_dft"]])]:
    if len(subset) < 20: continue
    x, rss = fit_theta_line(subset)
    print(f"  {flag_name:8s} n={len(subset):4d}  theta0={x[0]:.3f}  A={x[1]:+.3f}  RSS={rss:.3f}")

print("\n=== DECISION ===")
print("If theta_eff(lam) only fits DFT rows and not non-DFT rows:")
print("  -> The finding is DFT systematic bias, NOT new Tc physics.")
print("  -> Publishable title: 'Systematic lambda-dependent bias in DFT Tc'")
print("  -> NOT publishable as: 'McMillan prefactor varies with lambda'")
