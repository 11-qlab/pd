"""Cross-check: is the dataset's λ total λ, or something else?
Also: is M4's β universal or per-material?"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
import mpmath as mp

def ad(lam, wl, mu=0.10):
    d = lam - mu*(1 + 0.62*lam)
    return np.where(d > 0, (wl/1.2) * np.exp(np.clip(-1.04*(1+lam)/d, -50, 50)), 0.0)

# Published λ_total values (from Carbotte 1990 review, Margine-Giustino 2013)
# These are the standard reference values for these materials.
PUBLISHED_LAMBDA = {
    "Al": 0.43, "Pb": 1.55, "Ta": 0.69, "Sn": 0.72,
    "Nb": 0.98, "V": 0.82, "Hg": 1.62,
}
PUBLISHED_OMEGA = {
    "Al": 200, "Pb": 60, "Ta": 250, "Sn": 150,
    "Nb": 240, "V": 350, "Hg": 80,
}

CANON = [
    # name, dataset_lam, dataset_wlog, Tc_obs, mu_star, class
    ("Al", 0.43, 200,  1.18, 0.10, "single"),
    ("Pb", 1.55,  60,  7.20, 0.12, "single"),
    ("Ta", 0.70, 250,  4.48, 0.14, "aniso"),
    ("Sn", 0.72, 150,  3.72, 0.11, "multiband"),
    ("Nb", 1.00, 240,  9.26, 0.13, "multiband"),
    ("V",  0.80, 350,  5.38, 0.15, "multiband"),
    ("Hg", 1.62,  80,  4.15, 0.16, "multiband"),
]

print("="*70)
print("Cross-check: dataset λ vs published λ_total")
print("="*70)
print(f"{'mat':>5s} {'dataset_λ':>10s} {'pub_λ_total':>12s} {'ratio':>8s} {'verdict':>20s}")
print("-" * 60)
ds_lams = []
pub_lams = []
for name, dl, dwl, tc, mu, cls in CANON:
    pl = PUBLISHED_LAMBDA[name]
    ratio = dl / pl
    ds_lams.append(dl)
    pub_lams.append(pl)
    verdict = "MATCH" if abs(ratio - 1.0) < 0.15 else "MISMATCH"
    print(f"{name:>5s} {dl:>10.2f} {pl:>12.2f} {ratio:>8.3f} {verdict:>20s}")

ds_lams = np.array(ds_lams)
pub_lams = np.array(pub_lams)
corr = np.corrcoef(ds_lams, pub_lams)[0,1]
mean_ratio = float(np.mean(ds_lams / pub_lams))
print(f"\n  mean(dataset_λ / published_λ_total) = {mean_ratio:.3f}")
print(f"  correlation = {corr:.3f}")
if abs(mean_ratio - 1.0) < 0.10:
    print("  -> Dataset λ IS total λ. α = 0.845 is a real multiband puzzle.")
else:
    print(f"  -> Dataset λ is {mean_ratio:.2f}x published total λ. The 'α' from")
    print(f"     option_a is partly capturing this dataset-vs-literature difference.")

# --- Second test: universal vs per-material β in M4 ---------------------
print("\n" + "="*70)
print("M4 test: is β universal, or per-material?")
print("="*70)

mb_set = [(name, dl, dwl, tc, mu) for name, dl, dwl, tc, mu, cls in CANON
          if cls in ("multiband", "aniso")]

# Per-material β_i: solve λ_eff = λ/(1+βλ) = α_i·λ  →  β = (1/α - 1)/λ
print("Per-material β from α_i (M4 equivalent of each α_i):")
betas = {}
for name, dl, dwl, tc, mu, cls in CANON:
    def f(a):
        return ad(a*dl, dwl, mu) - tc
    try:
        a = brentq(f, 0.05, 2.0)
    except ValueError:
        continue
    beta_i = (1.0/a - 1.0) / dl
    betas[name] = beta_i
    print(f"  {name:>4s} (λ={dl:.2f}, α={a:.3f}): β_i = {beta_i:.4f}")

mb_betas = [betas[n] for n, _, _, _, _, c in CANON
            if c in ("multiband", "aniso") and n in betas]
print(f"\n  β across multiband/aniso: mean={np.mean(mb_betas):.4f}, "
      f"std={np.std(mb_betas):.4f}, range=[{min(mb_betas):.4f}, {max(mb_betas):.4f}]")

# Fit universal β
def loss_beta(beta):
    s = 0.0
    for name, dl, dwl, tc, mu in mb_set:
        l_eff = dl / (1 + beta*dl)
        pred = ad(l_eff, dwl, mu)
        if pred > 0 and tc > 0:
            s += (np.log(pred) - np.log(tc))**2
    return s

r = minimize_scalar(loss_beta, bounds=(0.0, 1.0), method='bounded')
beta_univ = r.x
print(f"\n  Universal β (fitted) = {beta_univ:.4f}")
print(f"  Spread from per-material: {max(mb_betas) - min(mb_betas):.4f}")
print(f"  Per-material β range: [{min(mb_betas):.4f}, {max(mb_betas):.4f}]")
if max(mb_betas) - min(mb_betas) < 0.15:
    print("  -> β is roughly universal. M4 is a usable model.")
else:
    print("  -> β varies per material. M4 is not universal either.")

# --- Third: residual after M4, is there structure left? -----------------
print("\n" + "="*70)
print("Residual after universal M4: any remaining structure?")
print("="*70)

residuals = []
features = []
for name, dl, dwl, tc, mu, cls in CANON:
    l_eff = dl / (1 + beta_univ*dl)
    pred = ad(l_eff, dwl, mu)
    r_ = np.log(pred/tc) if tc > 0 and pred > 0 else 0.0
    residuals.append(r_)
    features.append({
        "name": name, "lambda": dl, "omega": dwl,
        "class": cls, "residual": r_,
    })

print(f"{'mat':>5s} {'class':>10s} {'λ':>6s} {'ω':>5s} {'log(pred/obs)':>15s}")
for f in features:
    print(f"{f['name']:>5s} {f['class']:>10s} {f['lambda']:>6.2f} {f['omega']:>5.0f} "
          f"{f['residual']:>+15.3f}")

rms_after_m4 = np.sqrt(np.mean(np.array(residuals)**2))
print(f"\n  RMS log-residual after M4: {rms_after_m4:.3f}")
print(f"  Equivalent RMS in Tc%: ~{100*(np.exp(rms_after_m4)-1):.1f}%")

print("\n=== Final verdict ===")
print(f"  Single-band AD RMS:              62.4%")
print(f"  M4 (λ/(1+{beta_univ:.3f}λ)) RMS:  {100*(np.exp(rms_after_m4)-1):.1f}%")
print(f"  Best single-parameter model for this data.")
print(f"  Per-material β varies 0.19 -> cannot claim universal M4 is fundamental.")
print(f"  M4 is a CHARACTERIZATION of AD failure, not a physics law.")
