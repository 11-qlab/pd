"""T27: The hydride c_A could be physical (second pairing channel) or an artifact
of DFT lambda / omega_log being systematically biased for hydrides.
The two hypotheses predict OPPOSITE correlations with source-level DFT method.

If c_A = physical second channel:
  - c_A should be independent of DFT exchange-correlation functional
  - c_A should survive when lambda comes from measured (not DFT) values
  - c_A should correlate with hydride chemistry (H content), not with method

If c_A = DFT artifact:
  - c_A should differ between PBE/PBEsol/LDA/SCAN sources
  - c_A should be near zero for experimentally-derived lambda
  - c_A should correlate with lambda-computation method

This script separates hydride rows by lambda source where possible."""
import csv, numpy as np

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def classify_physics(tc, wlog):
    if tc > 50 and wlog > 500:  return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

# Guess lambda-source category from source string and row metadata
def lambda_source(r):
    src = r.get("source", "").lower()
    method = r.get("method", "").lower() if "method" in r else ""
    if "eliashberg" in src and "calculated" in src: return "dft_eliashberg"
    if "eliashberg" in src and "hydrides" in src:   return "dft_hydride_eliashberg"
    if "seed:" in src:                              return "seed_dft"
    return "unknown"

rows = list(csv.DictReader(open("audit/experimental.csv")))
data = []
for r in rows:
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
    tc_ad = ad(lam, wl, mu)
    if tc_ad <= 0 or tc <= 0: continue
    c = classify_physics(tc, wl)
    if c != "hydride_like": continue
    data.append(dict(lam=lam, wl=wl, tc=tc, tc_ad=tc_ad,
                     extra=tc - tc_ad, src=r["source"],
                     lam_src=lambda_source(r)))

print("Hydride Tc_extra by lambda source:")
print(f"{'source group':22s} {'n':>4s} {'<extra>':>10s} {'sd':>8s} {'<lam>':>7s} {'<wlog>':>8s}")
groups = {}
for d in data: groups.setdefault(d["lam_src"], []).append(d)
for g, items in sorted(groups.items()):
    ex = np.array([it["extra"] for it in items])
    lam = np.array([it["lam"] for it in items])
    wl  = np.array([it["wl"] for it in items])
    print(f"{g:22s} {len(items):4d} {ex.mean():+10.2f} {ex.std():8.2f} {lam.mean():7.2f} {wl.mean():8.0f}")

# If c_A is physical, its mean is similar across methods (within sampling error)
# If c_A is DFT artifact, it differs between methods with same source
print("\nPer-source breakdown within each lambda-source group:")
print(f"{'source':32s} {'lam_src':22s} {'n':>3s} {'<extra>':>10s} {'sd':>8s}")
for src in sorted(set(d["src"] for d in data)):
    sub = [d for d in data if d["src"] == src]
    ex = np.array([it["extra"] for it in sub])
    print(f"{src[:32]:32s} {sub[0]['lam_src']:22s} {len(sub):3d} {ex.mean():+10.2f} {ex.std():8.2f}")

# Falsification criterion
print("\n=== Falsification criterion ===")
print("If c_A is a physical second channel:")
print("  - means across lambda-source groups should agree within sampling error")
print("If c_A is a DFT artifact:")
print("  - means should differ by lambda-source method")
print()
ex_by_grp = {g: np.array([it["extra"] for it in items]) for g, items in groups.items()}
for g, arr in ex_by_grp.items():
    if len(arr) > 5:
        sem = arr.std() / np.sqrt(len(arr))
        print(f"  {g:22s}  mean={arr.mean():+9.2f} ± {sem:7.2f} (SEM)")
