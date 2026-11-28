"""T34: Invert AD for theta_required(row). If the distribution is BIMODAL by
class, the two-regime model is confirmed. If unimodal, one function of
(lam, omega_log) might explain theta -> single-band AD salvageable."""
import csv, numpy as np

def classify(tc, wlog):
    if tc > 50 and wlog > 500: return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

def theta_req(lam, wl, mu, tc, cexp=1.04):
    d = lam - mu*(1+0.62*lam)
    if d <= 0 or tc <= 0 or wl <= 0: return np.nan
    expo = np.exp(np.clip(-cexp*(1+lam)/d, -50, 50))
    return wl * expo / tc

rows = list(csv.DictReader(open("audit/experimental.csv")))
data = []
for r in rows:
    if r["source"] == "seed:1890260": continue
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
    if lam <= 0 or wl <= 0 or tc <= 0: continue
    th = theta_req(lam, wl, mu, tc)
    if not np.isfinite(th) or th < 0.1 or th > 10: continue
    data.append(dict(th=th, lam=lam, wl=wl, tc=tc, cls=classify(tc, wl)))

print(f"Rows with valid theta_required: n={len(data)}\n")

for c in ["conventional", "hydride_like", "anomalous"]:
    sub = [d["th"] for d in data if d["cls"] == c]
    if len(sub) < 5: continue
    arr = np.array(sub)
    print(f"{c:14s}  n={len(arr):3d}  mean={arr.mean():.3f}  median={np.median(arr):.3f}  "
          f"sd={arr.std():.3f}  10/50/90 = "
          f"{np.percentile(arr,10):.2f}/{np.percentile(arr,50):.2f}/{np.percentile(arr,90):.2f}")

# Bimodality: overlap between classes
conv = np.array([d["th"] for d in data if d["cls"] == "conventional"])
hyd  = np.array([d["th"] for d in data if d["cls"] == "hydride_like"])
if len(conv) > 5 and len(hyd) > 5:
    # overlap coefficient = fraction of hydride inside conventional range and v.v.
    conv_lo, conv_hi = np.percentile(conv, [5, 95])
    hyd_lo,  hyd_hi  = np.percentile(hyd,  [5, 95])
    overlap_lo = max(conv_lo, hyd_lo)
    overlap_hi = min(conv_hi, hyd_hi)
    if overlap_hi > overlap_lo:
        overlap_width = overlap_hi - overlap_lo
        total_width = max(conv_hi, hyd_hi) - min(conv_lo, hyd_lo)
        overlap_frac = overlap_width / total_width
        print(f"\n5-95% theta ranges:")
        print(f"  conventional: [{conv_lo:.2f}, {conv_hi:.2f}]")
        print(f"  hydride:      [{hyd_lo:.2f}, {hyd_hi:.2f}]")
        print(f"  overlap fraction = {overlap_frac:.2f}")
        if overlap_frac < 0.15:
            print("VERDICT: theta_required is BIMODAL. Two regimes confirmed.")
            print("  Single-band AD with universal theta cannot reconcile these.")
        elif overlap_frac > 0.5:
            print("VERDICT: theta_required is UNIMODAL. One-regime AD might survive.")
            print("  The class-mean difference is just sampling noise.")
        else:
            print(f"VERDICT: intermediate overlap ({overlap_frac:.2f}). Weak evidence for two regimes.")

# Also test: does theta_required correlate with lambda or omega_log WITHIN class?
print("\nWithin-class theta_required dependence:")
import scipy.stats as st
for c in ["conventional", "hydride_like"]:
    sub = [d for d in data if d["cls"] == c]
    if len(sub) < 10: continue
    th = np.array([d["th"] for d in sub])
    lam = np.array([d["lam"] for d in sub])
    wl  = np.array([d["wl"] for d in sub])
    s1, _, r1, _, se1 = st.linregress(lam, th)
    s2, _, r2, _, se2 = st.linregress(np.log(wl), th)
    print(f"  [{c}]  dtheta/dlam = {s1:+.4f} (t={s1/se1:+.2f})   "
          f"dtheta/dln(wl) = {s2:+.4f} (t={s2/se2:+.2f})")
    if abs(s1/se1) > 2 or abs(s2/se2) > 2:
        print(f"    -> theta VARIES with lam or omega_log inside class. "
              f"Single-value-per-class may be insufficient.")
