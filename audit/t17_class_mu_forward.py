"""T17: Forward simulate class-dependent mu* bias.
True mu*_conv and mu*_hyd set; audit with universal mu*=0.10.
Question: does the audit recover conventional-negative, hydride-positive?"""
import csv, numpy as np
from scipy import optimize, stats

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def classify(src):
    s = src.lower()
    for k in ["hydride","h3s","lah","yh","h2s","h2","ceh","thh","superhydride",
              "im3m","fmmm","p63","sulfur","phosphine","gpa","im-3m"]:
        if k in s: return "hydride"
    if "eliashberg" in s: return "eliashberg_calc"
    return "conventional"

rows = list(csv.DictReader(open("audit/experimental.csv")))
conv = [r for r in rows if classify(r["source"]) == "conventional"]
hyd  = [r for r in rows if classify(r["source"]) == "hydride"]

def grab(rs):
    lam = np.array([float(r["lambda"]) for r in rs])
    w   = np.array([float(r["omega_log"]) for r in rs])
    tc  = np.array([float(r["Tc_K"]) for r in rs])
    return lam, w, tc

lam_c, w_c, tc_c = grab(conv)
lam_h, w_h, tc_h = grab(hyd)

def audit_slope(lam, tc_true, tc_obs, mu_audit):
    pred = np.array([ad(l, wi, mu_audit) for l, wi in zip(lam, np.r_[w_c, w_h][:len(lam)] )])
    # simpler: use audit function with same w
    return None

def run_audit(lam, w, tc_true, tc_obs, mu_audit):
    pred = np.array([ad(l, wi, mu_audit) for l, wi in zip(lam, w)])
    mk = (pred > 0) & (tc_obs > 0)
    if mk.sum() < 5: return None
    ratio = tc_obs[mk] / pred[mk]
    s, i, r, p, se = stats.linregress(lam[mk], ratio)
    return s, se, r**2

rng = np.random.default_rng(123)

print("Observed audit (mu*=0.10 universal) reference from T13:")
print("  conventional slope = -0.2425")
print("  hydride      slope = +0.2793\n")

print("Forward simulation: (mu*_conv, mu*_hyd) -> recovered slopes")
print(f"{'mu*_conv':>9s} {'mu*_hyd':>9s} {'conv_slope':>12s} {'hyd_slope':>12s} {'pattern?':>14s}")
for mu_conv, mu_hyd in [(0.10, 0.10), (0.10, 0.13), (0.10, 0.15), (0.10, 0.18),
                        (0.13, 0.10), (0.15, 0.10), (0.18, 0.10),
                        (0.13, 0.15), (0.15, 0.13)]:
    tc_c_true = np.array([ad(l, wi, mu_conv) for l, wi in zip(lam_c, w_c)])
    tc_h_true = np.array([ad(l, wi, mu_hyd)  for l, wi in zip(lam_h, w_h)])
    tc_c_obs = tc_c_true * (1 + rng.normal(0, 0.03, size=len(tc_c_true)))
    tc_h_obs = tc_h_true * (1 + rng.normal(0, 0.03, size=len(tc_h_true)))
    sc = run_audit(lam_c, w_c, tc_c_true, tc_c_obs, 0.10)
    sh = run_audit(lam_h, w_h, tc_h_true, tc_h_obs, 0.10)
    pattern = "conv- hyd+" if (sc and sh and sc[0] < 0 and sh[0] > 0) else "—"
    print(f"{mu_conv:9.3f} {mu_hyd:9.3f} {sc[0]:+12.4f} {sh[0]:+12.4f} {pattern:>14s}")

print("\nInterpretation:")
print("  If (mu_conv < mu_hyd) reproduces (conv-, hyd+):")
print("    the observed pattern is CONSISTENT with mu* calibration offset.")
print("  If (mu_conv = mu_hyd) already gives (conv-, hyd+) from AD alone:")
print("    the class split is intrinsic to AD, not mu* bias or vertex physics.")
print("  If no (mu_conv, mu_hyd) reproduces the signs:")
print("    class-dependent vertex physics is REQUIRED.")
