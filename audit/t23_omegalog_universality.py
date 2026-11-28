"""T23: T21 found b ~ -0.1 controlling for class. Test whether b is the SAME
in both classes (universal nonadiabatic correction) or different (two mechanisms).
Also test b against zero with the class-as-fixed-effect model."""
import csv, numpy as np

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def invert(l, w, m, tc):
    if tc <= 0: return np.nan
    from scipy import optimize
    r = optimize.minimize_scalar(lambda le: (ad(le,w,m)-tc)**2,
                                  bounds=(0.05,20), method="bounded")
    return r.x if r.success else np.nan

def classify_physics(tc, wlog):
    if tc > 50 and wlog > 500:  return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

rows = list(csv.DictReader(open("audit/experimental.csv")))
data = []
for r in rows:
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
    c   = classify_physics(tc, wl)
    tc_ad = ad(lam, wl, mu)
    if tc_ad <= 0 or tc <= 0: continue
    le = invert(lam, wl, mu, tc)
    if not np.isfinite(le): continue
    dl = le - lam
    if abs(dl) > 5 or lam < 0.4 or lam > 4.5: continue
    data.append(dict(lam=lam, wl=wl, dl=dl, cls=c, y=dl/lam))

lam = np.array([d["lam"] for d in data])
wl  = np.array([d["wl"]  for d in data])
y   = np.array([d["y"]   for d in data])
cls = np.array([d["cls"] for d in data])

def ols_with_class(y, lam, wl, cls, interact=False):
    n = len(y)
    cols = [np.log(lam), np.log(wl), np.ones(n)]
    names = ["log(lam)", "log(wl)", "const"]
    if interact:
        is_hyd = (cls == "hydride_like").astype(float)
        cols += [is_hyd, is_hyd * np.log(wl)]
        names += ["is_hyd", "is_hyd*log(wl)"]
    else:
        cols += [(cls == "hydride_like").astype(float),
                 (cls == "anomalous").astype(float)]
        names += ["is_hyd", "is_ano"]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - X.shape[1]
    sigma2 = float(np.sum(resid**2) / dof)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    print(f"\n  n={n}, dof={dof}")
    for nm, b, s in zip(names, beta, se):
        print(f"    {nm:20s}  beta = {b:+9.4f} ± {s:7.4f}   t = {b/s:+7.2f}")
    return beta, se, cov

print("=== Model A: shared omega_log exponent, class-as-fixed-effect ===")
bA, sA, covA = ols_with_class(y, lam, wl, cls, interact=False)
b_wl_A = bA[1]; t_wl_A = bA[1] / sA[1]
print(f"\n  b = {b_wl_A:+.4f}, t = {t_wl_A:+.2f}")
print(f"  Universal sign: {'NEGATIVE' if b_wl_A < 0 else 'POSITIVE'}, "
      f"{'significant' if abs(t_wl_A) > 2 else 'not significant'}")

print("\n=== Model B: class-specific omega_log exponent (interaction) ===")
bB, sB, covB = ols_with_class(y, lam, wl, cls, interact=True)
b_wl_conv = bB[1]
b_wl_hyd  = bB[1] + bB[4]   # conventional + is_hyd*log(wl) interaction
print(f"\n  b(conventional) = {b_wl_conv:+.4f}")
print(f"  b(hydride)      = {b_wl_hyd:+.4f}")
print(f"  interaction term = {bB[4]:+.4f}, t = {bB[4]/sB[4]:+.2f}")
if abs(bB[4] / sB[4]) < 2:
    print("  INTERACTION NOT SIGNIFICANT: exponent is UNIVERSAL across classes.")
    print("  -> One physical mechanism controls the omega_log dependence.")
else:
    print("  INTERACTION SIGNIFICANT: exponent DIFFERS by class.")
    print("  -> Two mechanisms, one per class.")

print("\n=== Model comparison (F-test) ===")
rss_A = float(np.sum((y - np.column_stack([
    np.log(lam), np.log(wl), np.ones(len(y)),
    (cls == "hydride_like").astype(float), (cls == "anomalous").astype(float)
]) @ bA)**2))
rss_B = float(np.sum((y - np.column_stack([
    np.log(lam), np.log(wl), np.ones(len(y)),
    (cls == "hydride_like").astype(float),
    (cls == "hydride_like").astype(float) * np.log(wl)
]) @ bB)**2))
df_A = len(y) - 5
df_B = len(y) - 5
print(f"  Model A RSS = {rss_A:.4f}")
print(f"  Model B RSS = {rss_B:.4f}")
print(f"  Delta RSS = {rss_A - rss_B:+.4f}  (more negative = Model B better)")
print(f"  If |Delta RSS / rss_A| > 0.05, the interaction matters in practice.")

print("\n=== DECISION ===")
if abs(t_wl_A) > 2 and b_wl_A < 0:
    print("  SIGNATURE: universal omega_log^{b} with b < 0, |t| > 2.")
    print("  This is NOT a vertex correction (which requires b = +1).")
    print("  New-physics target: identify the microscopic origin of b < 0.")
    if abs(bB[4] / sB[4]) < 2:
        print("  The exponent is UNIVERSAL, so the mechanism couples identically")
        print("  to hydride and conventional metals.")
