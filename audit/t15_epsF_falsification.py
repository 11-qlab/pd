"""T15: If correction scales as (omega_0/eps_F)^n, the ratio of
hydride-to-conventional correction amplitudes is predicted at ~10^n,
where 10 is the typical eps_F ratio between hydride (0.5 eV) and
conventional (5 eV) metals. Test which n matches; if none, vertex
mechanism is falsified."""
import csv, numpy as np
from scipy import optimize

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def invert(l, w, m, tc):
    if tc <= 0: return np.nan
    r = optimize.minimize_scalar(lambda le: (ad(le,w,m)-tc)**2,
                                  bounds=(0.05,20), method="bounded")
    return r.x if r.success else np.nan

def classify(src):
    s = src.lower()
    hydride_kw = ["hydride","h3s","lah","yh","h2s","h2","ceh","thh","superhydride",
                  "im3m","fmmm","p63","sulfur","phosphine","gpa","im-3m"]
    for k in hydride_kw:
        if k in s: return "hydride"
    if "eliashberg" in s: return "eliashberg_calc"
    return "conventional"

def c2_for(subset):
    if len(subset) < 5: return None, None
    lam = np.array([float(r["lambda"]) for r in subset])
    wlog = np.array([float(r["omega_log"]) for r in subset])
    mu = np.array([float(r["mu_star"]) for r in subset])
    tc = np.array([float(r["Tc_K"]) for r in subset])
    tc_ad = np.array([ad(l,w,m) for l,w,m in zip(lam,wlog,mu)])
    mk = np.isfinite(tc_ad) & (tc_ad > 0) & (tc > 0)
    lam, wlog, mu, tc = lam[mk], wlog[mk], mu[mk], tc[mk]
    le = np.array([invert(l,w,m,t) for l,w,m,t in zip(lam,wlog,mu,tc)])
    dl = le - lam
    m2 = np.isfinite(dl) & (lam > 0.4) & (lam < 4.5) & (np.abs(dl) < 5)
    if m2.sum() < 5: return None, None
    c2 = np.sum(dl[m2] * lam[m2]**2) / np.sum(lam[m2]**4)
    return c2, wlog[m2].mean()

rows = list(csv.DictReader(open("audit/experimental.csv")))
hyd  = [r for r in rows if classify(r["source"]) == "hydride"]
conv = [r for r in rows if classify(r["source"]) == "conventional"]

c2_h, w_h = c2_for(hyd)
c2_c, w_c = c2_for(conv)
print(f"Hydride rows:      n={len(hyd):4d}  <omega_log>={w_h if w_h else float('nan'):.1f} K  c2={c2_h:+.4f}")
print(f"Conventional rows: n={len(conv):4d}  <omega_log>={w_c if w_c else float('nan'):.1f} K  c2={c2_c:+.4f}")

if c2_h is None or c2_c is None or c2_c <= 0:
    print("\nVERDICT: insufficient data to falsify vertex scaling.")
else:
    ratio = c2_h / c2_c
    print(f"\nObserved c2 ratio (hydride/conventional) = {ratio:.2f}")
    eps_ratio = 10.0
    print(f"Assumed epsilon_F ratio (conv/hyd) ≈ {eps_ratio:.0f}")
    print(f"{'n':>3s} {'predicted':>12s} {'observed':>12s} {'log10 mismatch':>16s} {'verdict':>12s}")
    for n in [1, 2, 3]:
        pred = eps_ratio ** n
        mismatch = abs(np.log10(ratio) - np.log10(pred))
        verdict = "MATCH" if mismatch < 0.5 else ("MARGINAL" if mismatch < 1.0 else "MISMATCH")
        print(f"{n:3d} {pred:12.1f} {ratio:12.2f} {mismatch:16.2f} {verdict:>12s}")

    if w_c and w_h:
        print(f"\nomega_log ratio (conv/hyd) = {w_c/w_h:.2f}")
        print("  Note: hydride omega_log is HIGHER, so 1/omega_log scaling")
        print("  would predict SMALLER hydride correction. The vertex mechanism")
        print("  requires the OPPOSITE. This is a clean directional test.")

    rng = np.random.default_rng(11)
    if len(hyd) >= 10:
        vals = []
        for _ in range(300):
            idx = rng.integers(0, len(hyd), len(hyd))
            c, _ = c2_for([hyd[i] for i in idx])
            if c is not None: vals.append(c)
        if vals:
            print(f"\nHydride c2 bootstrap: median={np.median(vals):+.4f}  "
                  f"16-84%=[{np.percentile(vals,16):+.4f}, {np.percentile(vals,84):+.4f}]")
