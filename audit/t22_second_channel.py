"""T22: Test the second-channel hypothesis.
If Tc has an additive second channel with fixed amplitude, then
Tc_extra = Tc_obs - Tc_AD is CONSTANT across materials (same sign, ~same value).
Vertex (p=1) predicts Tc_extra grows with lambda. p=3 predicts strong lambda growth.
Constant Tc_extra -> second channel with material-independent coupling."""
import csv, numpy as np
from scipy import stats

def ad(l, w, m):
    d = l - m*(1+0.62*l)
    return 0.0 if d <= 0 else (w/1.2)*np.exp(np.clip(-1.04*(1+l)/d, -50, 50))

def classify_physics(tc, wlog):
    if tc > 50 and wlog > 500:  return "hydride_like"
    if tc < 50 and wlog < 700:  return "conventional"
    return "anomalous"

rows = list(csv.DictReader(open("audit/experimental.csv")))
buckets = {}
for r in rows:
    lam = float(r["lambda"]); wl = float(r["omega_log"])
    mu  = float(r["mu_star"]); tc = float(r["Tc_K"])
    c   = classify_physics(tc, wl)
    tc_ad = ad(lam, wl, mu)
    if tc_ad > 0 and tc > 0:
        buckets.setdefault(c, []).append(dict(lam=lam, wl=wl, mu=mu, tc=tc,
                                              tc_ad=tc_ad, src=r["source"],
                                              tc_extra=tc - tc_ad))

print(f"{'class':14s} {'n':>4s} {'<Tc_extra>':>12s} {'sd(Tc_extra)':>14s} "
      f"{'<dTc_extra/Tc>':>16s} {'sd':>8s}")
for c, items in sorted(buckets.items()):
    if len(items) < 5: continue
    te = np.array([it["tc_extra"] for it in items])
    tr = np.array([it["tc_extra"]/it["tc"] for it in items])
    print(f"{c:14s} {len(items):4d} {te.mean():+12.2f} {te.std():14.2f} "
          f"{tr.mean():+16.4f} {tr.std():8.4f}")

print("\n=== Test: is Tc_extra constant within class? ===")
print("If cv = sd/|mean| << 1, the second channel is constant-amplitude.")
for c, items in sorted(buckets.items()):
    if len(items) < 5: continue
    te = np.array([it["tc_extra"] for it in items])
    cv = te.std() / abs(te.mean()) if abs(te.mean()) > 0 else float("nan")
    print(f"  {c:14s} cv(Tc_extra) = {cv:.3f}  {'CONSTANT' if cv < 0.5 else 'NOT CONSTANT'}")

print("\n=== Test: is Tc_extra correlated with lambda? ===")
print("Flat -> constant second channel. Rising with lambda -> power-law channel.")
print(f"{'class':14s} {'slope(dTc_extra/dlam)':>24s} {'se':>8s} {'r2':>7s} {'verdict':>14s}")
for c, items in sorted(buckets.items()):
    if len(items) < 10: continue
    lam = np.array([it["lam"] for it in items])
    te  = np.array([it["tc_extra"] for it in items])
    s, i, r, p, se = stats.linregress(lam, te)
    if abs(s) < 1.0 and abs(te.mean()) > 2.0:
        verdict = "CONSTANT"
    elif s > 0 and s/se > 2:
        verdict = "POWER-LAW"
    else:
        verdict = "MIXED/NOISE"
    print(f"{c:14s} {s:+24.3f} {se:8.3f} {r**2:7.3f} {verdict:>14s}")

print("\n=== Same test per (class, source) sub-bucket ===")
print("If Tc_extra is constant WITHIN a source but different ACROSS sources, the")
print("second channel couples to the material family, not universally.")
sub = {}
for c, items in buckets.items():
    for it in items:
        sub.setdefault((c, it["src"]), []).append(it)
for (c, src), items in sorted(sub.items()):
    if len(items) < 3: continue
    te = np.array([it["tc_extra"] for it in items])
    lam = np.array([it["lam"] for it in items])
    print(f"  {c:14s} {src[:30]:30s}  n={len(items):3d}  "
          f"<Tc_extra>={te.mean():+8.2f}  sd={te.std():7.2f}  <lam>={lam.mean():.2f}")
