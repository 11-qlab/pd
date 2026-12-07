"""NEW RESULT: a detectability bound for numerological claims.

Claim: if a grammar contains N expressions spanning a range S, the null density of
achievable errors near any target is rho = N/S, so
        p(claim) >= rho * delta        (delta = measurement precision)
i.e. the significance of ANY closed-form claim is capped by the size of the search.
Test: (i) is the null exponential (so rho is a single scale)?  (ii) does the bound
reproduce the observed pass rates?
"""
import numpy as np, mpmath as mp, glob, math
mp.mp.dps = 30
TAU = 1.22e-7          # audit tolerance
DELTA = 2.1e-8         # measurement precision of 1/alpha (absolute)
SPAN = 100.0           # search interval

print("(i) IS THE NULL ERROR DISTRIBUTION EXPONENTIAL?")
print(f"  {'cfg':6s} {'n':>6s} {'mean eps':>10s} {'median':>10s} {'median/mean':>12s} {'KS vs exp':>10s} {'KS 5% crit':>10s}")
runs = {}
for f in sorted(glob.glob('null_*.npz') + glob.glob('nulls/null_*.npz')):
    d = np.load(f); cfg = str(d['cfg'])
    runs.setdefault(cfg, []).append(d['err'])
for cfg, parts in runs.items():
    e = np.concatenate(parts); lam = e.mean()
    xs = np.sort(e); n = len(xs)
    cdf = 1 - np.exp(-xs/lam)
    ks = np.max(np.abs(np.arange(1, n+1)/n - cdf))
    crit = 1.36/math.sqrt(n)
    print(f"  {cfg:6s} {n:6d} {lam:10.3e} {np.median(e):10.3e} {np.median(e)/lam:12.4f} {ks:10.4f} {crit:10.4f}")
print("  (median/mean = ln2 = 0.693 for an exponential; KS below the 5% critical value = consistent)")

print("\n(ii) DOES THE DENSITY BOUND REPRODUCE THE OBSERVED PASS RATES?")
print(f"  {'cfg':6s} {'space N':>15s} {'rho=1/mean':>11s} {'pred pass':>10s} {'obs pass':>9s} {'ratio':>6s}")
for cfg, parts in runs.items():
    e = np.concatenate(parts); rho = 1/e.mean()
    pred = 1 - math.exp(-rho*TAU); obs = float(np.mean(e < TAU))
    print(f"  {cfg:6s} {int(round(len(e)/1)):>6d} obs n, rho={rho:11.3e} {pred:10.1%} {obs:9.1%} "
          f"{(pred/obs if obs>0 else float('nan')):6.2f}")

print("\n(iii) THE BOUND: maximum significance of a claim with N candidate expressions")
print(f"  p_min = N * delta / S  with delta = {DELTA:.1e}, S = {SPAN:.0f}")
print(f"  {'N (formulas considered)':>26s} {'p_min':>12s} {'sigma':>8s} {'free digits':>12s}")
for N in (1, 10, 100, 1000, 1e4, 1e6, 1e8, 1e10, 6.78e11):
    p = N*DELTA/SPAN
    sig = mp.sqrt(2)*mp.erfinv(1-p) if p < 1 else mp.mpf(0)
    free = math.log10(N) if N > 1 else 0
    print(f"  {N:26.0e} {min(p,1.0):12.1e} {mp.nstr(sig,3) if p<1 else '0.00':>8s} {free:12.1f}")
print("  => a 5-sigma claim needs p_min < 2.9e-7, i.e. N < 1.4e3: at most ~3 free decimal digits.")
print("  => the 6.78e11-expression grammar would need |err| < 4.3e-17: machine precision.")

print("\n(iv) WHAT ACCURACY WOULD 5-SIGMA DEMAND OF EACH GRAMMAR?")
print(f"  {'grammar':8s} {'N':>15s} {'eps* for 5 sigma':>18s} {'alpha eps':>11s} {'verdict':>10s}")
ALPHA_ERR = {'A': 2.188e-9, 'B': 3.651e-10, 'C': 4.248e-9, 'A_b2': 1.593e-7}
SPACES = {'A': 6.78e11, 'B': 6.78e11, 'C': 3.49e9, 'A_b2': 6.10e9}
for cfg in ('A', 'B', 'C', 'A_b2'):
    N = SPACES[cfg]; estar = 2.9e-7*SPAN/N
    print(f"  {cfg:8s} {N:15.2e} {estar:18.2e} {ALPHA_ERR[cfg]:11.2e} "
          f"{'DETECTED' if ALPHA_ERR[cfg] < estar else 'not detected':>10s}")
