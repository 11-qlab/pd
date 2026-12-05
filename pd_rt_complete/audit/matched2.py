#!/usr/bin/env python3
"""Matched filter, with the CORRECT significance.

The parametric standard error from least squares assumes independent
residuals. The detrended fluctuation S(t) is strongly autocorrelated, so
that SE is far too small: it reported 18 sigma for a term that the
shuffle null puts at only the 99th percentile.

Correct test: compare each fitted amplitude against the distribution from
shuffling S (which preserves its marginal distribution and destroys phase).
"""
import numpy as np, pathlib

def load():
    for name in ("zeros500.part.npy","zeros500.npy","zeros400.npy","zeros100.npy"):
        p = pathlib.Path(name)
        if p.exists(): return np.load(p), name
    raise SystemExit("no cache")

z, src = load(); t = z.astype(float)
n = np.arange(1, len(t)+1, dtype=float)
S = n - np.polyval(np.polyfit(t, n, 10), t)
terms = [(p,k) for p in (2,3,5,7) for k in (1,2,3) if k*np.log(p) < 6]
X = np.column_stack([f(w*t) for p,k in terms for w in (k*np.log(p),)
                     for f in (np.sin, np.cos)])
beta, *_ = np.linalg.lstsq(X, S, rcond=None)

rng = np.random.default_rng(0); NL = 400
null = np.zeros((NL, len(terms)))
for j in range(NL):
    b, *_ = np.linalg.lstsq(X, rng.permutation(S), rcond=None)
    for i in range(len(terms)):
        null[j,i] = np.hypot(b[2*i], b[2*i+1])

print(f"{len(t)} zeros ({src}), {NL} shuffles\n")
print(f"{'term':>10s} {'omega':>7s} {'predicted':>10s} {'fitted':>8s} "
      f"{'null 99%':>9s} {'pct':>6s}  verdict")
print("-"*70)
for i,(p,k) in enumerate(terms):
    amp = float(np.hypot(beta[2*i], beta[2*i+1]))
    pred = 1.0/(np.pi*k*p**(k/2))
    q99 = float(np.percentile(null[:,i], 99))
    pct = float(100*np.mean(null[:,i] < amp))
    v = "DETECTED" if pct >= 99 else ("marginal" if pct >= 95 else "not detected")
    print(f"{'p=%d k=%d'%(p,k):>10s} {k*np.log(p):7.3f} {pred:10.4f} {amp:8.4f} "
          f"{q99:9.4f} {pct:5.0f}%  {v}")

print("\nmeasured / predicted, k=1 (a single attenuation explains the decline):")
for i,(p,k) in enumerate(terms):
    if k == 1:
        amp = float(np.hypot(beta[2*i], beta[2*i+1]))
        print(f"  p={p}: {amp/(1/(np.pi*np.sqrt(p))):.3f}  at omega {np.log(p):.3f}")
