#!/usr/bin/env python3
"""Test the harmonic structure of the explicit formula, not just k=1.

    S(t) = -(1/pi) sum_p sum_k sin(k t ln p) / (k p^{k/2})

k=1 gives the peaks at ln p we already found. k=2,3 predict EXTRA peaks at
2 ln p, 3 ln p with amplitudes smaller by exactly 1/(k p^{(k-1)/2}):

    p=2, k=1: omega 0.693  amp 0.225
    p=2, k=2: omega 1.386  amp 0.056   (factor 1/4)
    p=3, k=1: omega 1.099  amp 0.184
    p=3, k=2: omega 2.197  amp 0.031   (factor 1/6)
    p=2, k=3: omega 2.079  amp 0.026   (factor 1/12)

If those extra peaks are there with the right relative sizes, the zeros
carry the full explicit formula, not just its leading term.
"""
import numpy as np, mpmath as mp
mp.mp.dps = 30

z = np.load("zeros400.npy") if __import__("pathlib").Path("zeros400.npy").exists() else None
if z is None:
    z = np.array([float(mp.zetazero(k).imag) for k in range(1, 401)])
    try: np.save("zeros400.npy", z)
    except Exception: pass

t = z.astype(float); N = len(t)
n = np.arange(1, N+1, dtype=float)
co = np.polyfit(t, n, 10)
S = n - np.polyval(co, t)

NPAD = 32768
tg = np.linspace(t[0], t[-1], NPAD)
Sg = np.interp(tg, t, S)
Sg = (Sg - Sg.mean()) * np.hanning(NPAD)
amp = np.abs(np.fft.rfft(Sg)) / NPAD * 4
om = 2*np.pi*np.fft.rfftfreq(NPAD, tg[1]-tg[0])

rng = np.random.default_rng(0)
def null_at(w, nnull=200):
    j = int(np.argmin(np.abs(om - w)))
    vals = []
    for _ in range(nnull):
        Sp = rng.permutation(S)
        Spg = np.interp(tg, t, Sp); Spg = (Spg-Spg.mean())*np.hanning(NPAD)
        a = np.abs(np.fft.rfft(Spg))/NPAD*4
        vals.append(float(a[j]))
    return float(amp[j]), float(np.percentile(vals, 99))

print(f"{N} zeros, t range {t[0]:.1f}..{t[-1]:.1f}, resolution d_omega = "
      f"{2*np.pi/(t[-1]-t[0]):.4f}\n")
print(f"{'term':>12s} {'omega':>7s} {'predicted':>10s} {'measured':>9s} {'null99':>8s} {'ratio':>7s}")
rows = []
for p, k in [(2,1),(2,2),(2,3),(3,1),(3,2),(5,1),(5,2),(7,1)]:
    w = k*np.log(p)
    pred = 1.0/(np.pi*k*p**(k/2))
    m, q = null_at(w)
    rows.append((p,k,w,pred,m))
    print(f"{'p=%d k=%d'%(p,k):>12s} {w:7.3f} {pred:10.4f} {m:9.4f} {q:8.4f} "
          f"{m/pred:7.2f}")

print("\nmeasured amplitude relative to the k=1 peak of the same prime:")
for p in (2,3):
    base = [r for r in rows if r[0]==p and r[1]==1][0][4]
    for k in (2,3):
        r = [x for x in rows if x[0]==p and x[1]==k]
        if r and base > 0:
            pred_ratio = 1.0/(k*p**((k-1)/2))
            print(f"  p={p} k={k}: predicted ratio {pred_ratio:.3f}  "
                  f"measured {r[0][4]/base:.3f}")
