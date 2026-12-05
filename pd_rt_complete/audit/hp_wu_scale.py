#!/usr/bin/env python3
"""How many zeros do you need before the arithmetic is detectable?

Calibrates the condition-2 test. If a candidate operator has to reproduce
the ln p structure, this says how much data it takes to score it, and how
strong the signal must be.
"""
import numpy as np, mpmath as mp, pathlib, time
mp.mp.dps = 30
PRIMES = (2, 3, 5, 7)

def zeros(n):
    p = pathlib.Path(f"zeros{n}.npy")
    if p.exists():
        return np.load(p)
    a = np.array([float(mp.zetazero(k).imag) for k in range(1, n+1)])
    try: np.save(p, a)
    except Exception: pass
    return a

def test(z, nnull=150, npad=8192, seed=0):
    t = z.astype(float)
    n = np.arange(1, len(t)+1, dtype=float)
    A = np.column_stack([t*np.log(t), t, np.ones_like(t)])
    co, *_ = np.linalg.lstsq(A, n, rcond=None)
    S = n - A @ co
    tg = np.linspace(t[0], t[-1], npad)
    Sg = np.interp(tg, t, S); Sg = (Sg - Sg.mean())*np.hanning(npad)
    amp = np.abs(np.fft.rfft(Sg))/npad*4
    om = 2*np.pi*np.fft.rfftfreq(npad, tg[1]-tg[0])
    rng = np.random.default_rng(seed)
    out = {}
    for p in PRIMES:
        j = int(np.argmin(np.abs(om - np.log(p))))
        null = []
        for _ in range(nnull):
            Sp = rng.permutation(S)
            Spg = np.interp(tg, t, Sp); Spg = (Spg-Spg.mean())*np.hanning(npad)
            a = np.abs(np.fft.rfft(Spg))/npad*4
            null.append(float(a[j]))
        null = np.array(null)
        out[p] = (float(amp[j]), float(100*np.mean(null < amp[j])),
                  float(1/(np.pi*np.sqrt(p))))
    return out

t0=time.time()
Z = zeros(400)
print(f"400 zeros in {time.time()-t0:.0f}s\n")
print(f"{'N':>5s} " + " ".join(f"{'p=%d'%p:>16s}" for p in PRIMES))
print(f"{'':5s} " + " ".join(f"{'amp/pct/theory':>16s}" for _ in PRIMES))
for N in (50, 100, 200, 400):
    r = test(Z[:N])
    cells = [f"{r[p][0]:.3f}/{r[p][1]:3.0f}%/{r[p][2]:.2f}" for p in PRIMES]
    print(f"{N:5d} " + " ".join(f"{c:>16s}" for c in cells))
print("\namp = measured spectral amplitude at ln p")
print("pct = percentile against 150 shuffles (95+ = detected)")
print("theory = 1/(pi sqrt(p)), the explicit-formula amplitude")
