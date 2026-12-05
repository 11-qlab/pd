#!/usr/bin/env python3
"""
A fitness test for Hilbert-Polya candidates.

The zeros satisfy TWO independent conditions. Any operator must satisfy
both; each one alone is cheap to fake.

  CONDITION 1  GUE level statistics   (random-matrix, level repulsion)
  CONDITION 2  arithmetic in the residual  (peaks at ln p)

This script scores a spectrum on both, plus the counting constant, and
demonstrates that the two conditions are independent:

  zeta zeros        pass 1, pass 2
  GUE random matrix pass 1, FAIL 2      <- statistics alone is not enough
  1D potential      FAIL 1, FAIL 2      <- Wu-Sprung's class
"""
import numpy as np
import mpmath as mp
from scipy.special import erf
from scipy.linalg import eigh_tridiagonal

mp.mp.dps = 30
PRIMES = (2, 3, 5, 7)


def gue_stats(E):
    """Condition 1: unfolded spacing distribution vs Wigner surmise."""
    E = np.sort(np.asarray(E, float))
    n = np.arange(1, len(E) + 1, dtype=float)
    p = np.polyfit(E, n, 6)
    s = np.diff(np.polyval(p, E))
    s = s[(s > 0) & np.isfinite(s)]
    s = s / s.mean()
    ss = np.sort(s)
    m = len(ss)
    ks = np.max(np.abs(np.array([erf(2*v/np.sqrt(np.pi))
                                 - (4*v/np.pi)*np.exp(-4*v*v/np.pi)
                                 for v in ss]) - np.arange(1, m+1)/m))
    return {"std": float(s.std()), "ks_gue": float(ks), "n": m}


def arithmetic(E, nnull=200, npad=4096, seed=0):
    """Condition 2: residual vs smooth count, spectrum in t = 2 sqrt(E)."""
    E = np.sort(np.asarray(E, float))
    t = 2.0 * np.sqrt(np.maximum(E, 1e-12))
    n = np.arange(1, len(t) + 1, dtype=float)
    # smooth counting in the Weyl form, fitted (works for any spectrum)
    A = np.column_stack([t*np.log(np.maximum(t, 1e-12)), t, np.ones_like(t)])
    co, *_ = np.linalg.lstsq(A, n, rcond=None)
    S = n - A @ co
    tg = np.linspace(t[0], t[-1], npad)
    Sg = np.interp(tg, t, S)
    Sg = (Sg - Sg.mean()) * np.hanning(npad)
    amp = np.abs(np.fft.rfft(Sg)) / npad * 4
    om = 2*np.pi*np.fft.rfftfreq(npad, tg[1]-tg[0])

    def at(w):
        return float(amp[int(np.argmin(np.abs(om - w)))])

    rng = np.random.default_rng(seed)
    null = {p: [] for p in PRIMES}
    for _ in range(nnull):
        Sp = rng.permutation(S)
        Spg = np.interp(tg, t, Sp); Spg = (Spg - Spg.mean()) * np.hanning(npad)
        a = np.abs(np.fft.rfft(Spg)) / npad * 4
        for p in null:
            null[p].append(float(a[int(np.argmin(np.abs(om - np.log(p))))]))
    out = {}
    for p in PRIMES:
        meas = at(np.log(p))
        out[p] = {"amp": meas,
                  "pct": float(100*np.mean(np.array(null[p]) < meas))}
    return out, float(S.mean())


def gue_matrix(n=300, seed=1):
    rng = np.random.default_rng(seed)
    A = (rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))/np.sqrt(2)
    H = (A + A.conj().T)/2
    return np.sort(np.linalg.eigvalsh(H))


def potential(nlev=300):
    L, NX = 5.0, 8000
    X = np.linspace(0, L, NX); DX = X[1]-X[0]
    z = np.load("zeros100.npy")
    Ez = z**2/4
    from numpy.polynomial import chebyshev as Ch
    U = 2*X/L-1
    B = np.array([Ch.chebval(U, np.eye(7)[k]) for k in range(7)])
    def spec(c, neig):
        V = np.exp(np.clip(c@B, -40, 40))
        return np.sort(eigh_tridiagonal(2/DX**2+V, -1/DX**2*np.ones(NX-1),
                        select="i", select_range=(0,neig-1), eigvals_only=True))
    from scipy.optimize import least_squares
    c0 = np.zeros(7); c0[0] = np.log(50.0)+L; c0[1] = L
    o = least_squares(lambda cc: np.log(np.maximum(spec(cc,100)[:80],1e-12))
                      - np.log(Ez[:80]), c0, method="lm", max_nfev=400)
    return spec(o.x, nlev)


def score(name, E):
    g = gue_stats(E)
    a, const = arithmetic(E)
    peaks = ", ".join(f"{p}:{a[p]['pct']:.0f}%" for p in PRIMES)
    c1 = "PASS" if g["ks_gue"] < 0.12 else "FAIL"
    c2 = "PASS" if all(a[p]["pct"] > 95 for p in (2, 3, 5)) else "FAIL"
    print(f"{name:22s} std {g['std']:.3f}  KS_GUE {g['ks_gue']:.3f} [{c1}]   "
          f"ln p pct {peaks} [{c2}]")
    return c1, c2


if __name__ == "__main__":
    import pathlib
    z = np.load("zeros100.npy") if pathlib.Path("zeros100.npy").exists() else \
        np.array([float(mp.zetazero(k).imag) for k in range(1, 101)])
    print("Hilbert-Polya fitness test\n")
    print(f"{'spectrum':22s} {'condition 1 (GUE)':38s} condition 2 (arithmetic)")
    print("-" * 96)
    score("zeta zeros", z**2/4)
    score("GUE random matrix", gue_matrix())
    score("1D potential (fit)", potential())
