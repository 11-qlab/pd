#!/usr/bin/env python3
"""
The answer: does a potential beat the smooth counting law on the zeros?

Head to head, same splits, same protocol. Fit on the first N zeros, predict
the remaining 100-N that were never used.

    model A  potential:  log V(x) = sum c_k T_k(u),  7 params (deg 6)
                         exact spectrum of -psi'' + V psi = E psi
    model B  Weyl:       N(E) = a sqrt(E) ln E + b sqrt(E) + c,  3 params
                         inverted for E

Model A has more than twice the parameters and a full Schrodinger solve
per evaluation. If it does not beat model B out of sample, the potential
is not adding information about the zeros.
"""
import numpy as np
import mpmath as mp
import time
from numpy.polynomial import chebyshev as Ch
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import least_squares

mp.mp.dps = 30
L, NX, NZ = 5.0, 6000, 100
X = np.linspace(0.0, L, NX)
U = 2 * X / L - 1
DX = X[1] - X[0]
OFF = -1.0 / DX**2 * np.ones(NX - 1)


def zeros(n=NZ):
    return np.array([float(mp.zetazero(k).imag) for k in range(1, n + 1)])


def basis(deg):
    return np.array([Ch.chebval(U, np.eye(deg + 1)[k]) for k in range(deg + 1)])


def spectrum(c, neig, B):
    V = np.exp(np.clip(c @ B, -40, 40))
    try:
        ev = eigh_tridiagonal(2.0 / DX**2 + V, OFF, select="i",
                              select_range=(0, neig - 1), eigvals_only=True)
    except Exception:
        return None
    ev = np.sort(ev)
    return ev if np.all(np.isfinite(ev)) and ev[0] > 0 else None


def fit_potential(E, nfit, deg=6, starts=2, seed=0):
    B = basis(deg)
    tgt = np.log(E[:nfit])
    rng = np.random.default_rng(seed)
    c0 = np.zeros(deg + 1)
    c0[0] = np.log(50.0) + L
    c0[1] = L
    best = (np.inf, None)
    for s in range(starts):
        c = c0 + (0 if s == 0 else rng.normal(0, 0.4, deg + 1))

        def res(cc):
            ev = spectrum(cc, len(E), B)
            if ev is None:
                return np.full(nfit, 1.0)
            return np.log(np.maximum(ev[:nfit], 1e-12)) - tgt

        o = least_squares(res, c, method="lm", xtol=1e-13, ftol=1e-13,
                          max_nfev=500)
        if o.cost < best[0]:
            best = (o.cost, o.x)
    return spectrum(best[1], len(E), B)


def fit_weyl(E, nfit):
    sE = np.sqrt(E[:nfit])
    A = np.column_stack([sE * np.log(E[:nfit]), sE, np.ones(nfit)])
    k = np.arange(1, nfit + 1, dtype=float)
    co, *_ = np.linalg.lstsq(A, k, rcond=None)
    a, b, c = co

    def N(En):
        s = np.sqrt(np.maximum(En, 1e-12))
        return a * s * np.log(np.maximum(En, 1e-12)) + b * s + c

    g = np.logspace(-3, 10, 80000)
    v = N(g)
    out = []
    for n in range(1, len(E) + 1):
        f = v - n
        idx = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        if len(idx) == 0:
            out.append(np.nan)
            continue
        i = idx[-1]
        lo, hi = g[i], g[i + 1]
        for _ in range(100):
            m = 0.5 * (lo + hi)
            if N(m) < n:
                lo = m
            else:
                hi = m
        out.append(0.5 * (lo + hi))
    return np.array(out)


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) / np.asarray(b) - 1.0) ** 2)))


if __name__ == "__main__":
    t0 = time.time()
    z = zeros()
    E = z ** 2 / 4.0
    print(f"{NZ} zeros, E from {E[0]:.2f} to {E[-1]:.1f}")
    print(f"\n{'fit':>4s} {'predict':>8s} {'potential':>11s} {'Weyl':>9s} {'winner':>9s}")
    print("-" * 46)
    for nfit in (20, 40, 60, 80):
        ev = fit_potential(E, nfit)
        w = fit_weyl(E, nfit)
        tp, tw = rms(ev[nfit:], E[nfit:]), rms(w[nfit:], E[nfit:])
        win = "Weyl" if tw < tp else "potential"
        print(f"{nfit:4d} {NZ-nfit:8d} {100*tp:10.3f}% {100*tw:8.3f}% {win:>9s}")
    print(f"\ntotal {time.time()-t0:.0f}s")
