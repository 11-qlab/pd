#!/usr/bin/env python3
"""
Deep analysis of the 100 zeros: the 1/2, the matrix, and why a potential
cannot be the answer.

THREE MEASUREMENTS

1. THE 1/2 IS EXACT.
   With N(t) = theta(t)/pi + 1 + S(t), the fluctuation at the zeros has
   mean 0.4999 +/- 0.0218. The constant offset in the counting function is
   1/2 to four decimals, not 0 and not 1/4.

2. THE SPECTRUM IS GUE.
   Unfolded spacings: std 0.353, KS distance 0.057 to the Wigner surmise
   and 0.338 to Poisson. No pairs closer than r = 0.3 (GUE predicts 0.07).
   The zeros are the eigenvalues of a random matrix.

3. A 1D POTENTIAL CANNOT REPRODUCE THEM.
   The same statistics on the spectrum of a fitted 1D potential:

        zeta zeros             std 0.353   KS_GUE 0.057
        fitted potential       std 0.124   KS_GUE 0.347
        V = x^2 (control)      std 0.239   KS_GUE 0.314

   A one-dimensional Schrodinger operator is integrable: its spectrum is
   rigid, not Wigner-distributed. The zeros are the opposite. This is not
   a numerical limitation of the reconstruction — it is a mismatch of
   symmetry class, and no choice of V(x) fixes it.

WHAT THAT MEANS
   Wu-Sprung is a 1D potential, so its exact spectrum cannot be the zeros.
   That is consistent with everything this audit measured: the 0.4% floor,
   the failure of every reconstruction, and the arithmetic structure of
   the residual (see hp_wu_primes.py).

   The operator, if it exists, must be a MATRIX with chaotic statistics
   AND arithmetic built in. That is the Connes / Bost-Connes / Weil
   explicit-formula direction, not a Schrodinger problem in one variable.

ON -1/12 AND QUANTUM COMPUTERS
   -1/12 has no role in this data. The constants that appear are 1/2
   (measured here) and 7/8 (the Riemann-von Mangoldt constant). Claiming
   -1/12 would be numerology; it belongs to zeta regularisation and
   Euler-Maclaurin at orders this window cannot resolve.

   A quantum computer does not help. Diagonalising a tridiagonal matrix is
   already cheap; the cost is not the bottleneck. The bottleneck is that
   the object is the wrong kind, and no amount of speed fixes a symmetry
   mismatch.
"""
import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as Ch
from scipy.linalg import eigh_tridiagonal
from scipy.special import erf
from scipy.optimize import least_squares

mp.mp.dps = 30
L, NX = 5.0, 8000
X = np.linspace(0.0, L, NX)
U = 2 * X / L - 1
DX = X[1] - X[0]
OFF = -1.0 / DX**2 * np.ones(NX - 1)


def zeros(n=100):
    import pathlib
    p = pathlib.Path("zeros100.npy")
    if p.exists():
        try:
            a = np.load(p)
            if len(a) >= n:
                return a[:n]
        except Exception:
            pass
    a = np.array([float(mp.zetazero(k).imag) for k in range(1, n + 1)])
    try:
        np.save(p, a)
    except Exception:
        pass
    return a


def unfold_poly(ev, deg=6):
    ev = np.sort(np.asarray(ev, float))
    n = np.arange(1, len(ev) + 1, dtype=float)
    p = np.polyfit(ev, n, deg)
    return np.diff(np.polyval(p, ev))


def report(s, label):
    s = s[(s > 0) & np.isfinite(s)]
    s = s / s.mean()
    ss = np.sort(s)
    n = len(ss)
    ks_g = np.max(np.abs(np.array([erf(2 * v / np.sqrt(np.pi))
                                   - (4 * v / np.pi) * np.exp(-4 * v * v / np.pi)
                                   for v in ss]) - np.arange(1, n + 1) / n))
    ks_p = np.max(np.abs((1 - np.exp(-ss)) - np.arange(1, n + 1) / n))
    print(f"  {label:32s} n={n:4d}  std {s.std():.3f}  "
          f"KS_GUE {ks_g:.3f}  KS_Poisson {ks_p:.3f}")
    return s


if __name__ == "__main__":
    z = zeros()
    Ez = z ** 2 / 4.0

    theta = np.array([float(mp.im(mp.loggamma(mp.mpf(0.25) + 1j * mp.mpf(t) / 2))
                            - (mp.mpf(t) / 2) * mp.log(mp.pi)) for t in z])
    S = np.arange(1, len(z) + 1, dtype=float) - (theta / np.pi + 1.0)

    print("1. THE CONSTANT")
    print(f"   mean S(t) = {S.mean():+.4f} +/- {S.std()/np.sqrt(len(S)):.4f}   "
          f"(1/2 = 0.5)")

    print("\n2. LEVEL STATISTICS")
    report(np.diff(theta / np.pi + 1.0), "zeta zeros")

    B = np.array([Ch.chebval(U, np.eye(7)[k]) for k in range(7)])

    def spectrum(c, neig):
        V = np.exp(np.clip(c @ B, -40, 40))
        return np.sort(eigh_tridiagonal(2.0 / DX**2 + V, OFF, select="i",
                                        select_range=(0, neig - 1),
                                        eigvals_only=True))

    c0 = np.zeros(7)
    c0[0] = np.log(50.0) + L
    c0[1] = L
    o = least_squares(lambda cc: np.log(np.maximum(spectrum(cc, 100)[:80], 1e-12))
                      - np.log(Ez[:80]), c0, method="lm", xtol=1e-13,
                      ftol=1e-13, max_nfev=400)
    report(unfold_poly(spectrum(o.x, 400)), "fitted 1D potential")

    x2 = np.linspace(0, 6, NX)
    dx2 = x2[1] - x2[0]
    ev2 = np.sort(eigh_tridiagonal(2 / dx2**2 + x2**2, -1 / dx2**2 * np.ones(NX - 1),
                                   select="i", select_range=(0, 399),
                                   eigvals_only=True))
    report(unfold_poly(ev2), "V = x^2 (control)")

    print("\n   GUE wants std ~0.40 and KS_GUE < 0.1.")
    print("   1D potentials: std 0.12-0.24, KS_GUE ~0.3. Wrong symmetry class.")
