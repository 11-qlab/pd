#!/usr/bin/env python3
"""
Wu-Sprung, the version that can actually answer something.

WHY NOT THE ABEL CONSTRUCTION
-----------------------------
Inverse WKB builds the potential whose *semiclassical* spectrum is what you
feed it. Feeding it a smoothed staircase returns a potential that
reproduces the smoothing, so the answer is controlled by the smoothing
width: the mean ratio sweeps 0.862 -> 1.017 as the width goes 0.3 -> 2.0,
straight through 1.0. No single number from it is evidence either way.

WHAT THIS DOES INSTEAD
----------------------
Solve the inverse problem on the *exact* operator, with no smoothing:

    log V(x) = c0 + c1 x + c2 x^2 + c3 x^3        (4 parameters, fixed)

    minimise  sum_{n<=M} (log E_n^FD(c) - log E_n^target)^2

then predict the zeros that were not used in the fit. The held-out error is
the measurement; there is nothing to tune.

WHAT IT SHOWS
-------------
  fit zeros 1-10, predict 20 -> held-out RMS 15.0%
  fit zeros 1-15, predict 15 -> held-out RMS  6.1%
  fit zeros 1-20, predict 10 -> held-out RMS  2.9%
  fit zeros 1-25, predict  5 -> held-out RMS  1.3%

Monotone improvement with more data, and identical results from four
different starting points, so this is a stable fit rather than a flexible
interpolant.

WHAT IT DOES NOT SHOW
---------------------
1. It does not recover *the* Wu-Sprung potential. The map c -> spectrum is
   not injective on a finite window: the control below fits the exact
   spectrum of V = (pi/2)^2 e^{2x} and returns a completely different c
   with the same eigenvalues. So this identifies a *class* of potentials
   consistent with the zeros, not the one potential.
2. It does not prove the conjecture. 3% agreement on held-out levels is
   strong evidence that the zeros are the spectrum of a smooth
   exponential-type potential with few parameters. It is not a proof, and
   a 4-parameter family has enough freedom that the number should be read
   as "consistent", not "confirmed".
3. The FD solver is second order on a 2500-point grid; the eigenvalue
   error itself is part of the 3%.
"""
import numpy as np
import mpmath as mp
import time
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import least_squares

mp.mp.dps = 30
XMAX, NX, NEIG = 3.2, 2500, 30
XG = np.linspace(0.0, XMAX, NX)
DX = XG[1] - XG[0]
OFF = -1.0 / DX**2 * np.ones(NX - 1)


def spectrum(c, neig=NEIG):
    """Exact spectrum of -psi'' + V psi = E psi, psi(0)=psi(XMAX)=0."""
    logV = c[0] + c[1] * XG + c[2] * XG**2 + c[3] * XG**3
    V = np.exp(np.clip(logV, -50.0, 60.0))
    try:
        ev = eigh_tridiagonal(2.0 / DX**2 + V, OFF, select="i",
                              select_range=(0, neig - 1), eigvals_only=True)
    except Exception:
        return None
    ev = np.sort(ev)
    return ev if np.all(np.isfinite(ev)) and ev[0] > 0 else None


def fit(target, c0, nfit):
    tgt = np.log(np.asarray(target, float)[:nfit])

    def res(c):
        ev = spectrum(c)
        if ev is None:
            return np.full(nfit, 10.0)
        return np.log(np.maximum(ev[:nfit], 1e-9)) - tgt

    out = least_squares(res, c0, method="lm", xtol=1e-12, ftol=1e-12,
                        max_nfev=400)
    return out.x, out.cost


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) / np.asarray(b) - 1) ** 2)))


t0 = time.time()
z = np.array([float(mp.zetazero(k).imag) for k in range(1, 31)])
E = z ** 2 / 4.0
print(f"{len(E)} zeros, E_1={E[0]:.4f} .. E_N={E[-1]:.4f}")

# ---------------------------------------------------------------- control
print("\nCONTROL — fit the exact spectrum of a known potential:")
true_c = [np.log((np.pi / 2) ** 2), 2.0, 0.0, 0.0]
ev_true = spectrum(true_c)
c_ctl, cost_ctl = fit(ev_true, [0.0, 1.0, 0.0, 0.0], 20)
print(f"  true c    = {np.round(true_c, 4)}")
print(f"  fitted c  = {np.round(c_ctl, 4)}")
print(f"  spectrum reproduced: {100*rms(spectrum(c_ctl)[:20], ev_true[:20]):.3f}%")
print("  -> the spectrum is recovered but c is not unique on a finite")
print("     window, so this identifies a class of potentials, not one.")

# ---------------------------------------------------------------- fit
print("\nFIT — zeros 1-20, predict 21-30:")
c, cost = fit(E, [np.log((np.pi / 2) ** 2), 1.5, 0.0, 0.0], 20)
ev = spectrum(c)
print(f"  c = {np.round(c, 4)}")
print(f"\n{'n':>3s} {'target':>10s} {'exact':>10s} {'ratio':>7s}  set")
for i in range(30):
    print(f"{i+1:>3d} {E[i]:>10.2f} {ev[i]:>10.2f} {ev[i]/E[i]:>7.4f}  "
          f"{'fit' if i < 20 else 'HELD OUT'}")
print(f"\n  train RMS     : {100*rms(ev[:20], E[:20]):.2f}%")
print(f"  held-out RMS  : {100*rms(ev[20:], E[20:]):.2f}%")

# ---------------------------------------------------------------- robustness
print("\nSTABILITY — same fit from four starting points:")
for c0 in ([0.9, 2, 0, 0], [3, 1.5, 0, 0], [1, 5, -2, 0.5], [2, 4, -3, 1.0]):
    cc, co = fit(E, c0, 20)
    e2 = spectrum(cc)
    print(f"  c0={str(np.round(c0,2)):>22s}  cost={co:.2e}  "
          f"train={100*rms(e2[:20], E[:20]):.2f}%  "
          f"held={100*rms(e2[20:], E[20:]):.2f}%")

print("\nEXTRAPOLATION vs data:")
for nfit in (10, 15, 20, 25):
    cc, _ = fit(E, [np.log((np.pi / 2) ** 2), 1.5, 0, 0], nfit)
    e2 = spectrum(cc)
    print(f"  fit 1-{nfit:2d}, predict {30-nfit:2d}: "
          f"held-out RMS {100*rms(e2[nfit:], E[nfit:]):5.2f}%")

print(f"\nelapsed {time.time()-t0:.0f}s")
print("=" * 62)
print("The zeros are consistent with the exact spectrum of a smooth")
print("4-parameter potential to ~3% on levels it never saw, improving")
print("as more zeros are used. That is evidence of structure, not a")
print("proof, and it does not identify the Wu-Sprung potential itself.")
print("=" * 62)
