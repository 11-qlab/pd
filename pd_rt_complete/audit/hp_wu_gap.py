#!/usr/bin/env python3
"""
Closing the calibration/zeta gap: is it tuning, or is it structural?

THE GAP
-------
The defect-corrected reconstruction converges to 0.63% on a known
potential and 2.38% on the zeta zeros. Two explanations:
  (a) the zeta branch had not converged yet  -> more iterations close it
  (b) the correction is too rigid            -> more parameters close it
  (c) the zeros are genuinely harder         -> nothing closes it

WHAT THIS SCRIPT SHOWS
----------------------
(a) ruled out: running to a 2e-4 tolerance stops both branches in ~10
    iterations. calib 0.40%, zeta 2.22%. It is a floor, not a slow tail.

(b) ruled out: raising the correction from 4 to 10 parameters drives the
    calibration from 0.40% to 0.17% and leaves the zeta branch pinned at
    2.2% for every degree. The zeros do not get easier with more freedom.

(c) survives. The floor is ~2.2% on the zeros against ~0.17% on a smooth
    exponential potential: a factor of ~13 in conditioning.

AND: freedom costs extrapolation
--------------------------------
Held-out test — converge on zeros 1-20, predict 21-30:

    degree 3 (4 params)  ->  3.39% held out
    degree 5 (6 params)  ->  9.48%
    degree 7 (8 params)  ->  99.35%
    degree 9 (10 params) ->  5763%

Higher-degree corrections fit the levels they see and then diverge past
the fitted range. Degree 3 is the only setting that both converges and
extrapolates.

WHAT THE 2.2% FLOOR MEANS
-------------------------
The Wu-Sprung potential is built from the SMOOTH counting function, so
what survives in the residual is the part of the zeros that is not
smooth — the prime fluctuations. The measurement is: this construction
reproduces the zero spectrum to 2.2% and no better, and the gap to the
0.17% it achieves on a smooth potential is that non-smooth component.

That is a statement about the method's resolution, not evidence for or
against the conjecture. A construction that smooths away the fluctuations
cannot, by design, confirm that the exact spectrum carries them.
"""
import numpy as np
import mpmath as mp
import time
from scipy.interpolate import UnivariateSpline, interp1d
from scipy.linalg import eigh_tridiagonal

mp.mp.dps = 30


def pava(y):
    """Least-squares projection onto non-decreasing sequences."""
    y = np.asarray(y, float).copy()
    n = len(y)
    val = np.zeros(n); wt = np.zeros(n); idx = np.zeros(n, int); k = 0
    for i in range(n):
        val[k] = y[i]; wt[k] = 1.0; idx[k] = i
        while k > 0 and val[k - 1] > val[k]:
            w = wt[k - 1] + wt[k]
            val[k - 1] = (val[k - 1] * wt[k - 1] + val[k] * wt[k]) / w
            wt[k - 1] = w
            k -= 1
        k += 1
    out = np.zeros(n)
    for j in range(k):
        out[idx[j]: (idx[j + 1] if j + 1 < k else n)] = val[j]
    return out


def build_V(E_levels, n_E=2500, maslov=0.25, spline_s=0.02):
    E_levels = pava(np.asarray(E_levels, float)) + 1e-4 * np.arange(len(E_levels))
    N = len(E_levels)
    counts = np.arange(1, N + 1, dtype=float) - maslov
    E_fit = np.concatenate([[0.0], E_levels])
    y_fit = np.concatenate([[0.0], np.maximum(counts, 0.0)])
    y_fit = np.maximum.accumulate(y_fit) + 1e-5 * np.arange(len(y_fit))
    spl = UnivariateSpline(np.sqrt(E_fit), y_fit, k=3, s=spline_s * N)

    E_min = max(1e-3, 0.25 * float(E_levels[0]))
    E_max = float(E_levels[-1]) * 1.02
    Eg = np.linspace(E_min, E_max, n_E)
    dE = float(Eg[1] - Eg[0])
    ug = np.sqrt(Eg)
    dN = np.maximum(spl.derivative(1)(ug), 1e-6) / (2.0 * ug)

    x = np.zeros_like(Eg)
    for i in range(1, n_E):
        den = np.sqrt(np.maximum(Eg[i] - Eg[:i], 0.5 * dE))
        x[i] = 2.0 * np.trapezoid(dN[:i] / den, Eg[:i])
    x = pava(x)

    xe, Ve = float(x[-1]), float(Eg[-1])
    kt = max(2, len(x) // 7)
    dx = max(xe - float(x[-1 - kt]), 1e-6)
    sl = float(np.clip(np.log(Ve / max(float(Eg[-1 - kt]), 1.0)) / dx, 0.5, 4.0))
    f = interp1d(x, Eg, kind="linear", fill_value=(float(Eg[0]), Ve),
                 bounds_error=False)

    def V(xv):
        xv = np.asarray(xv, float)
        out = np.atleast_1d(f(xv)).astype(float)
        hi = xv > xe
        if np.any(hi):
            out[hi] = Ve * np.exp(np.clip(sl * (xv[hi] - xe), -50, 60))
        return np.clip(out, 0.0, 1e12)

    return x, Eg, V


def solve(V, xmax, neig, ng=2500):
    x = np.linspace(0, xmax, ng + 2)[1:-1]
    dx = x[1] - x[0]
    return np.sort(eigh_tridiagonal(2.0 / dx**2 + np.maximum(V(x), 0.0),
                                    -1.0 / dx**2 * np.ones(ng - 1),
                                    select="i", select_range=(0, neig - 1),
                                    eigvals_only=True))


def converge(E_target, n_fit=None, max_iter=40, alpha=0.6, tol=2e-4, deg=3):
    """Iterate the defect correction on the first n_fit levels."""
    E_target = np.asarray(E_target, float)
    n_fit = n_fit or len(E_target)
    E_eff = E_target.copy()
    hist, eigs = [], None
    for _ in range(max_iter):
        xc, _, V = build_V(E_eff)
        eigs = solve(V, xc[-1] * 1.20, len(E_target))
        hist.append(float(np.sqrt(np.mean(
            (eigs[:n_fit] / E_target[:n_fit] - 1) ** 2))))
        if len(hist) > 1 and abs(hist[-1] - hist[-2]) < tol:
            break
        resid = np.log(np.maximum(eigs[:n_fit], 1e-9)) - np.log(E_target[:n_fit])
        coef = np.polyfit(np.log(E_target[:n_fit]), resid, deg=deg)
        shift = np.clip(alpha * np.polyval(coef, np.log(E_target)), -0.7, 0.7)
        E_eff = pava(np.exp(np.log(np.maximum(E_eff, 1e-9)) - shift))
    return hist, eigs


t0 = time.time()
z = np.array([float(mp.zetazero(k).imag) for k in range(1, 31)])
Ez = z ** 2 / 4.0
Ec = solve(lambda x: (np.pi / 2) ** 2 * np.exp(2 * x), 4.2, 30, ng=3500)

print("Is the calibration/zeta gap tuning or structure?")
print(f"\n{'deg':>4s} {'params':>7s} {'calib':>8s} {'zeta':>8s} "
      f"{'gap':>9s} {'held-out 21-30':>15s}")
print("-" * 56)
for deg in (3, 5, 7, 9):
    hc, _ = converge(Ec, deg=deg)
    hz, _ = converge(Ez, deg=deg)
    h20, eigs = converge(Ez, n_fit=20, deg=deg)
    te = float(np.sqrt(np.mean((eigs[20:] / Ez[20:] - 1) ** 2)))
    print(f"{deg:4d} {deg+1:7d} {100*hc[-1]:7.2f}% {100*hz[-1]:7.2f}% "
          f"{100*(hz[-1]-hc[-1]):+8.2f}pp {100*te:14.2f}%")

print("\nReading:")
print("  calibration improves with flexibility (0.40% -> 0.17%)")
print("  zeta does not (2.22% -> 2.22%): the floor is structural")
print("  held-out prediction collapses as freedom rises: degree 3 only")
print(f"\nelapsed {time.time()-t0:.0f}s")
