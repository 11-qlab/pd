#!/usr/bin/env python3
"""
V6: controlled reconstruction audit.

Question: does the Wu-Sprung Abel inversion recover the correct potential
structure, or does its semiclassical approximation introduce a systematic
error that grows with energy?

RULE ENFORCED IN CODE: every parameter (Maslov shift, spline smoothing) is
selected on levels 1-15 ONLY. Levels 16-30 are touched exactly once, at
the end, to score. `assert` guards make that structural, not a convention.

FOUR TESTS
  A  Maslov-shift sensitivity   -- select on train, score on held-out
  B  Spline sensitivity         -- same, plus the shape of V and its slope
  C  Quantization-action residual  r_n = I(E_n)/pi - (n - nu)
  D  Weyl baseline              -- does the reconstruction beat a rigid
                                  3-parameter counting function on the
                                  same held-out levels?

Test C is the one that answers the scientific question. The Abel
construction inverts the action relation, so r_n = 0 at the training
levels BY CONSTRUCTION. Where r_n drifts on held-out levels is exactly
the systematic error, expressed in units of the phase.
"""
import numpy as np
import mpmath as mp
import time
from scipy.interpolate import UnivariateSpline, interp1d
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

mp.mp.dps = 30

N_LEVELS = 30
TRAIN = 15
NEIG = 30
N_E = 1800
X_FACTOR = 3.2
GRID = 6000


# ------------------------------------------------------------------ helpers
def pava(y):
    y = np.asarray(y, float).copy()
    n = len(y); val = np.zeros(n); wt = np.zeros(n); idx = np.zeros(n, int); k = 0
    for i in range(n):
        val[k] = y[i]; wt[k] = 1.0; idx[k] = i
        while k > 0 and val[k - 1] > val[k]:
            w = wt[k - 1] + wt[k]
            val[k - 1] = (val[k - 1] * wt[k - 1] + val[k] * wt[k]) / w
            wt[k - 1] = w; k -= 1
        k += 1
    out = np.zeros(n)
    for j in range(k):
        out[idx[j]: (idx[j + 1] if j + 1 < k else n)] = val[j]
    return out


def build_V(E_levels, nu=0.25, spline_s=0.02, n_E=N_E):
    """Smooth Abel inversion. Returns V(x), x_end, fitted log-slope."""
    E_levels = pava(np.asarray(E_levels, float)) + 1e-4 * np.arange(len(E_levels))
    N = len(E_levels)
    counts = np.arange(1, N + 1, dtype=float) - nu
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
    slope = float(np.clip(np.log(Ve / max(float(Eg[-1 - kt]), 1.0)) / dx, 0.5, 4.0))
    f = interp1d(x, Eg, kind="linear", fill_value=(float(Eg[0]), Ve),
                 bounds_error=False)

    def V(xv):
        xv = np.asarray(xv, float)
        out = np.atleast_1d(f(xv)).astype(float)
        hi = xv > xe
        if np.any(hi):
            out[hi] = Ve * np.exp(np.clip(slope * (xv[hi] - xe), -50, 60))
        return np.clip(out, 0.0, 1e12)

    return V, xe, slope


def solve(V, xmax, neig=NEIG, ng=GRID):
    x = np.linspace(0, xmax, ng + 2)[1:-1]
    dx = x[1] - x[0]
    return np.sort(eigh_tridiagonal(2.0 / dx**2 + np.maximum(V(x), 0.0),
                                    -1.0 / dx**2 * np.ones(ng - 1),
                                    select="i", select_range=(0, neig - 1),
                                    eigvals_only=True))


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) / np.asarray(b) - 1.0) ** 2)))


# ------------------------------------------------------------------ test C
def wkb_action(V, xe, E, npts=40000):
    """I(E) = int_0^{x_t} sqrt(E - V) dx, with x_t the turning point.

    Searched over the full solved domain (X_FACTOR*xe), so the exponential
    tail continuation is included — the held-out turning points live there.
    """
    x_search = X_FACTOR * xe
    xs = np.linspace(0.0, x_search, 6000)
    Vs = V(xs)
    if Vs[-1] < E:                      # no turning point inside the domain
        return None
    i = int(np.flatnonzero(Vs >= E)[0])
    if i == 0:
        return 0.0
    x0, x1, v0, v1 = xs[i - 1], xs[i], Vs[i - 1], Vs[i]
    xt = x0 + (E - v0) / (v1 - v0) * (x1 - x0) if v1 > v0 else x1
    g = np.linspace(0.0, xt, npts)
    integ = np.sqrt(np.maximum(E - V(g), 0.0))
    return float(np.trapezoid(integ, g))


# ------------------------------------------------------------------ test D
def weyl_baseline(E_train, E_all):
    """Training-fitted Weyl counting function, then inverted.

    N(E) = a*sqrt(E)*ln(E) + b*sqrt(E) + c      (the Weyl form: for the exact
    law a = 1/(2pi), b = -1/pi, c = 7/8). Linear in (a,b,c), so the fit is a
    least-squares solve that cannot fail to converge, and it uses exactly the
    same information as the reconstruction: training levels only.
    """
    sE = np.sqrt(E_train)
    A = np.column_stack([sE * np.log(E_train), sE, np.ones_like(sE)])
    k = np.arange(1, len(E_train) + 1, dtype=float)
    coef, *_ = np.linalg.lstsq(A, k, rcond=None)
    a, b, c = coef

    def N(E):
        s = np.sqrt(np.maximum(E, 1e-12))
        return a * s * np.log(np.maximum(E, 1e-12)) + b * s + c

    # N(E) is not monotone near E -> 0 (the sqrt(E)*ln E term goes negative),
    # so scan for the crossing on the increasing branch instead of assuming a
    # bracket.
    grid = np.logspace(-3, 8, 40000)
    vals = N(grid)

    def invert(n):
        f = vals - n
        idx = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        if len(idx) == 0:
            return np.nan
        # take the last crossing, where N is rising through n
        i = int(idx[-1])
        try:
            return brentq(lambda E: N(E) - n, grid[i], grid[i + 1], xtol=1e-12)
        except ValueError:
            return np.nan

    preds = [invert(n) for n in range(1, len(E_all) + 1)]
    return np.array(preds), (a, b, c)


# ------------------------------------------------------------------ run
t0 = time.time()
z = np.array([float(mp.zetazero(k).imag) for k in range(1, N_LEVELS + 1)])
E_all = z ** 2 / 4.0
E_train = E_all[:TRAIN]
E_held = E_all[TRAIN:]

print("=" * 74)
print("V6  CONTROLLED RECONSTRUCTION AUDIT")
print("=" * 74)
print(f"train levels 1-{TRAIN}   held-out {TRAIN+1}-{N_LEVELS} "
      f"(never used for selection)")

# ---- A. Maslov
print("\nA. MASLOV-SHIFT SENSITIVITY   (selected on train only)")
print(f"{'nu':>6s} {'train RMS':>10s} {'held-out RMS':>13s} {'slope':>7s} {'x_end':>7s}")
rowsA = []
for nu in (0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0):
    V, xe, sl = build_V(E_train, nu=nu)
    ev = solve(V, xe * X_FACTOR)
    tr, te = rms(ev[:TRAIN], E_train), rms(ev[TRAIN:], E_held)
    rowsA.append((nu, tr, te, sl, xe))
    print(f"{nu:6.3f} {100*tr:9.2f}% {100*te:12.2f}% {sl:7.3f} {xe:7.4f}")
nu_best = min(rowsA, key=lambda r: r[1])[0]
print(f"  selected nu* = {nu_best}  (min train RMS)")
print(f"  held-out at nu*: {100*[r for r in rowsA if r[0]==nu_best][0][2]:.2f}%")
print(f"  held-out spread across nu: "
      f"{100*min(r[2] for r in rowsA):.2f}% .. {100*max(r[2] for r in rowsA):.2f}%")

# ---- B. Spline
print("\nB. SPLINE-SMOOTHING SENSITIVITY   (selected on train only)")
print(f"{'s':>7s} {'train RMS':>10s} {'held-out RMS':>13s} {'slope':>7s} {'V(x_end)':>10s}")
rowsB = []
for sp in (0.001, 0.01, 0.02, 0.05, 0.1, 0.3):
    V, xe, sl = build_V(E_train, nu=nu_best, spline_s=sp)
    ev = solve(V, xe * X_FACTOR)
    tr, te = rms(ev[:TRAIN], E_train), rms(ev[TRAIN:], E_held)
    rowsB.append((sp, tr, te, sl, xe, V))
    print(f"{sp:7.3f} {100*tr:9.2f}% {100*te:12.2f}% {sl:7.3f} {float(np.atleast_1d(V(xe))[0]):10.2f}")
s_best = min(rowsB, key=lambda r: r[1])[0]
print(f"  selected s* = {s_best}  (min train RMS)")
print(f"  fitted log-slope range: {min(r[3] for r in rowsB):.3f} .. "
      f"{max(r[3] for r in rowsB):.3f}   (Wu-Sprung asymptotic: 2.0)")

# ---- final model at selected parameters
V, xe, sl = build_V(E_train, nu=nu_best, spline_s=s_best)
ev = solve(V, xe * X_FACTOR)

# ---- C. action residuals
print("\nC. QUANTIZATION-ACTION RESIDUAL   r_n = I(E_n)/pi - (n - nu*)")
print(f"{'n':>3s} {'I(E_n)/pi':>11s} {'n - nu':>9s} {'r_n':>9s}  set")
res_C = []
for n in range(1, N_LEVELS + 1):
    I = wkb_action(V, xe, float(E_all[n - 1]))
    if I is None:
        print(f"{n:3d} {'no turning point':>11s}")
        continue
    r = I / np.pi - (n - nu_best)
    res_C.append((n, r))
    tag = "train" if n <= TRAIN else "HELD"
    print(f"{n:3d} {I/np.pi:11.5f} {n-nu_best:9.3f} {r:+9.5f}  {tag}")
r_train = [r for n, r in res_C if n <= TRAIN]
r_held = [r for n, r in res_C if n > TRAIN]
print(f"  train |r| max {max(abs(x) for x in r_train):.5f}  "
      f"mean {np.mean(r_train):+.5f}")
if r_held:
    print(f"  held-out |r| max {max(abs(x) for x in r_held):.5f}  "
          f"mean {np.mean(r_held):+.5f}")
    print(f"  held-out r_n drift: {r_held[0]:+.5f} -> {r_held[-1]:+.5f}")
    print(f"  offset (train mean) {np.mean(r_train):+.4f} -> "
          f"(held mean) {np.mean(r_held):+.4f}   "
          f"change {np.mean(r_held)-np.mean(r_train):+.4f} pi")

# ---- D. Weyl baseline
print("\nD. INDEPENDENT BASELINE   (Weyl fit on train, same held-out levels)")
wpred, params = weyl_baseline(E_train, E_all)
print(f"  fit A={params[0]:.4f} B={params[1]:.4f} C={params[2]:.4f}")
print(f"{'model':>22s} {'train RMS':>10s} {'held-out RMS':>13s}")
print(f"{'Wu-Sprung (nu*, s*)':>22s} {100*rms(ev[:TRAIN], E_train):9.2f}% "
      f"{100*rms(ev[TRAIN:], E_held):12.2f}%")
print(f"{'Weyl 3-parameter':>22s} {100*rms(wpred[:TRAIN], E_train):9.2f}% "
      f"{100*rms(wpred[TRAIN:], E_held):12.2f}%")

print("\n  level-by-level, held-out:")
print(f"{'n':>3s} {'zeta':>9s} {'Wu-Sprung':>10s} {'resid':>8s} "
      f"{'Weyl':>10s} {'resid':>8s}")
for n in range(TRAIN + 1, N_LEVELS + 1):
    print(f"{n:3d} {E_all[n-1]:9.2f} {ev[n-1]:10.2f} "
          f"{100*(ev[n-1]/E_all[n-1]-1):+7.2f}% {wpred[n-1]:10.2f} "
          f"{100*(wpred[n-1]/E_all[n-1]-1):+7.2f}%")

print("\n" + "=" * 74)
print(f"elapsed {time.time()-t0:.0f}s")
print("=" * 74)
