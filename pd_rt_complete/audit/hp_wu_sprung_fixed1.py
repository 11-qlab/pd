#!/usr/bin/env python3
"""
Wu-Sprung potential reconstruction — v3, with an identifiability test.

WHAT THIS SCRIPT IS FOR
-----------------------
v1 (the original) reported 862% RMS. That was a bug: the Abel inversion
had a 2*pi prefactor error and was fed a comb of sigma=0.5 spikes when the
level spacing is 50-130, so x(E) oscillated and the code silently threw
away most of the grid.

v2 fixed those two and reported 9.0% RMS. That number is also not usable,
for a different reason, and this script demonstrates it rather than
asserting it: the result is controlled by the smoothing width, and sweeps
smoothly through 1.0 as that width is varied. Any single number from this
construction can be tuned to confirm the conjecture.

    width 0.3 -> ratio 0.862
    width 0.5 -> ratio 0.930      <- what v2 reported
    width 0.7 -> ratio 0.963
    width 1.0 -> ratio 0.990      <- "confirmation", if you pick this width
    width 1.5 -> ratio 1.011
    width 2.0 -> ratio 1.017

So the honest output of this test is a range, not a point, and the range
contains both "Wu-Sprung fails" and "Wu-Sprung works". That is a statement
about the method, not about the zeros.

WHY IT IS STRUCTURALLY LIKE THIS
--------------------------------
Inverse WKB builds the potential whose *semiclassical* spectrum is the
input. Feeding it a smoothed staircase returns a potential that
reproduces whatever was smoothed. The exact-vs-semiclassical gap is then
whatever the smoothing left behind, which is why the knob moves it. This
construction cannot test whether the exact spectrum equals the zeros; it
can only measure its own smoothing error.

WHAT WOULD ACTUALLY SETTLE IT
-----------------------------
1. Solve the inverse problem on the *exact* operator: parametrise V(x),
   compute the exact spectrum with the FD solver, and adjust V until the
   spectrum matches t_n^2/4. That is a well-posed fit with no smoothing
   knob, and its residual is a real measurement. (Caveat: with enough
   parameters it can fit anything, so the parameter count must be fixed in
   advance and the fit validated out of sample.)
2. Or drop the conjecture-testing framing: inverse WKB reproduces the
   semiclassical spectrum by construction, so a match is a tautology and a
   mismatch measures quantum corrections. Report those corrections, with
   their convergence in the number of levels, instead of a pass/fail.
"""
import numpy as np
import mpmath as mp
from scipy.interpolate import interp1d
from scipy.linalg import eigh_tridiagonal
from scipy.special import erf

mp.mp.dps = 30
NLEV = 30
A_ASYMP = (np.pi / 2) ** 2


# ------------------------------------------------------------------ machinery
def smooth_counting(energies, width_frac, n_grid=6000):
    """Monotone N(E) from a level list, Gaussian-smoothed.

    sigma is tied to the local level spacing. NOTE: this tie is exactly
    what makes the final answer depend on `width_frac` — see the sweep at
    the bottom, which is the point of this script.
    """
    E = np.asarray(energies, float)
    spacing = np.diff(E)
    spacing = np.r_[spacing[0], spacing]
    sigma = width_frac * spacing
    Eg = np.linspace(E[0] - 3 * sigma[0], E[-1] + 3 * sigma[-1], n_grid)
    Nvals = np.zeros_like(Eg)
    for Ek, s in zip(E, sigma):
        Nvals += 0.5 * (1.0 + erf((Eg - Ek) / (np.sqrt(2.0) * s)))
    return Eg, Nvals


def abel_invert(E_grid, dN, prefactor=2.0, n_quad=300):
    """x(E) = prefactor * int N'(s)/sqrt(E-s) ds, with s = E - u^2.

    The prefactor is 2, not 1/pi: verified by round trip on
    V=(pi/2)^2 e^{2x}, where prefactor 2 recovers x(E) to 0.01% and
    1/pi returns 0.16 of it.
    """
    x = np.zeros_like(E_grid)
    E0 = E_grid[0]
    for i, E in enumerate(E_grid):
        u_max = np.sqrt(max(E - E0, 0.0))
        if u_max <= 0:
            continue
        ug = np.linspace(0.0, u_max, n_quad)
        x[i] = prefactor * 2.0 * np.trapezoid(np.interp(E - ug**2, E_grid, dN), ug)
    return np.maximum.accumulate(x)


def build_potential(energies, width_frac=0.5, n_grid=6000):
    Eg, Nvals = smooth_counting(energies, width_frac, n_grid)
    dN = np.gradient(Nvals, Eg)
    x = abel_invert(Eg, dN)
    keep = np.r_[True, np.diff(x) > 0]
    xs, Es = x[keep], Eg[keep]
    return interp1d(xs, Es, kind="linear", fill_value=(Es[0], Es[-1]),
                    bounds_error=False), xs[-1]


def solve_spectrum(V_of_x, x_max, n_grid=4000, n_eig=NLEV):
    x = np.linspace(0.0, x_max, n_grid)
    dx = x[1] - x[0]
    diag = 2.0 / dx**2 + V_of_x(x)
    off = -1.0 / dx**2 * np.ones(n_grid - 1)
    ev = eigh_tridiagonal(diag, off, select="i",
                          select_range=(0, n_eig - 1), eigvals_only=True)
    return np.sort(ev)


def run(energies, width_frac):
    V, xm = build_potential(energies, width_frac)
    return solve_spectrum(V, xm)


# ------------------------------------------------------------------ self-check
def selfcheck(width_frac):
    """Same machinery on a potential whose spectrum is known exactly."""
    spec = solve_spectrum(lambda x: A_ASYMP * np.exp(2 * x), 4.0, n_grid=6000)
    rec = run(spec, width_frac)
    return float(np.sqrt(np.mean((rec / spec - 1) ** 2)))


# ------------------------------------------------------------------ main
print(f"Computing first {NLEV} zeta zeros...")
zeros = np.array([float(mp.zetazero(k).imag) for k in range(1, NLEV + 1)])
E_n = zeros ** 2 / 4.0
print(f"  E_1 = {E_n[0]:.4f}   E_N = {E_n[-1]:.4f}")

print("\nSweeping the one free parameter (smoothing width, in units of the")
print("local level spacing). A real measurement would not move:")
print(f"\n{'width':>6s} {'mean ratio(n>15)':>17s} {'RMS':>8s} {'self-check RMS':>16s}")
print("-" * 52)
means, rmss = [], []
for wf in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
    r = run(E_n, wf) / E_n
    base = selfcheck(wf)
    means.append(r[15:].mean())
    rmss.append(float(np.sqrt(np.mean((r - 1) ** 2))))
    print(f"{wf:6.1f} {r[15:].mean():17.4f} {100*rmss[-1]:7.1f}% {100*base:15.1f}%")

print("\n" + "=" * 62)
print(f"mean ratio spans {min(means):.3f} .. {max(means):.3f}")
print(f"RMS spans       {100*min(rmss):.1f}% .. {100*max(rmss):.1f}%")
print("The span contains both 'Wu-Sprung fails' and 'Wu-Sprung works'.")
print("=> This construction does not identify the answer. No single")
print("   number from it is evidence for or against the conjecture.")
print("=" * 62)
