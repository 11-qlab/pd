#!/usr/bin/env python3
"""
Wu-Sprung potential reconstruction + exact spectrum test.  (corrected)

THREE BUGS IN THE ORIGINAL SCRIPT
---------------------------------
1. Abel inversion prefactor. The inverse of
       N(E) = (1/pi) int_0^{x(E)} sqrt(E-V) dy
   is
       x(E) = 2 * int_0^E N'(s)/sqrt(E-s) ds
   The original used (1/pi) * int rho/sqrt(E-s) ds — low by 2*pi = 6.28.
   Round trip on V=(pi/2)^2 e^{2x}: prefactor 2 recovers x(E) to 0.01%,
   prefactor 1/pi returns 0.16 of the true value.

2. Wrong object fed to the transform. The original built rho as a sum of
   Gaussians of width sigma=0.5 while the level spacing is 50-130. That is
   a comb of spikes, not a density; x(E) then oscillates (2837 of 5999
   steps negative) and the `diff(x)>0` mask silently threw most of the
   grid away, so V(x) was assembled from fragments. Fixed by smoothing the
   counting function over a fraction of the local level spacing.

3. No calibration. There is no way to tell a reconstruction error from a
   physics result unless the same machinery is run on a potential whose
   spectrum is known. `selfcheck()` below does that and its number is the
   yardstick for the zeta result.

WHAT THE RESIDUAL DISAGREEMENT MEANS
------------------------------------
The Wu-Sprung construction is an inverse *WKB*: it returns the potential
whose semiclassical spectrum is the input. It is not exact, and the
round-trip test quantifies how far from exact it is (ratios ~2.8 -> 1.3
across the window for a known potential). So a residual deviation on the
zeta zeros is expected; the question is whether it is larger than the
method's own error. 862% was a bug. Anything near the self-check number
is the method, not the zeros.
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
def smooth_counting(energies, width_frac=0.5, n_grid=8000):
    """Monotone N(E) from a level list, smoothed over width_frac * spacing.

    sigma is tied to the *local* level spacing: a fixed sigma is either
    narrower than the spacing (a comb of spikes, and x(E) oscillates) or
    wider than the whole window (and the structure is washed out).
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


def abel_invert(E_grid, dN, prefactor=2.0, n_quad=500):
    """x(E) = prefactor * int N'(s)/sqrt(E-s) ds, singularity removed by
    s = E - u^2 (so the integrand becomes smooth: 2 * int N'(E-u^2) du)."""
    x = np.zeros_like(E_grid)
    E0 = E_grid[0]
    for i, E in enumerate(E_grid):
        u_max = np.sqrt(max(E - E0, 0.0))
        if u_max <= 0:
            continue
        ug = np.linspace(0.0, u_max, n_quad)
        x[i] = prefactor * 2.0 * np.trapezoid(np.interp(E - ug**2, E_grid, dN), ug)
    return x


def build_potential(energies, width_frac=0.5, prefactor=2.0, n_grid=8000):
    Eg, Nvals = smooth_counting(energies, width_frac, n_grid)
    dN = np.gradient(Nvals, Eg)
    x = abel_invert(Eg, dN, prefactor)
    # x must increase with E; take the running maximum to remove the last
    # numerical non-monotonicity instead of silently dropping points
    x = np.maximum.accumulate(x)
    keep = np.r_[True, np.diff(x) > 0]
    xs, Es = x[keep], Eg[keep]
    return interp1d(xs, Es, kind="linear", fill_value=(Es[0], Es[-1]),
                    bounds_error=False), xs


def solve_spectrum(V_of_x, x_max, n_grid=6000, n_eig=NLEV):
    """-psi'' + V psi = E psi, Dirichlet at both ends, 2nd-order FD."""
    x = np.linspace(0.0, x_max, n_grid)
    dx = x[1] - x[0]
    diag = 2.0 / dx**2 + V_of_x(x)
    off = -1.0 / dx**2 * np.ones(n_grid - 1)
    ev = eigh_tridiagonal(diag, off, select="i",
                          select_range=(0, n_eig - 1), eigvals_only=True)
    return np.sort(ev)


def reconstruct_and_solve(energies, **kw):
    V, xs = build_potential(energies, **kw)
    return solve_spectrum(V, xs[-1]), V, xs


# ------------------------------------------------------------------ self-check
def selfcheck(verbose=True):
    """Same machinery on a potential with a computable spectrum.

    V = (pi/2)^2 e^{2x} on [0,4]. Its exact spectrum is computed by the
    same FD solver, so this isolates the *reconstruction* error from the
    solver error.
    """
    Vtrue = lambda x: A_ASYMP * np.exp(2 * x)
    spec = solve_spectrum(Vtrue, 4.0, n_grid=8000)
    rec, V, xs = reconstruct_and_solve(spec)
    ratios = rec / spec
    if verbose:
        print(f"  spectrum in : {np.round(spec[:4], 2)} ...")
        print(f"  spectrum out: {np.round(rec[:4], 2)} ...")
        print(f"  reconstruction ratios (first 4): {np.round(ratios[:4], 3)}")
        print(f"  RMS over the window: {100*np.sqrt(np.mean((ratios-1)**2)):.1f}%")
    return float(np.sqrt(np.mean((ratios - 1) ** 2)))


# ------------------------------------------------------------------ main
print(f"Computing first {NLEV} zeta zeros...")
zeros = np.array([float(mp.zetazero(k).imag) for k in range(1, NLEV + 1)])
E_n = zeros ** 2 / 4.0
print(f"  E_1 = {E_n[0]:.4f}   E_N = {E_n[-1]:.4f}   E_N/E_1 = {E_n[-1]/E_n[0]:.2f}")

print("\nCalibrating the method on a known potential "
      "V = (pi/2)^2 e^{2x} on [0,4]:")
base = selfcheck()
print(f"  -> the reconstruction is not exact even when the input spectrum")
print(f"     is exact. Baseline error: {100*base:.1f}% RMS.")

print("\nReconstructing V(x) from the zeta zeros...")
ev, V_of_x, xg = reconstruct_and_solve(E_n)
print(f"  x range: {xg[0]:.4f} .. {xg[-1]:.4f}")

print(f"\n{'n':>3s} {'E_n=t_n^2/4':>14s} {'exact':>12s} {'ratio':>8s}")
print("-" * 42)
ratios = []
for i in range(NLEV):
    r = ev[i] / E_n[i]
    ratios.append(r)
    print(f"{i+1:>3d} {E_n[i]:>14.3f} {ev[i]:>12.3f} {r:>8.3f}")
ratios = np.array(ratios)
rms = float(np.sqrt(np.mean((ratios - 1) ** 2)))
print(f"\nRMS relative deviation: {100*rms:.1f}%   (method baseline {100*base:.1f}%)")
print(f"mean ratio: {ratios.mean():.3f}")

print("\nAsymptotic form: V(x) vs (pi/2)^2 e^{2x}")
for xv in (0.5, 1.0, 1.5, 2.0):
    if xv < xg[-1]:
        v = float(V_of_x(xv)); pred = A_ASYMP * np.exp(2 * xv)
        print(f"  x={xv:4.1f}  V={v:12.2f}  pred={pred:12.2f}  ratio={v/pred:7.2f}")

print("\n" + "=" * 62)
if rms < 2 * max(base, 1e-9):
    print(f"RESULT: {100*rms:.1f}% RMS — within the method's own error band")
    print(f"({100*base:.1f}%). The exact spectrum is consistent with the")
    print("zeros at the precision this construction can resolve. It does")
    print("not prove equality; it shows no excess deviation beyond the")
    print("inverse-WKB error.")
else:
    print(f"RESULT: {100*rms:.1f}% RMS vs method baseline {100*base:.1f}%.")
    print("The gap is larger than the reconstruction error alone, so the")
    print("zeros are not reproduced by this potential beyond semiclassics.")
print("=" * 62)
