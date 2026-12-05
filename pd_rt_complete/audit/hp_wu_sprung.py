#!/usr/bin/env python3
"""
Wu-Sprung potential reconstruction + exact spectrum test.

1. Build V(x) from first N zeta zeros via inverse WKB / Abel transform
2. Solve -psi'' + V(x) psi = E psi exactly via finite differences
3. Compare eigenvalues to t_n^2 / 4

If Wu-Sprung works: exact spectrum matches zeros.
If not: V is semiclassically correct only, and HP needs a different operator.
"""
import numpy as np
import mpmath as mp
from scipy.interpolate import interp1d
from scipy.linalg import eigh_tridiagonal

mp.mp.dps = 30

# --- 1. Target eigenvalues ---
N = 30
print(f"Computing first {N} zeta zeros...")
zeros = np.array([float(mp.zetazero(k).imag) for k in range(1, N+1)])
E_n = zeros**2 / 4.0
print(f"  E_1 = {E_n[0]:.4f}  (=t_1^2/4, t_1={zeros[0]:.4f})")
print(f"  E_N = {E_n[-1]:.4f}  (=t_N^2/4, t_N={zeros[-1]:.4f})")
print(f"  E_N / E_1 = {E_n[-1]/E_n[0]:.2f}")

# --- 2. Build Wu-Sprung potential via inverse WKB ---
# Smoothed density: rho(E) = sum Gaussian(E - E_n, sigma)
sigma = 0.5
E_min, E_max = E_n[0] - 5*sigma, E_n[-1] + 5*sigma
E_grid = np.linspace(E_min, E_max, 4000)

rho = np.zeros_like(E_grid)
for E_k in E_n:
    rho += np.exp(-((E_grid - E_k)**2) / (2*sigma**2)) / (sigma * np.sqrt(2*np.pi))

# x(E) = (1/pi) integral_0^E rho(s)/sqrt(E-s) ds
print(f"\nComputing inverse Abel transform on {len(E_grid)} grid points...")
x_E = np.zeros_like(E_grid)
for i, E in enumerate(E_grid):
    if E <= E_grid[0]:
        continue
    mask = E_grid < E
    s = E_grid[mask]
    r = rho[mask]
    den = np.sqrt(E - s)
    den = np.maximum(den, 1e-10)  # avoid singularity at s=E
    x_E[i] = np.trapezoid(r / den, s) / np.pi

print(f"  x(E_1) = {x_E[E_grid >= E_n[0]].min():.4f}")
print(f"  x(E_N) = {x_E.max():.4f}")

# --- 3. Invert to get V(x) ---
# Only keep monotone-increasing portion of x_E
# (x_E should be monotone; if not, sort)
if np.all(np.diff(x_E) < 0):
    print("  WARNING: x(E) is decreasing. Flipping.")
    x_E = -x_E
# For stable interpolation, keep strictly increasing x
mask = np.r_[True, np.diff(x_E) > 0]
x_E_clean = x_E[mask]
E_grid_clean = E_grid[mask]
V_of_x = interp1d(x_E_clean, E_grid_clean, kind='cubic',
                  fill_value='extrapolate', bounds_error=False)

# --- 4. Solve -psi'' + V psi = E psi via finite differences ---
x_max = x_E_clean[-1] * 1.05
n_grid = 2000
x = np.linspace(1e-3, x_max, n_grid)
dx = x[1] - x[0]
V = V_of_x(x)
V = np.maximum(V, 0.0)  # clip numerical negatives

print(f"\nSolving {n_grid}x{n_grid} tridiagonal eigenvalue problem...")
diag = 2/dx**2 + V
off = -1/dx**2 * np.ones(n_grid - 1)
eigenvalues = eigh_tridiagonal(diag, off, select='i',
                                select_range=(0, N-1), eigvals_only=True)
eigenvalues = np.sort(eigenvalues)

# --- 5. Compare ---
print(f"\n{'n':>3s} {'E_n = t_n^2/4':>16s} {'Eigenvalue':>16s} {'ratio':>10s} {'delta':>10s}")
print("-" * 60)
ratios = []
for i in range(N):
    r = eigenvalues[i] / E_n[i] if E_n[i] > 0 else float('nan')
    ratios.append(r)
    print(f"{i+1:>3d} {E_n[i]:>16.4f} {eigenvalues[i]:>16.4f} {r:>10.4f} "
          f"{eigenvalues[i]-E_n[i]:>+10.4f}")

ratios = np.array(ratios)
print(f"\nRMS ratio deviation from 1.0: {np.sqrt(np.mean((ratios-1)**2)):.4f}")
print(f"Max |ratio - 1|:               {np.max(np.abs(ratios-1)):.4f}")
print(f"n where ratio is closest to 1: {np.argmin(np.abs(ratios-1))+1}")

# Trend: does WKB get better or worse with n?
from scipy.stats import linregress
s, icpt, rv, pv, se = linregress(np.arange(1, N+1), ratios)
print(f"\nRatio trend with n: slope={s:+.5f} (p={pv:.3f})")
if pv < 0.05 and s > 0:
    print("  WKB gets WORSE with increasing n (small-n regime is more accurate)")
elif pv < 0.05 and s < 0:
    print("  WKB gets BETTER with increasing n (asymptotic regime)")
else:
    print("  No clear trend — random scatter")

# --- 6. Bonus: does the potential have V(x) ~ (pi/2)^2 e^{2x} asymptotics? ---
print(f"\nAsymptotic check: Wu-Sprung predicted V(x) ~ (pi/2)^2 e^{{2x}}")
print(f"  Actual V at x = 1, 2, 3, 4:")
for xv in [1, 2, 3, 4]:
    if xv < x_max:
        v = float(V_of_x(xv))
        pred = (np.pi/2)**2 * np.exp(2*xv)
        print(f"    V({xv}) = {v:>10.2f}   predicted = {pred:>12.2f}   ratio = {v/pred:.3f}")

# --- 7. Verdict ---
print("\n" + "="*60)
print("VERDICT")
print("="*60)
rmse = float(np.sqrt(np.mean((ratios-1)**2)))
if rmse < 0.02:
    print(f"  Exact spectrum matches zeros to {rmse*100:.1f}%! Wu-Sprung CONFIRMED.")
    print("  This would be a publishable numerical result (to my knowledge, not")
    print("  been verified this precisely for the first 30 zeros).")
elif rmse < 0.10:
    print(f"  Close match: {rmse*100:.1f}% RMS. Wu-Sprung is semiclassically exact.")
    print("  Exact quantum corrections are order-{:.1f}%, growing with n.".format(rmse*100))
elif rmse < 0.30:
    print(f"  Moderate match: {rmse*100:.1f}% RMS. Wu-Sprung captures qualitative")
    print("  structure but not the exact spectrum. Consistent with literature.")
else:
    print(f"  Poor match: {rmse*100:.1f}% RMS. Wu-Sprung inverse construction")
    print("  or the exact spectrum solve has issues. Needs debugging.")
