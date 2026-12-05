#!/usr/bin/env python3
"""
Smooth + Iterative Defect-Corrected Wu-Sprung Reconstruction Audit.
"""
import numpy as np
import mpmath as mp
from scipy.interpolate import UnivariateSpline, interp1d
from scipy.linalg import eigh_tridiagonal
from scipy.stats import linregress

mp.mp.dps = 30


def smooth_abel_invert(
    E_levels: np.ndarray,
    n_E: int = 5000,
    maslov_shift: float = 0.25,
    spline_s: float = 0.02,
):
    E_levels = np.maximum.accumulate(np.asarray(E_levels, dtype=float))
    # Ensure strictly increasing levels for clean spline fitting
    E_levels = E_levels + 1e-4 * np.arange(len(E_levels))
    N = len(E_levels)
    counts = np.arange(1, N + 1, dtype=float) - maslov_shift

    E_fit = np.concatenate([[0.0], E_levels])
    y_fit = np.concatenate([[0.0], np.maximum(counts, 0.0)])
    y_fit = np.maximum.accumulate(y_fit) + 1e-5 * np.arange(len(y_fit))

    u_fit = np.sqrt(E_fit)
    spl = UnivariateSpline(u_fit, y_fit, k=3, s=spline_s * N)

    E_min = max(1e-3, 0.25 * float(E_levels[0]))
    E_max = float(E_levels[-1]) * 1.02
    E_grid = np.linspace(E_min, E_max, n_E)
    dE = float(E_grid[1] - E_grid[0])

    u_grid = np.sqrt(E_grid)
    dN_du = np.maximum(spl.derivative(1)(u_grid), 1e-6)
    dN_dE = dN_du / (2.0 * u_grid)

    x_E = np.zeros_like(E_grid)
    for i in range(1, n_E):
        E = E_grid[i]
        s = E_grid[:i]
        r = dN_dE[:i]
        den = np.sqrt(np.maximum(E - s, 0.5 * dE))
        x_E[i] = 2.0 * np.trapezoid(r / den, s)

    mono = np.r_[True, np.diff(x_E) > 1e-12]
    x_clean = x_E[mono]
    E_clean = E_grid[mono]

    if len(x_clean) < 2:
        x_clean = np.array([0.0, 1.0])
        E_clean = np.array([float(E_levels[0]), float(E_levels[-1])])

    k_tail = min(max(2, len(x_clean) // 7), len(x_clean) - 1)
    dx_tail = max(float(x_clean[-1] - x_clean[-1 - k_tail]), 1e-6)
    slope_logV = (
        np.log(max(float(E_clean[-1]), 1.0))
        - np.log(max(float(E_clean[-1 - k_tail]), 1.0))
    ) / dx_tail
    slope_logV = float(np.clip(slope_logV, 0.5, 4.0))
    x_end, V_end = float(x_clean[-1]), float(E_clean[-1])

    interp_fn = interp1d(
        x_clean,
        E_clean,
        kind="linear",
        fill_value=(float(E_clean[0]), V_end),
        bounds_error=False,
    )

    def V_of_x(x_val):
        x_arr = np.asarray(x_val, dtype=float)
        out = interp_fn(x_arr)
        hi = x_arr > x_end
        if np.any(hi):
            out[hi] = V_end * np.exp(slope_logV * (x_arr[hi] - x_end))
        return out

    return x_clean, E_clean, V_of_x


def solve_halfline_spectrum(V_of_x, x_max: float, num_eigs: int, n_grid: int = 3000):
    x = np.linspace(0.0, x_max, n_grid + 2)[1:-1]
    dx = x[1] - x[0]
    V = np.maximum(V_of_x(x), 0.0)
    diag = 2.0 / dx**2 + V
    off = -1.0 / dx**2 * np.ones(n_grid - 1)
    eigs = eigh_tridiagonal(
        diag, off, select="i", select_range=(0, num_eigs - 1), eigvals_only=True
    )
    return np.sort(eigs)


def reconstruct_with_defect_correction(
    E_target: np.ndarray, n_iters: int = 2, maslov_shift: float = 0.25
):
    E_eff = E_target.copy()
    history = []
    for it in range(n_iters + 1):
        x_c, _, V_fn = smooth_abel_invert(E_eff, maslov_shift=maslov_shift)
        eigs = solve_halfline_spectrum(V_fn, x_c[-1] * 1.20, len(E_target))
        ratios = eigs / E_target
        rms = float(np.sqrt(np.mean((ratios - 1.0) ** 2)))
        history.append((it, ratios.copy(), rms, float(np.mean(ratios[14:]))))
        E_eff = np.maximum(E_eff - 0.5 * (eigs - E_target), 1.0)
        E_eff = np.maximum.accumulate(E_eff) + 1e-3 * np.arange(len(E_eff))
    return history


def main():
    N = 30
    zeros = np.array([float(mp.zetazero(k).imag) for k in range(1, N + 1)])
    E_zeta = zeros**2 / 4.0

    V_ref = lambda x: (np.pi / 2.0) ** 2 * np.exp(2.0 * x)
    E_ref = solve_halfline_spectrum(V_ref, x_max=4.2, num_eigs=N, n_grid=3500)

    print("=" * 72)
    print("CALIBRATION vs ZETA ZEROS: SMOOTH ABEL + DEFECT CORRECTION (nu = 0.25)")
    print("=" * 72)
    cal_hist = reconstruct_with_defect_correction(E_ref, n_iters=2, maslov_shift=0.25)
    zeta_hist = reconstruct_with_defect_correction(E_zeta, n_iters=2, maslov_shift=0.25)

    print(
        f"{'Iter':>4s} | {'Calib RMS':>10s} {'Calib Tail(n>=15)':>18s} | "
        f"{'Zeta RMS':>10s} {'Zeta Tail(n>=15)':>18s}"
    )
    print("-" * 72)
    for (it, _, c_rms, c_tail), (_, _, z_rms, z_tail) in zip(cal_hist, zeta_hist):
        print(
            f"{it:>4d} | {c_rms*100:>9.2f}% {c_tail:>18.4f} | "
            f"{z_rms*100:>9.2f}% {z_tail:>18.4f}"
        )

    r0 = zeta_hist[0][1]
    r2 = zeta_hist[-1][1]
    slope0, _, _, p0, _ = linregress(np.arange(1, N + 1), r0)
    slope2, _, _, p2, _ = linregress(np.arange(1, N + 1), r2)

    print("\nPer-level Zeta Ratios (Iter 0 Leading WKB vs Iter 2 Corrected):")
    print(f"{'n':>3s} {'E_n':>12s} {'Ratio(Iter 0)':>15s} {'Ratio(Iter 2)':>15s}")
    print("-" * 50)
    for i in [0, 1, 2, 4, 9, 14, 19, 24, 29]:
        print(f"{i+1:>3d} {E_zeta[i]:>12.4f} {r0[i]:>15.4f} {r2[i]:>15.4f}")

    print(
        f"\nIter 0 slope: {slope0:+.5f} (p={p0:.3f}) | "
        f"Iter 2 slope: {slope2:+.5f} (p={p2:.3f})"
    )


if __name__ == "__main__":
    main()
