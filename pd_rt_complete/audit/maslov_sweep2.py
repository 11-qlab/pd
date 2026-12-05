#!/usr/bin/env python3
"""Sweep maslov_shift using smooth monotone PCHIP counting N(E) and upper tail extrapolation."""
import numpy as np
import mpmath as mp
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.linalg import eigh_tridiagonal
from scipy.stats import linregress

mp.mp.dps = 30


def abel_invert_pchip(
    E_levels: np.ndarray,
    n_E: int = 4000,
    maslov_shift: float = 0.25,
):
    E_levels = np.asarray(E_levels, dtype=float)
    # Counting values at discrete levels: n = 1..N -> count = n - maslov_shift
    y_nodes = np.arange(1, len(E_levels) + 1, dtype=float) - maslov_shift
    # Anchor at E = 0 with count = 0 so N(E) starts cleanly from 0
    E_knots = np.concatenate([[0.0], E_levels])
    y_knots = np.concatenate([[0.0], np.maximum(y_nodes, 1e-6)])
    # Enforce strict monotonicity on y_knots for PCHIP
    y_knots = np.maximum.accumulate(y_knots) + 1e-6 * np.arange(len(y_knots))

    pchip_N = PchipInterpolator(E_knots, y_knots, extrapolate=True)
    dN_dE_fn = pchip_N.derivative()

    E_min = float(E_levels[0]) * 0.5
    E_max = float(E_levels[-1]) * 1.05
    E_grid = np.linspace(E_min, E_max, n_E)
    dE = float(E_grid[1] - E_grid[0])

    dN_dE = np.maximum(dN_dE_fn(E_grid), 0.0)

    x_E = np.zeros_like(E_grid)
    for i in range(1, n_E):
        E = E_grid[i]
        s = E_grid[:i]
        r = dN_dE[:i]
        den = np.sqrt(np.maximum(E - s, 0.5 * dE))
        x_E[i] = 2.0 * np.trapezoid(r / den, s)

    mono_mask = np.r_[True, np.diff(x_E) > 1e-12]
    dropped = n_E - int(np.sum(mono_mask))
    x_clean = x_E[mono_mask]
    E_clean = E_grid[mono_mask]

    # Estimate local exponential growth rate d(ln V)/dx near upper end for smooth tail
    if len(x_clean) >= 10 and x_clean[-1] > x_clean[-10]:
        dv_dx = (np.log(max(E_clean[-1], 1.0)) - np.log(max(E_clean[-10], 1.0))) / (
            x_clean[-1] - x_clean[-10]
        )
        tail_slope = float(np.clip(dv_dx, 0.0, 4.0))
    else:
        tail_slope = 2.0

    x_end = float(x_clean[-1])
    V_end = float(E_clean[-1])

    def V_of_x(x_val):
        x_arr = np.asarray(x_val, dtype=float)
        base_interp = interp1d(
            x_clean,
            E_clean,
            kind="linear",
            fill_value=(E_clean[0], V_end),
            bounds_error=False,
        )
        out = base_interp(x_arr)
        hi = x_arr > x_end
        if np.any(hi):
            out[hi] = V_end * np.exp(tail_slope * (x_arr[hi] - x_end))
        return out

    return x_clean, E_clean, V_of_x, dropped


def solve_halfline_spectrum(
    V_of_x, x_max: float, num_eigs: int, n_grid: int = 2500
):
    x = np.linspace(0.0, x_max, n_grid + 2)[1:-1]
    dx = x[1] - x[0]
    V = np.maximum(V_of_x(x), 0.0)
    diag = 2.0 / dx**2 + V
    off = -1.0 / dx**2 * np.ones(n_grid - 1)
    eigs = eigh_tridiagonal(
        diag, off, select="i", select_range=(0, num_eigs - 1), eigvals_only=True
    )
    return np.sort(eigs)


def run_maslov_sweep(N: int = 30):
    print("Computing first", N, "zeta zeros...")
    zeros = np.array([float(mp.zetazero(k).imag) for k in range(1, N + 1)])
    E_n = zeros**2 / 4.0

    V_ref = lambda x: (np.pi / 2.0) ** 2 * np.exp(2.0 * x)
    E_ref = solve_halfline_spectrum(V_ref, x_max=4.2, num_eigs=N, n_grid=3000)

    shifts = [0.00, 0.125, 0.25, 0.375, 0.50, 0.75]
    n_idx = np.arange(1, N + 1)

    print(
        f"\n{'shift':>7s} | {'Calib Mean':>10s} {'Calib RMS':>10s} {'Drop':>6s} | "
        f"{'Zeta Mean':>10s} {'Zeta RMS':>9s} {'Mean(n>=15)':>12s} {'Slope':>9s}"
    )
    print("-" * 90)

    detail_rows = {}
    for nu in shifts:
        x_c, _, V_c, drop_c = abel_invert_pchip(E_ref, maslov_shift=nu)
        eigs_c = solve_halfline_spectrum(V_c, x_c[-1] * 1.15, N, n_grid=2500)
        r_c = eigs_c / E_ref
        cal_mean = float(np.mean(r_c))
        cal_rms = float(np.sqrt(np.mean((r_c - 1.0) ** 2)))

        x_z, _, V_z, _ = abel_invert_pchip(E_n, maslov_shift=nu)
        eigs_z = solve_halfline_spectrum(V_z, x_z[-1] * 1.15, N, n_grid=2500)
        r_z = eigs_z / E_n
        z_mean = float(np.mean(r_z))
        z_rms = float(np.sqrt(np.mean((r_z - 1.0) ** 2)))
        z_tail = float(np.mean(r_z[14:]))
        slope, _, _, _, _ = linregress(n_idx, r_z)

        detail_rows[nu] = r_z
        print(
            f"{nu:>7.3f} | {cal_mean:>10.4f} {cal_rms*100:>9.2f}% {drop_c:>6d} | "
            f"{z_mean:>10.4f} {z_rms*100:>8.2f}% {z_tail:>12.4f} {slope:>+9.5f}"
        )

    print("\nPer-level ratio E_rec / E_n across key Maslov conventions:")
    print(f"{'n':>3s} {'nu=0.00':>12s} {'nu=0.25':>12s} {'nu=0.50':>12s}")
    print("-" * 44)
    for i in [0, 1, 2, 4, 9, 14, 19, 24, 29]:
        print(
            f"{i+1:>3d} {detail_rows[0.00][i]:>12.4f} "
            f"{detail_rows[0.25][i]:>12.4f} {detail_rows[0.50][i]:>12.4f}"
        )


if __name__ == "__main__":
    run_maslov_sweep()
