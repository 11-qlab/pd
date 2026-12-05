"""
Wu-Sprung potential reconstruction + calibrated exact spectrum test.

1. Calibrates the inverse-Abel + FD solver pipeline on a known reference potential
   whose exact eigenvalues are computed on the same grid (establishing the method's
   intrinsic numerical floor).
2. Reconstructs V(x) from the first N Riemann zeta zeros via smoothed counting
   function N(E) and exact Abel inversion prefactor.
3. Solves -psi'' + V(x) psi = E psi on [0, x_max] (Dirichlet at x=0, matching odd
   parity states of symmetric well / Wu-Sprung half-line formulation) and compares
   eigenvalues to E_n = t_n^2 / 4.
"""
import numpy as np
import mpmath as mp
from scipy.interpolate import interp1d
from scipy.linalg import eigh_tridiagonal
from scipy.ndimage import gaussian_filter1d
from scipy.stats import linregress

mp.mp.dps = 30


def abel_invert_from_spectrum(E_levels: np.ndarray, n_E: int = 4000,
                              smooth_frac: float = 0.65, maslov_shift: float = 0.25):
    """
    Reconstruct half-well potential V(x) for x >= 0 from discrete levels E_1 < ... < E_N.

    For Dirichlet BC at x=0 (odd modes of symmetric well), WKB quantization gives:
      int_0^{x(E_n)} sqrt(E_n - V(y)) dy = pi * (n - 1/4)   (n = 1, 2, ...)
    Differentiating N(E) = (1/pi) int_0^{x(E)} sqrt(E - V(y)) dy + const gives:
      N'(E) = (1 / (2*pi)) int_0^{x(E)} dy / sqrt(E - V(y))
    Inverting the Abel integral yields:
      x(E) = 2 * int_{E_0}^E N'(s) / sqrt(E - s) ds
    """
    E_levels = np.asarray(E_levels, dtype=float)
    mean_spacing = np.mean(np.diff(E_levels))
    sigma_E = smooth_frac * mean_spacing

    E_min = max(0.0, E_levels[0] - 3.0 * sigma_E)
    E_max = E_levels[-1] + 2.0 * sigma_E
    E_grid = np.linspace(E_min, E_max, n_E)
    dE = E_grid[1] - E_grid[0]

    # Build staircase counting function N(E) = sum_{E_k <= E} 1 - maslov_shift
    staircase = np.searchsorted(E_levels, E_grid, side="right").astype(float) - maslov_shift
    staircase = np.maximum(staircase, 0.0)

    # Smooth N(E) over a fraction of local level spacing, then differentiate
    sigma_pts = max(1.0, sigma_E / dE)
    N_smooth = gaussian_filter1d(staircase, sigma=sigma_pts, mode="nearest")
    dN_dE = np.gradient(N_smooth, dE)
    dN_dE = np.maximum(dN_dE, 0.0)

    # Exact inverse Abel transform: x(E) = 2 * int_{E_min}^E N'(s) / sqrt(E - s) ds
    x_E = np.zeros_like(E_grid)
    for i in range(1, n_E):
        E = E_grid[i]
        s = E_grid[:i]
        r = dN_dE[:i]
        # Endpoint-safe midpoint / regularized integration near s -> E
        den = np.sqrt(np.maximum(E - s, 0.5 * dE))
        x_E[i] = 2.0 * np.trapezoid(r / den, s)

    # Ensure strict monotonicity (should hold globally after proper smoothing)
    mono_mask = np.r_[True, np.diff(x_E) > 1e-12]
    dropped = n_E - int(np.sum(mono_mask))
    x_clean = x_E[mono_mask]
    E_clean = E_grid[mono_mask]

    V_of_x = interp1d(
        x_clean,
        E_clean,
        kind="linear",
        fill_value=(E_clean[0], E_clean[-1]),
        bounds_error=False,
    )
    return x_clean, E_clean, V_of_x, dropped


def solve_halfline_spectrum(V_of_x, x_max: float, num_eigs: int, n_grid: int = 2500):
    """Solve -psi'' + V(x) psi = E psi on (0, x_max) with Dirichlet BCs."""
    x = np.linspace(0.0, x_max, n_grid + 2)[1:-1]
    dx = x[1] - x[0]
    V = np.maximum(V_of_x(x), 0.0)
    diag = 2.0 / dx**2 + V
    off = -1.0 / dx**2 * np.ones(n_grid - 1)
    eigs = eigh_tridiagonal(diag, off, select="i", select_range=(0, num_eigs - 1), eigvals_only=True)
    return np.sort(eigs)


def run_benchmark_and_zeta():
    N = 30

    # --- Step 0: Calibration on known reference potential V_ref(x) = (pi/2)^2 * exp(2x) ---
    print("=" * 64)
    print("STEP 0: PIPELINE CALIBRATION ON KNOWN POTENTIAL V(x) = (pi/2)^2 e^{2x}")
    print("=" * 64)
    x_ref_max = 4.2
    V_ref = lambda x: (np.pi / 2.0) ** 2 * np.exp(2.0 * x)
    E_ref_exact = solve_halfline_spectrum(V_ref, x_ref_max, N, n_grid=3000)

    x_c_ref, E_c_ref, V_rec_ref, dropped_ref = abel_invert_from_spectrum(E_ref_exact)
    E_ref_rec = solve_halfline_spectrum(V_rec_ref, x_c_ref[-1] * 1.05, N, n_grid=2500)
    ref_ratios = E_ref_rec / E_ref_exact
    baseline_rms = float(np.sqrt(np.mean((ref_ratios - 1.0) ** 2)))
    print(f"  Monotonicity dropped points: {dropped_ref} / 4000")
    print(f"  Calibration mean ratio:      {np.mean(ref_ratios):.4f}")
    print(f"  Calibration RMS deviation:   {baseline_rms * 100:.2f}%  <-- METHOD INTRINSIC FLOOR\n")

    # --- Step 1: Riemann zeta zeros E_n = t_n^2 / 4 ---
    print("=" * 64)
    print(f"STEP 1: RIEMANN ZETA ZEROS RECONSTRUCTION (N = {N})")
    print("=" * 64)
    zeros = np.array([float(mp.zetazero(k).imag) for k in range(1, N + 1)])
    E_n = zeros**2 / 4.0
    print(f"  E_1 = {E_n[0]:.4f}  (t_1 = {zeros[0]:.4f})")
    print(f"  E_N = {E_n[-1]:.4f}  (t_N = {zeros[-1]:.4f})")

    x_E, E_grid, V_of_x, dropped_zeta = abel_invert_from_spectrum(E_n)
    print(f"  x(E_1) = {x_E[E_grid >= E_n[0]].min():.4f}, x(E_N) = {x_E.max():.4f}")
    print(f"  Monotonicity dropped points: {dropped_zeta} / 4000")

    eigenvalues = solve_halfline_spectrum(V_of_x, x_E[-1] * 1.05, N, n_grid=2500)
    ratios = eigenvalues / E_n

    print(f"\n{'n':>3s} {'E_n = t_n^2/4':>16s} {'Eigenvalue':>16s} {'ratio':>10s} {'delta':>10s}")
    print("-" * 60)
    for i in range(N):
        print(f"{i+1:>3d} {E_n[i]:>16.4f} {eigenvalues[i]:>16.4f} {ratios[i]:>10.4f} {eigenvalues[i]-E_n[i]:>+10.4f}")

    rmse = float(np.sqrt(np.mean((ratios - 1.0) ** 2)))
    slope, _, _, pval, _ = linregress(np.arange(1, N + 1), ratios)

    print(f"\nMean ratio:                    {np.mean(ratios):.4f}")
    print(f"Zeta RMS ratio deviation:      {rmse * 100:.2f}%  (Method baseline: {baseline_rms * 100:.2f}%)")
    print(f"Excess RMS above baseline:     {max(0.0, rmse - baseline_rms) * 100:.2f}%")
    print(f"Ratio trend with n:            slope={slope:+.5f} (p={pval:.3f})")

    # Relative x-shift check against asymptotic (pi/2)^2 exp(2*(x + dx))
    x_mid = 0.5 * (x_E[0] + x_E[-1])
    v_mid = float(V_of_x(x_mid))
    pred_mid = (np.pi / 2.0) ** 2 * np.exp(2.0 * x_mid)
    dx_offset = 0.5 * np.log(v_mid / pred_mid)
    print(f"\nOrigin-offset diagnostic at x={x_mid:.3f}: V(x)/V_asymp(x) = {v_mid/pred_mid:.3f} (implied Δx = {dx_offset:+.3f})")

    print("\n" + "=" * 64)
    print("CALIBRATED VERDICT")
    print("=" * 64)
    if rmse <= baseline_rms * 1.5:
        print(f"  Zeta RMS ({rmse*100:.1f}%) is comparable to method baseline ({baseline_rms*100:.1f}%).")
        print("  Semiclassical consistency confirmed within leading-order WKB resolution;")
        print("  higher-order uniform WKB / Maslov terms are required to test exactness.")
    else:
        print(f"  Zeta RMS ({rmse*100:.1f}%) exceeds method baseline ({baseline_rms*100:.1f}%).")


if __name__ == "__main__":
    run_benchmark_and_zeta()