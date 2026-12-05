
#!/usr/bin/env python3
"""
Wu-Sprung Reconstruction Stability Laboratory
==============================================

Smooth Abel inversion + adaptive defect correction.

Features:
  1. Smooth Abel inversion
  2. Half-line Schrodinger eigensolver
  3. Adaptive damping and backtracking
  4. Independent damping sweep
  5. Low-energy / high-energy residual analysis
  6. Tail ratio and slope analysis
  7. Potential positivity and monotonicity diagnostics
  8. Convergence history
  9. CSV and JSON reports

Targets:
  - Exponential calibration potential
  - First 30 nontrivial Riemann zeta zeros

Run:
  python3 audit/hp_wu_sprung_v3.py

Optional:
  N_LEVELS=30 python3 audit/hp_wu_sprung_v3.py
"""

import os
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import mpmath as mp

from scipy.interpolate import UnivariateSpline, interp1d
from scipy.linalg import eigh_tridiagonal
from scipy.stats import linregress


# ============================================================
# CONFIGURATION
# ============================================================

mp.mp.dps = 40

N_LEVELS = int(os.getenv("N_LEVELS", "30"))

N_E = 1800
N_GRID = 2200

SPLINE_S = 0.02
MASLOV_SHIFT = 0.25

MAX_ITERATIONS = 10

INITIAL_DAMPING = 0.20
MIN_DAMPING = 0.003125
MAX_DAMPING = 0.50

DAMPING_VALUES = [
    0.025,
    0.05,
    0.10,
    0.20,
    0.30,
    0.50,
]

IMPROVEMENT_TOL = 1e-9

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "wu_sprung"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# UTILITIES
# ============================================================

def trapezoid(y, x):
    """NumPy-version-compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)

    return np.trapz(y, x)


def enforce_order(levels):
    """
    Enforce positive, strictly increasing levels.

    Uses a very small numerical gap rather than
    artificially shifting the entire spectrum.
    """

    levels = np.asarray(levels, dtype=float).copy()

    if not np.all(np.isfinite(levels)):
        raise ValueError("Non-finite spectrum values.")

    levels = np.maximum(levels, 1e-8)

    scale = max(float(np.median(levels)), 1.0)
    gap = scale * 1e-10

    for i in range(1, len(levels)):
        levels[i] = max(
            levels[i],
            levels[i - 1] + gap
        )

    return levels


def rms(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values ** 2)))


def spectrum_metrics(eigs, target):
    """
    Calculate independent spectral error measurements.
    """

    eigs = np.asarray(eigs, dtype=float)
    target = np.asarray(target, dtype=float)

    ratios = eigs / target
    residuals = ratios - 1.0

    n = len(target)

    low_end = min(10, n)
    tail_start = min(14, max(0, n - 1))

    low_error = rms(residuals[:low_end])
    tail_error = rms(residuals[tail_start:])

    slope, intercept, corr, pvalue, stderr = linregress(
        np.arange(1, n + 1),
        ratios
    )

    return {
        "rms": rms(residuals),
        "low_rms": low_error,
        "tail_rms": tail_error,
        "mean_ratio": float(np.mean(ratios)),
        "tail_mean_ratio": float(np.mean(ratios[tail_start:])),
        "ratio_slope": float(slope),
        "ratio_intercept": float(intercept),
        "ratio_r_squared": float(corr ** 2),
        "slope_pvalue": float(pvalue),
        "ratios": ratios,
        "residuals": residuals,
    }


# ============================================================
# SMOOTH ABEL INVERSION
# ============================================================

def smooth_abel_invert(
    E_levels,
    n_E=N_E,
    maslov_shift=MASLOV_SHIFT,
    spline_s=SPLINE_S,
):
    """
    Reconstruct a one-dimensional potential from
    a finite set of energy levels using smooth Abel inversion.

    Returns:
        x_clean
        E_clean
        V_of_x
    """

    E_levels = enforce_order(E_levels)

    N = len(E_levels)

    if N < 4:
        raise ValueError("At least four levels are required.")

    counts = (
        np.arange(1, N + 1, dtype=float)
        - maslov_shift
    )

    E_fit = np.concatenate([
        [0.0],
        E_levels
    ])

    y_fit = np.concatenate([
        [0.0],
        np.maximum(counts, 0.0)
    ])

    y_fit = (
        np.maximum.accumulate(y_fit)
        + 1e-5 * np.arange(len(y_fit))
    )

    u_fit = np.sqrt(E_fit)

    spline = UnivariateSpline(
        u_fit,
        y_fit,
        k=3,
        s=spline_s * N
    )

    E_min = max(
        1e-3,
        0.25 * float(E_levels[0])
    )

    E_max = float(E_levels[-1]) * 1.02

    E_grid = np.linspace(
        E_min,
        E_max,
        n_E
    )

    dE = E_grid[1] - E_grid[0]

    u_grid = np.sqrt(E_grid)

    dN_du = np.maximum(
        spline.derivative(1)(u_grid),
        1e-6
    )

    dN_dE = dN_du / (2.0 * u_grid)

    # --------------------------------------------------------
    # Abel integral
    # --------------------------------------------------------

    x_E = np.zeros_like(E_grid)

    for i in range(1, n_E):

        E = E_grid[i]

        s = E_grid[:i]

        density = dN_dE[:i]

        denominator = np.sqrt(
            np.maximum(
                E - s,
                0.5 * dE
            )
        )

        x_E[i] = 2.0 * trapezoid(
            density / denominator,
            s
        )

    # --------------------------------------------------------
    # Remove numerical non-monotonic points
    # --------------------------------------------------------

    monotonic = np.r_[
        True,
        np.diff(x_E) > 1e-12
    ]

    x_clean = x_E[monotonic]
    E_clean = E_grid[monotonic]

    if len(x_clean) < 2:

        raise RuntimeError(
            "Abel inversion produced insufficient "
            "monotonic reconstruction points."
        )

    x_end = float(x_clean[-1])
    V_end = float(E_clean[-1])

    k_tail = min(
        max(2, len(x_clean) // 7),
        len(x_clean) - 1
    )

    dx_tail = max(
        float(
            x_clean[-1]
            - x_clean[-1 - k_tail]
        ),
        1e-6
    )

    slope_logV = (
        np.log(max(float(E_clean[-1]), 1.0))
        -
        np.log(max(float(E_clean[-1 - k_tail]), 1.0))
    ) / dx_tail

    slope_logV = float(
        np.clip(slope_logV, 0.5, 4.0)
    )

    interpolator = interp1d(
        x_clean,
        E_clean,
        kind="linear",
        fill_value=(
            float(E_clean[0]),
            V_end
        ),
        bounds_error=False,
        assume_sorted=True
    )

    def V_of_x(x_val):

        x_arr = np.asarray(
            x_val,
            dtype=float
        )

        result = np.asarray(
            interpolator(x_arr)
        )

        high = x_arr > x_end

        tail = V_end * np.exp(
            np.clip(
                slope_logV * (x_arr - x_end),
                -100,
                100
            )
        )

        result = np.where(
            high,
            tail,
            result
        )

        return result

    return x_clean, E_clean, V_of_x


# ============================================================
# HALF-LINE SCHRODINGER SOLVER
# ============================================================

def solve_halfline_spectrum(
    V_of_x,
    x_max,
    num_eigs,
    n_grid=N_GRID
):
    """
    Solve:

        -d²psi/dx² + V(x)psi = E psi

    with Dirichlet boundary conditions.

    Units:
        hbar² / 2m = 1
    """

    if x_max <= 0:
        raise ValueError("x_max must be positive.")

    if n_grid <= num_eigs:
        raise ValueError(
            "Grid size must exceed eigenvalue count."
        )

    x = np.linspace(
        0.0,
        x_max,
        n_grid + 2
    )[1:-1]

    dx = x[1] - x[0]

    V = np.asarray(
        V_of_x(x),
        dtype=float
    )

    if not np.all(np.isfinite(V)):
        raise ValueError("Non-finite potential.")

    V = np.maximum(V, 0.0)

    diagonal = (
        2.0 / dx ** 2
        + V
    )

    off_diagonal = (
        -1.0 / dx ** 2
        * np.ones(n_grid - 1)
    )

    eigs = eigh_tridiagonal(
        diagonal,
        off_diagonal,
        select="i",
        select_range=(0, num_eigs - 1),
        eigvals_only=True
    )

    return np.sort(eigs)


# ============================================================
# POTENTIAL DIAGNOSTICS
# ============================================================

def potential_diagnostics(
    V_of_x,
    x_end
):
    """
    Check positivity and monotonicity.
    """

    x = np.linspace(
        0.0,
        x_end,
        500
    )

    V = np.asarray(
        V_of_x(x),
        dtype=float
    )

    dV = np.diff(V)

    return {
        "minimum_potential": float(np.min(V)),
        "maximum_potential": float(np.max(V)),
        "positive_fraction": float(
            np.mean(V >= 0)
        ),
        "decreasing_fraction": float(
            np.mean(dV < -1e-9)
        ),
        "increasing_fraction": float(
            np.mean(dV > 1e-9)
        ),
        "finite": bool(
            np.all(np.isfinite(V))
        ),
    }


# ============================================================
# COMPLETE FORWARD RECONSTRUCTION
# ============================================================

def evaluate_spectrum(
    E_input,
    E_target,
):
    """
    Reconstruct potential and calculate spectrum.
    """

    E_input = enforce_order(E_input)

    x_c, E_c, V_fn = smooth_abel_invert(
        E_input
    )

    x_max = max(
        float(x_c[-1]) * 1.20,
        1e-3
    )

    eigs = solve_halfline_spectrum(
        V_fn,
        x_max,
        len(E_target)
    )

    metrics = spectrum_metrics(
        eigs,
        E_target
    )

    diagnostics = potential_diagnostics(
        V_fn,
        float(x_c[-1])
    )

    return {
        "input": E_input.copy(),
        "eigs": eigs,
        "metrics": metrics,
        "potential": diagnostics,
        "x": x_c,
        "V": E_c,
        "V_fn": V_fn,
    }


# ============================================================
# DAMPING SWEEP
# ============================================================

def damping_sweep(
    E_target,
    baseline,
    dataset_name
):
    """
    Evaluate each damping factor independently
    using one correction from the original spectrum.
    """

    print(
        f"\n===== {dataset_name}: DAMPING SWEEP ====="
    )

    rows = []

    correction = (
        baseline["eigs"]
        - E_target
    )

    baseline_rms = baseline["metrics"]["rms"]

    for alpha in DAMPING_VALUES:

        candidate = enforce_order(
            E_target - alpha * correction
        )

        try:

            result = evaluate_spectrum(
                candidate,
                E_target
            )

            m = result["metrics"]

            accepted = (
                m["rms"]
                < baseline_rms - IMPROVEMENT_TOL
            )

            row = {
                "dataset": dataset_name,
                "alpha": alpha,
                "rms": m["rms"],
                "low_rms": m["low_rms"],
                "tail_rms": m["tail_rms"],
                "tail_mean_ratio": m["tail_mean_ratio"],
                "ratio_slope": m["ratio_slope"],
                "improved": accepted,
            }

            rows.append(row)

            print(
                f"alpha={alpha:.4f} "
                f"RMS={m['rms']*100:.4f}% "
                f"low={m['low_rms']*100:.4f}% "
                f"tail={m['tail_rms']*100:.4f}% "
                f"slope={m['ratio_slope']:+.6f} "
                f"{'IMPROVED' if accepted else 'REJECTED'}"
            )

        except Exception as exc:

            warnings.warn(
                f"Damping {alpha} failed: {exc}"
            )

            rows.append({
                "dataset": dataset_name,
                "alpha": alpha,
                "rms": None,
                "low_rms": None,
                "tail_rms": None,
                "tail_mean_ratio": None,
                "ratio_slope": None,
                "improved": False,
            })

    return rows


# ============================================================
# ADAPTIVE DEFECT CORRECTION
# ============================================================

def reconstruct_with_defect_correction(
    E_target,
    dataset_name,
    n_iters=MAX_ITERATIONS,
):
    """
    Adaptive damped fixed-point reconstruction.

    A candidate is accepted only when its actual
    forward reconstruction RMS improves.

    Failed steps trigger backtracking.
    """

    E_target = enforce_order(E_target)

    current_input = E_target.copy()

    current = evaluate_spectrum(
        current_input,
        E_target
    )

    history = []

    initial_metrics = current["metrics"]

    history.append({
        "iteration": 0,
        "alpha": 0.0,
        "rms": initial_metrics["rms"],
        "low_rms": initial_metrics["low_rms"],
        "tail_rms": initial_metrics["tail_rms"],
        "tail_mean_ratio": initial_metrics["tail_mean_ratio"],
        "ratio_slope": initial_metrics["ratio_slope"],
        "accepted": True,
    })

    alpha = INITIAL_DAMPING

    print(
        f"\n===== {dataset_name}: ADAPTIVE CORRECTION ====="
    )

    print(
        f"Initial RMS: {initial_metrics['rms']*100:.6f}%"
    )

    for iteration in range(1, n_iters + 1):

        correction = (
            current["eigs"]
            - E_target
        )

        accepted = False
        trial_alpha = alpha

        # ----------------------------------------------------
        # Backtracking line search
        # ----------------------------------------------------

        while trial_alpha >= MIN_DAMPING:

            candidate_input = enforce_order(
                current_input
                - trial_alpha * correction
            )

            try:

                candidate = evaluate_spectrum(
                    candidate_input,
                    E_target
                )

                candidate_rms = (
                    candidate["metrics"]["rms"]
                )

                current_rms = (
                    current["metrics"]["rms"]
                )

                if (
                    candidate_rms
                    < current_rms - IMPROVEMENT_TOL
                ):

                    accepted = True
                    break

            except Exception as exc:

                warnings.warn(
                    f"Iteration {iteration}, "
                    f"alpha={trial_alpha:.6f}: {exc}"
                )

            trial_alpha *= 0.5

        # ----------------------------------------------------
        # Stop if no improving step exists
        # ----------------------------------------------------

        if not accepted:

            print(
                f"Iteration {iteration}: "
                "NO IMPROVING STEP. STOPPING."
            )

            break

        current_input = candidate_input
        current = candidate

        m = current["metrics"]

        history.append({
            "iteration": iteration,
            "alpha": trial_alpha,
            "rms": m["rms"],
            "low_rms": m["low_rms"],
            "tail_rms": m["tail_rms"],
            "tail_mean_ratio": m["tail_mean_ratio"],
            "ratio_slope": m["ratio_slope"],
            "accepted": True,
        })

        print(
            f"Iteration {iteration:02d} | "
            f"alpha={trial_alpha:.6f} | "
            f"RMS={m['rms']*100:.6f}% | "
            f"low={m['low_rms']*100:.4f}% | "
            f"tail={m['tail_rms']*100:.4f}% | "
            f"tail ratio={m['tail_mean_ratio']:.6f} | "
            f"slope={m['ratio_slope']:+.7f}"
        )

        # Increase damping cautiously after success.
        alpha = min(
            trial_alpha * 1.25,
            MAX_DAMPING
        )

    return {
        "dataset": dataset_name,
        "target": E_target,
        "initial": None,
        "final": current,
        "history": history,
    }


# ============================================================
# REPORT GENERATION
# ============================================================

def save_history(results):

    path = OUTPUT_DIR / "convergence.csv"

    rows = []

    for result in results:

        for item in result["history"]:

            row = {
                "dataset": result["dataset"],
                **item
            }

            rows.append(row)

    if not rows:
        return

    with open(
        path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {path}")


def save_sweep(rows):

    if not rows:
        return

    path = OUTPUT_DIR / "damping_sweep.csv"

    with open(
        path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


def save_level_ratios(results):

    path = OUTPUT_DIR / "level_ratios.csv"

    rows = []

    for result in results:

        target = result["target"]

        initial = result["initial"]
        final = result["final"]

        for i in range(len(target)):

            rows.append({
                "dataset": result["dataset"],
                "level": i + 1,
                "target_energy": float(target[i]),
                "initial_eigenvalue": float(
                    initial["eigs"][i]
                ),
                "final_eigenvalue": float(
                    final["eigs"][i]
                ),
                "initial_ratio": float(
                    initial["eigs"][i] / target[i]
                ),
                "final_ratio": float(
                    final["eigs"][i] / target[i]
                ),
            })

    with open(
        path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


def save_potentials(results):

    for result in results:

        name = result["dataset"].lower()

        x = result["final"]["x"]
        V = result["final"]["V"]

        path = OUTPUT_DIR / f"{name}_potential.csv"

        with open(
            path,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "x",
                "V"
            ])

            writer.writerows(
                zip(
                    x.tolist(),
                    V.tolist()
                )
            )

        print(f"Saved: {path}")


def save_summary(results):

    summary = {}

    for result in results:

        summary[result["dataset"]] = {
            "initial": {
                k: v
                for k, v in result["initial"]["metrics"].items()
                if np.isscalar(v)
            },

            "final": {
                k: v
                for k, v in result["final"]["metrics"].items()
                if np.isscalar(v)
            },

            "potential_diagnostics": (
                result["final"]["potential"]
            ),

            "iterations": result["history"],
        }

    path = OUTPUT_DIR / "reconstruction_summary.json"

    with open(
        path,
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    print(f"Saved: {path}")


# ============================================================
# PRINT RESULTS
# ============================================================

def print_comparison(results):

    print("\n")
    print("=" * 100)
    print("WU-SPRUNG RECONSTRUCTION: FINAL COMPARISON")
    print("=" * 100)

    print(
        f"{'Dataset':<15}"
        f"{'Initial RMS':>14}"
        f"{'Final RMS':>14}"
        f"{'Low RMS':>13}"
        f"{'Tail RMS':>13}"
        f"{'Tail Ratio':>14}"
        f"{'Slope':>13}"
    )

    print("-" * 100)

    for result in results:

        a = result["initial"]["metrics"]
        b = result["final"]["metrics"]

        print(
            f"{result['dataset']:<15}"
            f"{a['rms']*100:>13.4f}%"
            f"{b['rms']*100:>13.4f}%"
            f"{b['low_rms']*100:>12.4f}%"
            f"{b['tail_rms']*100:>12.4f}%"
            f"{b['tail_mean_ratio']:>14.6f}"
            f"{b['ratio_slope']:>+13.6f}"
        )

    print("=" * 100)


def print_zeta_levels(result):

    target = result["target"]

    initial = result["initial"]["eigs"]
    final = result["final"]["eigs"]

    print("\nZETA PER-LEVEL RECONSTRUCTION")
    print("-" * 78)

    print(
        f"{'n':>4}"
        f"{'Target':>14}"
        f"{'Initial ratio':>17}"
        f"{'Final ratio':>17}"
        f"{'Final residual':>17}"
    )

    print("-" * 78)

    indices = sorted(
        set([
            0, 1, 2, 4, 9, 14, 19, 24,
            len(target) - 1
        ])
    )

    for i in indices:

        print(
            f"{i+1:>4}"
            f"{target[i]:>14.4f}"
            f"{initial[i]/target[i]:>17.6f}"
            f"{final[i]/target[i]:>17.6f}"
            f"{(final[i]/target[i]-1)*100:>16.4f}%"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    N = N_LEVELS

    print("=" * 76)
    print("WU-SPRUNG RECONSTRUCTION STABILITY LABORATORY")
    print("=" * 76)

    print(f"Levels:       {N}")
    print(f"Abel grid:    {N_E}")
    print(f"Schrodinger:  {N_GRID}")
    print(f"Maslov shift: {MASLOV_SHIFT}")
    print(f"Iterations:   {MAX_ITERATIONS}")
    print(f"Output:       {OUTPUT_DIR}")

    # --------------------------------------------------------
    # Generate zeta-zero spectrum
    # --------------------------------------------------------

    print("\nGenerating Riemann zeta zeros...")

    zeros = np.array([
        float(mp.zetazero(k).imag)
        for k in range(1, N + 1)
    ])

    E_zeta = zeros ** 2 / 4.0

    heldout_zeta_test(E_zeta)

    # --------------------------------------------------------
    # Calibration spectrum
    # --------------------------------------------------------

    print("Generating calibration spectrum...")

    V_ref = lambda x: (
        (np.pi / 2.0) ** 2
        * np.exp(2.0 * x)
    )

    E_ref = solve_halfline_spectrum(
        V_ref,
        x_max=4.2,
        num_eigs=N,
        n_grid=3500
    )

    datasets = [
        ("CALIBRATION", E_ref),
        ("ZETA", E_zeta),
    ]

    results = []
    all_sweep_rows = []

    # --------------------------------------------------------
    # Run both experiments
    # --------------------------------------------------------

    for dataset_name, target in datasets:

        print("\n" + "=" * 76)
        print(f"DATASET: {dataset_name}")
        print("=" * 76)

        target = enforce_order(target)

        baseline = evaluate_spectrum(
            target,
            target
        )

        print(
            f"Baseline RMS: "
            f"{baseline['metrics']['rms']*100:.6f}%"
        )

        # Independent damping sweep
        sweep_rows = damping_sweep(
            target,
            baseline,
            dataset_name
        )

        all_sweep_rows.extend(sweep_rows)

        # Adaptive reconstruction
        result = reconstruct_with_defect_correction(
            target,
            dataset_name
        )

        result["initial"] = baseline

        results.append(result)

    # --------------------------------------------------------
    # Reports
    # --------------------------------------------------------

    print_comparison(results)

    zeta_result = next(
        r for r in results
        if r["dataset"] == "ZETA"
    )

    print_zeta_levels(zeta_result)

    save_history(results)
    save_sweep(all_sweep_rows)
    save_level_ratios(results)
    save_potentials(results)
    save_summary(results)

    print("\nFINAL OUTPUT FILES")
    print("-" * 76)

    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(
                f"{path.name:<35} "
                f"{path.stat().st_size:>12} bytes"
            )

    print("\nExperiment completed.")
    print(
        "Note: numerical reconstruction is not proof "
        "of a zeta-zero spectral correspondence."
    )


def heldout_zeta_test(E_zeta, train_sizes=(15, 20, 25)):

    print("\n" + "=" * 76)
    print("OUT-OF-SAMPLE ZETA SPECTRAL PREDICTION")
    print("=" * 76)

    rows = []

    for n_train in train_sizes:

        E_train = E_zeta[:n_train]

        # Reconstruct using training levels only.
        x, _, V_fn = smooth_abel_invert(E_train)

        # Predict all levels, including unseen levels.
        predicted = solve_halfline_spectrum(
            V_fn,
            x_max=float(x[-1]) * 1.20,
            num_eigs=len(E_zeta),
            n_grid=N_GRID
        )

        ratios = predicted / E_zeta

        train_rms = rms(ratios[:n_train] - 1.0)

        heldout = ratios[n_train:]

        heldout_rms = (
            rms(heldout - 1.0)
            if len(heldout)
            else float("nan")
        )

        print(
            f"\nTraining levels: {n_train}"
            f"\nHeld-out levels: {len(heldout)}"
            f"\nTraining RMS:    {train_rms*100:.5f}%"
            f"\nHeld-out RMS:    {heldout_rms*100:.5f}%"
        )

        for i in range(n_train, len(E_zeta)):

            residual = ratios[i] - 1.0

            print(
                f"Level {i+1:3d} | "
                f"Target={E_zeta[i]:12.5f} | "
                f"Predicted={predicted[i]:12.5f} | "
                f"Residual={residual*100:+10.5f}%"
            )

            rows.append({
                "training_levels": n_train,
                "level": i + 1,
                "target": float(E_zeta[i]),
                "predicted": float(predicted[i]),
                "ratio": float(ratios[i]),
                "residual": float(residual),
            })

    path = OUTPUT_DIR / "heldout_zeta.csv"

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {path}")

if __name__ == "__main__":
    main()


# ============================================================
# OUT-OF-SAMPLE ZETA SPECTRAL PREDICTION
# ============================================================

