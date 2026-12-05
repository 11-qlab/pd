#!/usr/bin/env python3
"""
WU-SPRUNG V4: INDEPENDENT PREDICTIVE VALIDATION

Reuses the v3 Abel inversion and half-line Schrodinger solver.

Tests:
  1. Training-size sweep
  2. Common held-out levels 26-30
  3. Potential-tail sensitivity
  4. Computational-domain sensitivity
  5. Grid convergence
  6. Training-fitted smooth Weyl-law baseline

No held-out energies are used to reconstruct or tune a potential.
"""

import sys
import csv
import json
import math
from pathlib import Path

import numpy as np
import mpmath as mp
from scipy.optimize import brentq


# ------------------------------------------------------------
# PROJECT PATHS AND IMPORTS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"

sys.path.insert(0, str(AUDIT))

import hp_wu_sprung_v3gpt as wu


OUT = ROOT / "results" / "wu_sprung_v4"
OUT.mkdir(parents=True, exist_ok=True)

N_LEVELS = 30
TRAIN_SIZES = (8, 10, 12, 15, 18, 20, 22, 25)

COMMON_LEVELS = np.arange(25, 30)  # zero-based: levels 26-30

TAIL_TRAIN_SIZES = (15, 20, 25)
TAIL_MODES = (
    "exp_half",
    "exp_base",
    "exp_double",
    "constant",
    "linear",
)

DOMAIN_FACTORS = (1.10, 1.20, 1.40)
GRID_SIZES = (2200, 4400, 8800)

mp.mp.dps = 40


# ------------------------------------------------------------
# UTILITIES
# ------------------------------------------------------------

def rms(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values ** 2)))


def write_csv(filename, rows):
    path = OUT / filename

    if not rows:
        print("WARNING: no rows for", filename)
        return

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


def finite_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


# ------------------------------------------------------------
# ZETA DATA
# ------------------------------------------------------------

def generate_zeta_energies():
    print("Generating first", N_LEVELS, "zeta ordinates...")

    ordinates = np.array([
        float(mp.zetazero(k).imag)
        for k in range(1, N_LEVELS + 1)
    ])

    energies = ordinates ** 2 / 4.0

    return ordinates, energies


# ------------------------------------------------------------
# RECONSTRUCTION CACHE
# ------------------------------------------------------------

def reconstruct_training_set(E, n_train):
    """
    Reconstruct from training levels only.

    The held-out energies are never passed to the inversion.
    """

    training = E[:n_train]

    x, V_samples, V_fn = wu.smooth_abel_invert(training)

    return {
        "x": np.asarray(x, dtype=float),
        "V": np.asarray(V_samples, dtype=float),
        "V_fn": V_fn,
        "x_end": float(x[-1]),
    }


# ------------------------------------------------------------
# ALTERNATIVE POTENTIAL TAILS
# ------------------------------------------------------------

def make_tail_function(x, V, mode):
    """
    Preserve the reconstructed potential inside its domain.

    Change only its extrapolation beyond x[-1].
    """

    x = np.asarray(x, dtype=float)
    V = np.asarray(V, dtype=float)

    x_end = float(x[-1])
    V_end = float(V[-1])

    k_tail = min(
        max(2, len(x) // 7),
        len(x) - 1
    )

    dx = max(
        float(x[-1] - x[-1 - k_tail]),
        1e-6
    )

    estimated_log_slope = (
        np.log(max(float(V[-1]), 1.0))
        - np.log(max(float(V[-1 - k_tail]), 1.0))
    ) / dx

    estimated_log_slope = float(
        np.clip(estimated_log_slope, 0.5, 4.0)
    )

    local_linear_slope = max(
        0.0,
        float(
            (V[-1] - V[-1 - k_tail])
            / dx
        )
    )

    def potential(q):
        q = np.asarray(q, dtype=float)

        result = np.interp(
            q,
            x,
            V,
            left=float(V[0]),
            right=V_end
        )

        high = q > x_end

        if np.any(high):
            distance = q[high] - x_end

            if mode == "exp_half":
                k = 0.5 * estimated_log_slope
                tail = V_end * np.exp(
                    np.clip(k * distance, -100, 100)
                )

            elif mode == "exp_base":
                k = estimated_log_slope
                tail = V_end * np.exp(
                    np.clip(k * distance, -100, 100)
                )

            elif mode == "exp_double":
                k = 2.0 * estimated_log_slope
                tail = V_end * np.exp(
                    np.clip(k * distance, -100, 100)
                )

            elif mode == "constant":
                tail = np.full_like(distance, V_end)

            elif mode == "linear":
                tail = (
                    V_end
                    + local_linear_slope * distance
                )

            else:
                raise ValueError("Unknown tail mode: " + mode)

            result = np.array(result, copy=True)
            result[high] = tail

        return result

    return potential


# ------------------------------------------------------------
# SPECTRAL SOLVER
# ------------------------------------------------------------

def predict_spectrum(
    reconstruction,
    n_grid=2200,
    domain_factor=1.20,
    tail_mode=None,
):
    x = reconstruction["x"]
    V = reconstruction["V"]

    if tail_mode is None:
        V_fn = reconstruction["V_fn"]
    else:
        V_fn = make_tail_function(
            x,
            V,
            tail_mode
        )

    x_max = float(x[-1]) * domain_factor

    return wu.solve_halfline_spectrum(
        V_fn,
        x_max=x_max,
        num_eigs=N_LEVELS,
        n_grid=n_grid
    )


# ------------------------------------------------------------
# ERROR METRICS
# ------------------------------------------------------------

def prediction_metrics(predicted, target, n_train):
    predicted = np.asarray(predicted, dtype=float)
    target = np.asarray(target, dtype=float)

    residual = predicted / target - 1.0

    heldout = residual[n_train:]

    common = residual[COMMON_LEVELS]

    return {
        "training_rms_pct": 100.0 * rms(residual[:n_train]),
        "heldout_rms_pct": 100.0 * rms(heldout),
        "common_26_30_rms_pct": 100.0 * rms(common),
        "max_abs_common_pct": 100.0 * float(
            np.max(np.abs(common))
        ),
    }


# ------------------------------------------------------------
# TEST 1: TRAINING-SIZE SWEEP
# ------------------------------------------------------------

def training_size_experiment(E, cache):
    print("\n" + "=" * 76)
    print("TEST 1: TRAINING-SIZE SWEEP")
    print("=" * 76)

    summary_rows = []
    prediction_rows = []

    for n_train in TRAIN_SIZES:
        print("\nTraining levels:", n_train)

        reconstruction = cache[n_train]

        predicted = predict_spectrum(
            reconstruction,
            n_grid=2200,
            domain_factor=1.20
        )

        metrics = prediction_metrics(
            predicted,
            E,
            n_train
        )

        row = {
            "training_levels": n_train,
            "heldout_levels": N_LEVELS - n_train,
            **metrics,
        }

        summary_rows.append(row)

        print(
            "All held-out RMS: %.6f%%"
            % metrics["heldout_rms_pct"]
        )

        print(
            "Common levels 26-30 RMS: %.6f%%"
            % metrics["common_26_30_rms_pct"]
        )

        for i in range(n_train, N_LEVELS):
            residual = predicted[i] / E[i] - 1.0

            prediction_rows.append({
                "training_levels": n_train,
                "level": i + 1,
                "target_energy": float(E[i]),
                "predicted_energy": float(predicted[i]),
                "residual_pct": float(residual * 100.0),
            })

    write_csv(
        "training_size_sweep.csv",
        summary_rows
    )

    write_csv(
        "heldout_predictions.csv",
        prediction_rows
    )

    return summary_rows


# ------------------------------------------------------------
# TEST 2: POTENTIAL-TAIL SENSITIVITY
# ------------------------------------------------------------

def tail_sensitivity_experiment(E, cache):
    print("\n" + "=" * 76)
    print("TEST 2: POTENTIAL-TAIL SENSITIVITY")
    print("=" * 76)

    rows = []

    for n_train in TAIL_TRAIN_SIZES:
        reconstruction = cache[n_train]

        for mode in TAIL_MODES:
            predicted = predict_spectrum(
                reconstruction,
                n_grid=4400,
                domain_factor=1.20,
                tail_mode=mode
            )

            metrics = prediction_metrics(
                predicted,
                E,
                n_train
            )

            row = {
                "training_levels": n_train,
                "tail_model": mode,
                "grid_points": 4400,
                "domain_factor": 1.20,
                **metrics,
            }

            rows.append(row)

            print(
                "train=%2d tail=%-12s common RMS=%8.4f%%"
                % (
                    n_train,
                    mode,
                    metrics["common_26_30_rms_pct"]
                )
            )

    write_csv(
        "tail_sensitivity.csv",
        rows
    )

    return rows


# ------------------------------------------------------------
# TEST 3: COMPUTATIONAL-DOMAIN SENSITIVITY
# ------------------------------------------------------------

def domain_sensitivity_experiment(E, cache):
    print("\n" + "=" * 76)
    print("TEST 3: COMPUTATIONAL-DOMAIN SENSITIVITY")
    print("=" * 76)

    rows = []

    for n_train in TAIL_TRAIN_SIZES:
        reconstruction = cache[n_train]

        for factor in DOMAIN_FACTORS:
            predicted = predict_spectrum(
                reconstruction,
                n_grid=4400,
                domain_factor=factor
            )

            metrics = prediction_metrics(
                predicted,
                E,
                n_train
            )

            row = {
                "training_levels": n_train,
                "domain_factor": factor,
                "grid_points": 4400,
                **metrics,
            }

            rows.append(row)

            print(
                "train=%2d domain=%4.2f common RMS=%8.4f%%"
                % (
                    n_train,
                    factor,
                    metrics["common_26_30_rms_pct"]
                )
            )

    write_csv(
        "domain_sensitivity.csv",
        rows
    )

    return rows


# ------------------------------------------------------------
# TEST 4: GRID CONVERGENCE
# ------------------------------------------------------------

def grid_convergence_experiment(E, cache):
    print("\n" + "=" * 76)
    print("TEST 4: SCHRODINGER GRID CONVERGENCE")
    print("=" * 76)

    rows = []

    for n_train in TAIL_TRAIN_SIZES:
        reconstruction = cache[n_train]

        for grid in GRID_SIZES:
            predicted = predict_spectrum(
                reconstruction,
                n_grid=grid,
                domain_factor=1.20
            )

            metrics = prediction_metrics(
                predicted,
                E,
                n_train
            )

            row = {
                "training_levels": n_train,
                "grid_points": grid,
                "domain_factor": 1.20,
                **metrics,
            }

            rows.append(row)

            print(
                "train=%2d grid=%5d common RMS=%8.4f%%"
                % (
                    n_train,
                    grid,
                    metrics["common_26_30_rms_pct"]
                )
            )

    write_csv(
        "grid_convergence.csv",
        rows
    )

    return rows


# ------------------------------------------------------------
# TEST 5: TRAINING-FITTED WEYL-LAW BASELINE
# ------------------------------------------------------------

def weyl_count(T):
    """
    Smooth leading Riemann-von Mangoldt counting function.

    N(T) approximately:
      T/(2*pi) * (log(T/(2*pi)) - 1) + 7/8
    """

    T = np.asarray(T, dtype=float)

    q = np.maximum(
        T / (2.0 * np.pi),
        1e-12
    )

    return (
        q * (np.log(q) - 1.0)
        + 0.875
    )


def weyl_baseline(E, n_train):
    """
    Fit affine correction to the smooth Weyl count
    using training levels only, then invert it.
    """

    T_train = 2.0 * np.sqrt(E[:n_train])

    indices = np.arange(
        1,
        n_train + 1,
        dtype=float
    )

    W_train = weyl_count(T_train)

    slope, intercept = np.polyfit(
        W_train,
        indices,
        1
    )

    if not np.isfinite(slope) or slope <= 0:
        raise RuntimeError(
            "Weyl baseline produced invalid slope."
        )

    predictions = np.full(
        N_LEVELS,
        np.nan,
        dtype=float
    )

    predictions[:n_train] = E[:n_train]

    for i in range(n_train, N_LEVELS):
        target_index = float(i + 1)

        def objective(T):
            return (
                slope * float(weyl_count(T))
                + intercept
                - target_index
            )

        lo = 1e-8
        hi = max(
            100.0,
            float(T_train[-1]) * 2.0
        )

        while objective(hi) < 0:
            hi *= 2.0

            if hi > 1e8:
                raise RuntimeError(
                    "Weyl inversion failed to bracket root."
                )

        T_pred = brentq(
            objective,
            lo,
            hi,
            maxiter=500
        )

        predictions[i] = T_pred ** 2 / 4.0

    return predictions, float(slope), float(intercept)


def weyl_experiment(E):
    print("\n" + "=" * 76)
    print("TEST 5: TRAINING-FITTED WEYL-LAW BASELINE")
    print("=" * 76)

    rows = []
    prediction_rows = []

    for n_train in TRAIN_SIZES:
        predicted, slope, intercept = weyl_baseline(
            E,
            n_train
        )

        residual = predicted / E - 1.0

        heldout = residual[n_train:]
        common = residual[COMMON_LEVELS]

        row = {
            "training_levels": n_train,
            "weyl_slope": slope,
            "weyl_intercept": intercept,
            "heldout_rms_pct": (
                100.0 * rms(heldout)
            ),
            "common_26_30_rms_pct": (
                100.0 * rms(common)
            ),
        }

        rows.append(row)

        print(
            "train=%2d heldout RMS=%8.4f%% common RMS=%8.4f%%"
            % (
                n_train,
                row["heldout_rms_pct"],
                row["common_26_30_rms_pct"]
            )
        )

        for i in range(n_train, N_LEVELS):
            prediction_rows.append({
                "training_levels": n_train,
                "level": i + 1,
                "target_energy": float(E[i]),
                "predicted_energy": float(predicted[i]),
                "residual_pct": float(residual[i] * 100.0),
            })

    write_csv(
        "weyl_baseline.csv",
        rows
    )

    write_csv(
        "weyl_predictions.csv",
        prediction_rows
    )

    return rows


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():
    print("=" * 76)
    print("WU-SPRUNG V4: INDEPENDENT PREDICTIVE VALIDATION")
    print("=" * 76)

    print("Project:", ROOT)
    print("Output:", OUT)
    print("Levels:", N_LEVELS)
    print("Training sizes:", TRAIN_SIZES)
    print("Common held-out levels: 26-30")
    print("Grid sizes:", GRID_SIZES)

    _, E = generate_zeta_energies()

    print("\nReconstructing training-only potentials...")

    cache = {}

    for n_train in TRAIN_SIZES:
        print("  Training size:", n_train)

        cache[n_train] = reconstruct_training_set(
            E,
            n_train
        )

    training_rows = training_size_experiment(
        E,
        cache
    )

    tail_rows = tail_sensitivity_experiment(
        E,
        cache
    )

    domain_rows = domain_sensitivity_experiment(
        E,
        cache
    )

    grid_rows = grid_convergence_experiment(
        E,
        cache
    )

    weyl_rows = weyl_experiment(E)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    best_training = min(
        training_rows,
        key=lambda r: r["common_26_30_rms_pct"]
    )

    best_weyl = min(
        weyl_rows,
        key=lambda r: r["common_26_30_rms_pct"]
    )

    summary = {
        "experiment": "Wu-Sprung V4 validation",
        "levels": N_LEVELS,
        "common_heldout_levels": [26, 27, 28, 29, 30],
        "training_sizes": list(TRAIN_SIZES),
        "best_common_range_reconstruction": best_training,
        "best_common_range_weyl_baseline": best_weyl,
        "files": [
            "training_size_sweep.csv",
            "heldout_predictions.csv",
            "tail_sensitivity.csv",
            "domain_sensitivity.csv",
            "grid_convergence.csv",
            "weyl_baseline.csv",
            "weyl_predictions.csv",
        ],
        "interpretation_warning": (
            "Finite-spectrum inverse reconstruction is not unique. "
            "Predictions depend on smoothing, tail assumptions, "
            "boundary conditions and numerical domain. "
            "These experiments do not establish a zeta-zero "
            "spectral correspondence or prove the Riemann hypothesis."
        ),
    }

    summary_path = OUT / "summary.json"

    with summary_path.open("w") as f:
        json.dump(
            summary,
            f,
            indent=2,
            default=lambda o: (
                float(o)
                if isinstance(o, np.floating)
                else int(o)
            )
        )

    print("\n" + "=" * 76)
    print("V4 FINAL SUMMARY")
    print("=" * 76)

    print(
        "Best reconstruction common RMS: %.6f%%"
        % best_training["common_26_30_rms_pct"]
    )

    print(
        "Best reconstruction training size:",
        best_training["training_levels"]
    )

    print(
        "Best Weyl baseline common RMS: %.6f%%"
        % best_weyl["common_26_30_rms_pct"]
    )

    print("Summary:", summary_path)
    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
