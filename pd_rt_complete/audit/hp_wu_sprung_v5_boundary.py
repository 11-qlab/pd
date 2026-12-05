#!/usr/bin/env python3
"""
V5: Wu-Sprung boundary-condition and eigenfunction validation.

Tests:
  1. Expanding-domain eigenvalue convergence at approximately fixed dx.
  2. Probability mass near the artificial right boundary.
  3. Potential barrier relative to each eigenenergy.
  4. Classical turning-point locations.
  5. Grid convergence at a fixed physical domain.

Uses the existing V3 Abel reconstruction. Does not modify V3.
"""

from pathlib import Path
import csv
import json
import math
import sys

import numpy as np
import mpmath as mp
from scipy.linalg import eigh_tridiagonal
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"
OUT = ROOT / "results" / "wu_sprung_v5"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(AUDIT))
import hp_wu_sprung_v3gpt as wu


# ---------------- Configuration ----------------

N_LEVELS = 30
TRAIN_LEVELS = 15

# Domain is expressed as a multiple of the reconstructed x endpoint.
DOMAIN_FACTORS = [1.10, 1.20, 1.40, 1.80, 2.40, 3.20]

# This is the reference grid size at domain factor 1.20.
REFERENCE_GRID = 4400
REFERENCE_FACTOR = 1.20

# Fixed-domain grid convergence.
GRID_TEST_FACTOR = 1.80
GRID_SIZES = [2200, 4400, 6600]

TAIL_FRACTION = 0.05


# ---------------- Input energies ----------------

def get_zeta_energies(count):
    """E_n = gamma_n^2 / 4, using the first nontrivial zeta zeros."""
    values = []
    for n in range(1, count + 1):
        gamma = float(mp.im(mp.zetazero(n)))
        values.append(gamma * gamma / 4.0)
    return np.asarray(values, dtype=float)


# ---------------- Reconstruction adapter ----------------

def make_potential(E_train):
    """
    Call the V3 Abel reconstruction.

    Supports either:
      (x, callable_potential)
      (callable_potential, x)
      (x, V_array)
      (dict containing x and V/potential)
    """

    result = wu.smooth_abel_invert(
        E_train,
        n_E=getattr(wu, "N_E", 1800),
        maslov_shift=getattr(wu, "MASLOV_SHIFT", 0.25),
        spline_s=getattr(wu, "SPLINE_S", 0.02),
    )

    x = None
    values = None
    callable_fn = None

    if isinstance(result, dict):
        for key in ("x", "x_grid", "positions"):
            if key in result:
                x = np.asarray(result[key], dtype=float)
                break
        for key in ("V", "potential", "V_values"):
            if key in result:
                values = np.asarray(result[key], dtype=float)
                break
        for key in ("V_of_x", "potential_fn", "callable"):
            if key in result and callable(result[key]):
                callable_fn = result[key]
                break

    elif isinstance(result, (tuple, list)):
        for item in result:
            if callable(item):
                callable_fn = item
            elif isinstance(item, (list, np.ndarray)):
                arr = np.asarray(item)
                if arr.ndim == 1 and arr.size > 5:
                    if x is None:
                        x = np.asarray(arr, dtype=float)
                    else:
                        values = np.asarray(arr, dtype=float)

    elif callable(result):
        callable_fn = result

    if callable_fn is not None:
        if x is None:
            raise RuntimeError(
                "V3 returned a potential function but no x grid. "
                "Inspect smooth_abel_invert return values."
            )
        x_end = float(np.max(x))

        def V_of_x(points):
            points = np.asarray(points, dtype=float)
            return np.asarray(callable_fn(points), dtype=float)

        return x, V_of_x, "V3 callable potential"

    if x is None or values is None:
        raise RuntimeError(
            "Could not interpret V3 smooth_abel_invert output. "
            "Expected x and potential array or callable. "
            f"Returned type: {type(result)}"
        )

    # Array-return fallback: interpolate the reconstructed potential and
    # continue it with an exponential tail, matching the V3 tail convention.
    order = np.argsort(x)
    x = x[order]
    values = values[order]

    valid = np.isfinite(x) & np.isfinite(values)
    x = x[valid]
    values = values[valid]

    if len(x) < 10:
        raise RuntimeError("Too few valid reconstructed potential points.")

    interp = PchipInterpolator(x, values, extrapolate=False)
    x_end = float(x[-1])
    v_end = max(float(values[-1]), 1e-12)

    slope = (values[-1] - values[-2]) / max(x[-1] - x[-2], 1e-12)
    exponent = slope / v_end
    exponent = float(np.clip(exponent, 0.5, 4.0))

    def V_of_x(points):
        points = np.asarray(points, dtype=float)
        out = np.empty_like(points)

        inside = points <= x_end
        out[inside] = interp(points[inside])

        outside = ~inside
        if np.any(outside):
            distance = points[outside] - x_end
            exponent_arg = np.clip(exponent * distance, -100.0, 100.0)
            out[outside] = v_end * np.exp(exponent_arg)

        return np.maximum(out, 0.0)

    return x, V_of_x, "PCHIP plus exponential-tail fallback"


# ---------------- Finite-difference eigensolver ----------------

def solve_with_eigenvectors(V_of_x, x_max, n_grid, n_eigs):
    """
    Dirichlet finite-difference problem on (0, x_max):
        -psi'' + V(x) psi = E psi

    The endpoints are excluded from the interior grid, so psi=0 at both
    boundaries. Eigenvectors returned by eigh_tridiagonal are Euclidean
    normalized; their squared entries are directly usable as discrete
    probability weights.
    """
    x = np.linspace(0.0, x_max, n_grid + 2)[1:-1]
    dx = float(x[1] - x[0])

    V = np.asarray(V_of_x(x), dtype=float)
    if not np.all(np.isfinite(V)):
        raise RuntimeError("Non-finite potential encountered.")
    V = np.maximum(V, 0.0)

    diagonal = 2.0 / dx**2 + V
    off_diagonal = np.full(n_grid - 1, -1.0 / dx**2)

    eigvals, eigvecs = eigh_tridiagonal(
        diagonal,
        off_diagonal,
        select="i",
        select_range=(0, n_eigs - 1),
        eigvals_only=False,
        check_finite=False,
    )

    return x, V, eigvals, eigvecs, dx


# ---------------- Diagnostics ----------------

def turning_point(x, V, energy):
    """Return first sampled crossing from V<E to V>=E."""
    mask = V >= energy
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return None

    i = int(indices[0])
    if i == 0:
        return float(x[0])

    x0, x1 = float(x[i - 1]), float(x[i])
    v0, v1 = float(V[i - 1]), float(V[i])

    if abs(v1 - v0) < 1e-14:
        return x1

    fraction = (energy - v0) / (v1 - v0)
    return x0 + fraction * (x1 - x0)


def state_diagnostics(x, V, eigvals, eigvecs, x_max):
    rows = []
    n = len(x)
    tail_start = max(0, int((1.0 - TAIL_FRACTION) * n))

    for j, energy in enumerate(eigvals):
        probability = np.square(eigvecs[:, j])
        probability /= max(float(np.sum(probability)), 1e-300)

        tail_probability = float(np.sum(probability[tail_start:]))
        endpoint_probability = float(probability[-1])

        tp = turning_point(x, V, float(energy))
        if tp is None:
            forbidden_distance = None
        else:
            forbidden_distance = float(x[-1] - tp)

        boundary_V = float(V[-1])
        barrier_ratio = boundary_V / max(float(energy), 1e-300)

        rows.append({
            "level": j + 1,
            "energy": float(energy),
            "boundary_potential": boundary_V,
            "boundary_V_over_E": barrier_ratio,
            "boundary_is_forbidden": bool(boundary_V > energy),
            "turning_point_x": tp,
            "forbidden_distance_to_boundary": forbidden_distance,
            "last_5pct_probability": tail_probability,
            "last_grid_point_probability": endpoint_probability,
        })

    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def relative_change(new, old):
    return np.abs(new - old) / np.maximum(np.abs(new), 1e-14)


# ---------------- Main experiment ----------------

def main():
    print("=" * 72)
    print("WU-SPRUNG V5: BOUNDARY AND EIGENFUNCTION VALIDATION")
    print("=" * 72)

    E_all = get_zeta_energies(N_LEVELS)
    E_train = E_all[:TRAIN_LEVELS]

    x_recon, V_of_x, potential_mode = make_potential(E_train)
    x_end = float(np.max(x_recon))

    print(f"Potential mode: {potential_mode}")
    print(f"Training levels: {TRAIN_LEVELS}")
    print(f"Reconstruction endpoint: {x_end:.8g}")

    # Approximate reference dx, preserved as the domain expands.
    reference_xmax = REFERENCE_FACTOR * x_end
    reference_dx = reference_xmax / (REFERENCE_GRID + 1)

    print(f"Reference dx: {reference_dx:.8g}")
    print("\n[1/2] Expanding-domain test")

    domain_rows = []
    diagnostic_rows = []
    previous_eigs = None
    previous_factor = None
    previous_n_grid = None
    convergence_rows = []

    for factor in DOMAIN_FACTORS:
        x_max = factor * x_end
        n_grid = max(500, int(round(x_max / reference_dx)) - 1)

        x, V, eigs, vecs, dx = solve_with_eigenvectors(
            V_of_x, x_max, n_grid, N_LEVELS
        )

        diagnostics = state_diagnostics(x, V, eigs, vecs, x_max)

        if previous_eigs is None:
            max_shift = None
            median_shift = None
            max_shift_first10 = None
        else:
            shifts = relative_change(eigs, previous_eigs)
            max_shift = float(np.max(shifts))
            median_shift = float(np.median(shifts))
            max_shift_first10 = float(np.max(shifts[:10]))

            for i, shift in enumerate(shifts):
                convergence_rows.append({
                    "previous_factor": previous_factor,
                    "current_factor": factor,
                    "previous_n_grid": previous_n_grid,
                    "current_n_grid": n_grid,
                    "level": i + 1,
                    "previous_energy": float(previous_eigs[i]),
                    "current_energy": float(eigs[i]),
                    "relative_energy_change": float(shift),
                })

        domain_rows.append({
            "domain_factor": factor,
            "x_max": x_max,
            "n_grid": n_grid,
            "dx": dx,
            "E1": float(eigs[0]),
            "E10": float(eigs[9]),
            "E15": float(eigs[14]),
            "E30": float(eigs[29]),
            "max_relative_shift_vs_previous": max_shift,
            "median_relative_shift_vs_previous": median_shift,
            "max_shift_first10_vs_previous": max_shift_first10,
            "V_boundary_over_E30": float(V[-1] / eigs[-1]),
            "level30_last5pct_probability":
                diagnostics[-1]["last_5pct_probability"],
        })

        for row in diagnostics:
            diagnostic_rows.append({
                "domain_factor": factor,
                "x_max": x_max,
                **row,
            })

        print(
            f"factor={factor:4.2f}  grid={n_grid:5d}  dx={dx:.3e}  "
            f"E1={eigs[0]:.8g}  E30={eigs[-1]:.8g}  "
            f"V(L)/E30={V[-1]/eigs[-1]:.3g}  "
            f"tail5%(level30)="
            f"{diagnostics[-1]['last_5pct_probability']:.3e}"
        )

        previous_eigs = eigs.copy()
        previous_factor = factor
        previous_n_grid = n_grid

    write_csv(OUT / "domain_convergence.csv", domain_rows)
    write_csv(OUT / "eigenvalue_shifts.csv", convergence_rows)
    write_csv(OUT / "eigenfunction_diagnostics.csv", diagnostic_rows)

    # Save the detailed predictions for the largest domain.
    largest_factor = DOMAIN_FACTORS[-1]
    largest_xmax = largest_factor * x_end
    largest_grid = max(500, int(round(largest_xmax / reference_dx)) - 1)

    x, V, eigs, vecs, dx = solve_with_eigenvectors(
        V_of_x, largest_xmax, largest_grid, N_LEVELS
    )

    prediction_rows = []
    for i, (predicted, target) in enumerate(zip(eigs, E_all), start=1):
        prediction_rows.append({
            "level": i,
            "predicted_energy": float(predicted),
            "zeta_energy": float(target),
            "residual_percent":
                float(100.0 * (predicted - target) / target),
            "training_level": bool(i <= TRAIN_LEVELS),
        })
    write_csv(OUT / "largest_domain_predictions.csv", prediction_rows)

    # ---------------- Fixed-domain grid convergence ----------------

    print("\n[2/2] Fixed-domain grid convergence")

    fixed_xmax = GRID_TEST_FACTOR * x_end
    grid_rows = []
    fixed_grid_eigs = {}

    for n_grid in GRID_SIZES:
        x, V, eigs, vecs, dx = solve_with_eigenvectors(
            V_of_x, fixed_xmax, n_grid, N_LEVELS
        )
        fixed_grid_eigs[n_grid] = eigs

        grid_rows.append({
            "domain_factor": GRID_TEST_FACTOR,
            "x_max": fixed_xmax,
            "n_grid": n_grid,
            "dx": dx,
            "E1": float(eigs[0]),
            "E10": float(eigs[9]),
            "E15": float(eigs[14]),
            "E30": float(eigs[29]),
        })

        print(
            f"grid={n_grid:5d}  dx={dx:.3e}  "
            f"E1={eigs[0]:.8g}  E30={eigs[-1]:.8g}"
        )

    write_csv(OUT / "grid_convergence.csv", grid_rows)

    # Compare the finest grid with the next-finest grid.
    if len(GRID_SIZES) >= 2:
        coarse_n = GRID_SIZES[-2]
        fine_n = GRID_SIZES[-1]
        grid_delta = relative_change(
            fixed_grid_eigs[fine_n], fixed_grid_eigs[coarse_n]
        )
        grid_summary = {
            "coarse_grid": coarse_n,
            "fine_grid": fine_n,
            "max_relative_change_all_levels": float(np.max(grid_delta)),
            "median_relative_change_all_levels": float(np.median(grid_delta)),
            "max_relative_change_first10": float(np.max(grid_delta[:10])),
        }
    else:
        grid_summary = {}

    # Domain convergence summary: last two domain expansions.
    if len(domain_rows) >= 2:
        final_domain_shift = domain_rows[-1][
            "max_relative_shift_vs_previous"
        ]
        final_first10_shift = domain_rows[-1][
            "max_shift_first10_vs_previous"
        ]
    else:
        final_domain_shift = None
        final_first10_shift = None

    summary = {
        "experiment": "Wu-Sprung V5 boundary validation",
        "training_levels": TRAIN_LEVELS,
        "total_levels_compared": N_LEVELS,
        "potential_mode": potential_mode,
        "reconstruction_x_endpoint": x_end,
        "reference_dx": reference_dx,
        "domain_factors": DOMAIN_FACTORS,
        "domain_convergence_final_max_relative_shift":
            final_domain_shift,
        "domain_convergence_final_max_relative_shift_first10":
            final_first10_shift,
        "fixed_domain_grid_test_factor": GRID_TEST_FACTOR,
        "grid_convergence": grid_summary,
        "interpretation_rules": {
            "domain_stable": (
                "Eigenvalues should change very little between the final "
                "two domain expansions."
            ),
            "boundary_safe": (
                "The last-5%-probability should be small, and V(L)/E "
                "should be greater than one, preferably comfortably greater."
            ),
            "grid_stable": (
                "Eigenvalues should change very little when the grid is refined."
            ),
            "important": (
                "A small spectral residual alone is not evidence of a unique "
                "potential or a physical zeta-spectrum correspondence."
            ),
        },
        "files": [
            "domain_convergence.csv",
            "eigenvalue_shifts.csv",
            "eigenfunction_diagnostics.csv",
            "largest_domain_predictions.csv",
            "grid_convergence.csv",
        ],
    }

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("V5 COMPLETE")
    print("=" * 72)
    print(f"Output directory: {OUT}")
    print(f"Final domain max shift: {final_domain_shift}")
    print(f"Final first-10 max shift: {final_first10_shift}")
    print(f"Grid convergence: {grid_summary}")
    print("\nFiles:")
    for name in summary["files"]:
        print(f"  {OUT / name}")
    print(f"  {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
