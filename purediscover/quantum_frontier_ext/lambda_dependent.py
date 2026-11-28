"""Test whether a λ-dependent exponent stabilizes across bins.

Global fit:     Tc = A·ω_log·exp(-B/λ)                (3 params)
λ-dep fit:      Tc = A·ω_log·exp(-(B0 + B1·λ)/λ)      (4 params)
                = A·ω_log·exp(-B1)·exp(-B0/λ)
                so effectively prefactor A' = A·exp(-B1), and B0 is the
                remaining 1/λ coefficient.  This is still 3 free params,
                but the fit can trade A vs B1.

Alternative λ-dep form:
    Tc = A·ω_log·exp(-B/λ^p)        (4 params, p fitted)
    If p<1, B decays slower at large λ; if p>1, faster.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

from purediscover.quantum_frontier_ext.loaders import load_eliashberg_real_only


def P3(X, A, B):
    return A * X[:, 1] * np.exp(-B / X[:, 0])


def P3p(X, A, B, p):
    return A * X[:, 1] * np.exp(-B / np.power(X[:, 0], p))


def P3lin(X, A, B0, B1):
    return A * X[:, 1] * np.exp(-(B0 + B1 * X[:, 0]) / X[:, 0])


def fit_and_score(fn, p0, bounds, X, y):
    try:
        popt, _ = curve_fit(fn, X, y, p0=p0, bounds=bounds, maxfev=200000,
                             method="trf", loss="soft_l1", f_scale=20.0)
        pred = fn(X, *popt)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        return popt, rmse
    except Exception as e:
        return None, None


def kfold(fn, p0, bounds, X, y, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    rmses, params = [], []
    for i, te in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
        popt, r = fit_and_score(fn, p0, bounds, X[tr], y[tr])
        if popt is None: continue
        pred = fn(X[te], *popt)
        rmses.append(float(np.sqrt(np.mean((pred - y[te]) ** 2))))
        params.append(popt.tolist())
    return np.mean(rmses), np.std(rmses), params


def bins_analysis(fn, p0, bounds, X, y, bin_edges):
    """Fit on each λ-bin, report parameters."""
    rows = []
    for lo, hi in bin_edges:
        mask = (X[:, 0] >= lo) & (X[:, 0] < hi)
        n = int(mask.sum())
        if n < 5:
            rows.append((f"[{lo},{hi})", n, None, None))
            continue
        popt, rmse = fit_and_score(fn, p0, bounds, X[mask], y[mask])
        rows.append((f"[{lo},{hi})", n, popt, rmse))
    return rows


def main():
    ds = load_eliashberg_real_only()
    X, y = ds["X"], ds["y"]
    bins = [(0.4, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 4.4)]

    print("=" * 70)
    print("MODEL 1:  Tc = A * omega_log * exp(-B/lambda)     (3 params)")
    print("=" * 70)
    r1 = bins_analysis(P3, [10, 2], ([0.01, 0.1], [1000, 10]), X, y, bins)
    print(f"  {'bin':12s}  {'n':>4s}  {'A':>10s}  {'B':>10s}  {'RMSE':>8s}")
    for b, n, p, r in r1:
        if p is None:
            print(f"  {b:12s}  {n:>4d}  {'-':>10s}  {'-':>10s}  {'-':>8s}")
        else:
            print(f"  {b:12s}  {n:>4d}  {p[0]:>10.2f}  {p[1]:>10.3f}  {r:>8.2f}")
    A_vals = [p[0] for _, _, p, _ in r1 if p is not None]
    B_vals = [p[1] for _, _, p, _ in r1 if p is not None]
    print(f"  A spread: {max(A_vals)/min(A_vals):.1f}x    "
          f"B spread: {max(B_vals)/min(B_vals):.1f}x")

    print("\n" + "=" * 70)
    print("MODEL 2:  Tc = A * omega_log * exp(-B / lambda^p)   (4 params, p free)")
    print("=" * 70)
    r2 = bins_analysis(P3p, [10, 2, 1], ([0.01, 0.1, 0.1], [1000, 10, 3]),
                        X, y, bins)
    print(f"  {'bin':12s}  {'n':>4s}  {'A':>10s}  {'B':>10s}  {'p':>8s}  {'RMSE':>8s}")
    for b, n, p, r in r2:
        if p is None:
            print(f"  {b:12s}  {n:>4d}  {'-':>10s}  {'-':>10s}  {'-':>8s}  {'-':>8s}")
        else:
            print(f"  {b:12s}  {n:>4d}  {p[0]:>10.2f}  {p[1]:>10.3f}  {p[2]:>8.3f}  {r:>8.2f}")
    A_vals = [p[0] for _, _, p, _ in r2 if p is not None]
    B_vals = [p[1] for _, _, p, _ in r2 if p is not None]
    p_vals = [p[2] for _, _, p, _ in r2 if p is not None]
    print(f"  A spread: {max(A_vals)/min(A_vals):.1f}x    "
          f"B spread: {max(B_vals)/min(B_vals):.1f}x    "
          f"p range: [{min(p_vals):.2f}, {max(p_vals):.2f}]")

    print("\n" + "=" * 70)
    print("MODEL 3:  Tc = A * omega_log * exp(-(B0+B1*lambda)/lambda)  (4 params)")
    print("=" * 70)
    r3 = bins_analysis(P3lin, [10, 2, 0], ([0.01, 0.1, -5], [1000, 10, 5]),
                        X, y, bins)
    print(f"  {'bin':12s}  {'n':>4s}  {'A':>10s}  {'B0':>10s}  {'B1':>10s}  {'RMSE':>8s}")
    for b, n, p, r in r3:
        if p is None:
            print(f"  {b:12s}  {n:>4d}  {'-':>10s}  {'-':>10s}  {'-':>10s}  {'-':>8s}")
        else:
            print(f"  {b:12s}  {n:>4d}  {p[0]:>10.2f}  {p[1]:>10.3f}  {p[2]:>10.3f}  {r:>8.2f}")
    A_vals = [p[0] for _, _, p, _ in r3 if p is not None]
    B0_vals = [p[1] for _, _, p, _ in r3 if p is not None]
    B1_vals = [p[2] for _, _, p, _ in r3 if p is not None]
    print(f"  A spread:  {max(A_vals)/min(A_vals):.1f}x")
    print(f"  B0 spread: {max(B0_vals)/min(B0_vals):.1f}x")
    print(f"  B1 spread: {max(B1_vals)/min(B1_vals):.1f}x")

    print("\n" + "=" * 70)
    print("CROSS-VALIDATED (5-fold, seed 42) COMPARISON")
    print("=" * 70)
    for name, fn, p0, bd in [
        ("P3 (3 params)              ", P3, [10, 2], ([0.01, 0.1], [1000, 10])),
        ("P3p (4 params)             ", P3p, [10, 2, 1], ([0.01, 0.1, 0.1], [1000, 10, 3])),
        ("P3lin (4 params)           ", P3lin, [10, 2, 0], ([0.01, 0.1, -5], [1000, 10, 5])),
    ]:
        mean, std, params = kfold(fn, p0, bd, X, y)
        print(f"  {name}  CV = {mean:6.3f} ± {std:5.3f} K")

    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    print("If the λ-dependent forms still show >10x spread in A across bins,")
    print("then no McMillan-family generalization fits this data.")
    print("If a λ-dependent form has A spread < 3x and CV is comparable or")
    print("better than P3, then that form is a candidate universal law.")


if __name__ == "__main__":
    main()
