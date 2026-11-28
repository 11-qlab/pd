"""Constrained-family refit with proper seed control."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

from purediscover.quantum_frontier_ext.loaders import load_eliashberg_real_only
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def P3(X, A, B, C):
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    denom = np.where(lam - C * mu > 0.02, lam - C * mu, 0.02)
    return A * wlog * np.exp(-B / denom)


BOUNDS_P3 = ([0.01, 0.1, 0.0], [1000.0, 10.0, 5.0])
P0_P3 = [10.0, 2.0, 1.0]


def fit_constrained(X_tr, y_tr):
    try:
        popt, _ = curve_fit(
            P3, X_tr, y_tr, p0=P0_P3, bounds=BOUNDS_P3,
            maxfev=100000, method="trf", loss="soft_l1", f_scale=20.0,
        )
        return popt
    except Exception:
        return None


def kfold(seed=42, k=5):
    ds = load_eliashberg_real_only()
    X, y = ds["X"], ds["y"]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    rmses, params = [], []
    for i, te in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
        popt = fit_constrained(X[tr], y[tr])
        if popt is None:
            rmses.append(float("nan")); params.append(None); continue
        pred = P3(X[te], *popt)
        rmses.append(float(np.sqrt(np.mean((pred - y[te]) ** 2))))
        params.append(popt.tolist())
        print(f"  fold {i}: A={popt[0]:.4f}  B={popt[1]:.4f}  C={popt[2]:.4f}  "
              f"rmse={rmses[-1]:.2f}")

    popt_full = fit_constrained(X, y)
    if popt_full is not None:
        print(f"\n  full-fit: A={popt_full[0]:.4f}  B={popt_full[1]:.4f}  C={popt_full[2]:.4f}")

    pred_ad, _, _ = allen_dynes(X[:, 0], X[:, 1], X[:, 2])
    m = np.isfinite(pred_ad)
    ad_rmse = float(np.sqrt(np.mean((pred_ad[m] - y[m]) ** 2)))

    print(f"\n  constrained P3 CV: {np.nanmean(rmses):.3f} ± {np.nanstd(rmses):.3f} K")
    print(f"  Allen-Dynes:       {ad_rmse:.2f} K")

    # Constant stability across folds
    A_vals = [p[0] for p in params if p is not None]
    B_vals = [p[1] for p in params if p is not None]
    print(f"\n  A range across folds: [{min(A_vals):.3f}, {max(A_vals):.3f}]  "
          f"spread={100*(max(A_vals)-min(A_vals))/np.mean(A_vals):.1f}%")
    print(f"  B range across folds: [{min(B_vals):.3f}, {max(B_vals):.3f}]  "
          f"spread={100*(max(B_vals)-min(B_vals))/np.mean(B_vals):.1f}%")

    return {
        "seed": seed,
        "cv_rmse_mean": float(np.nanmean(rmses)),
        "cv_rmse_std": float(np.nanstd(rmses)),
        "fold_params": params,
        "full_fit_params": popt_full.tolist() if popt_full is not None else None,
        "A_range": [float(min(A_vals)), float(max(A_vals))],
        "B_range": [float(min(B_vals)), float(max(B_vals))],
        "ad_rmse": ad_rmse,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None,
                    help="output json; if omitted, uses constrained_family_seed{N}.json")
    args = ap.parse_args()
    out = args.out or f"constrained_family_seed{args.seed}.json"
    print(f"=== Constrained McMillan refit (C >= 0, seed={args.seed}) ===")
    r = kfold(seed=args.seed, k=5)
    Path(out).write_text(json.dumps(r, indent=2))
    print(f"written: {out}")
