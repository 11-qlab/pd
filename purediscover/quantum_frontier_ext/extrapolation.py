"""Decisive test: does the SR linear-law extrapolate outside its training range?"""
import json
from pathlib import Path
import numpy as np

from purediscover.quantum_frontier_ext.loaders import load_eliashberg_all
from purediscover.quantum_frontier_ext.runner import _fit_pysr, _predict
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def split_by_lambda(X, y, lam_col=0, low_frac=0.5):
    """Order by lambda, split into low-λ and high-λ halves."""
    order = np.argsort(X[:, lam_col])
    cut = int(len(order) * low_frac)
    low_idx = order[:cut]
    high_idx = order[cut:]
    return (X[low_idx], y[low_idx], X[high_idx], y[high_idx])


def eval_formula(sympy_expr, X, columns=("lambda", "omega_log", "mu_star")):
    """Evaluate a sympy expression on rows of X."""
    import sympy as sp
    syms = {c: sp.Symbol(f"x{i}") for i, c in enumerate(columns)}
    preds = []
    for row in X:
        try:
            sub = {syms[c]: float(row[i]) for i, c in enumerate(columns)}
            preds.append(float(sympy_expr.subs(sub).evalf()))
        except Exception:
            preds.append(float("nan"))
    return np.asarray(preds, dtype=float)


def run_extrapolation(out_path="extrapolation_results.json", timeout=240, niter=120, seed=42):
    ds = load_eliashberg_all()
    X, y = ds["X"], ds["y"]
    print(f"n={len(y)}  λ range: [{X[:,0].min():.2f}, {X[:,0].max():.2f}]")

    results = {}

    for direction in ("low_to_high", "high_to_low"):
        X_low, y_low, X_high, y_high = split_by_lambda(X, y)
        if direction == "low_to_high":
            X_tr, y_tr, X_te, y_te = X_low, y_low, X_high, y_high
        else:
            X_tr, y_tr, X_te, y_te = X_high, y_high, X_low, y_low

        lam_tr = (X_tr[:, 0].min(), X_tr[:, 0].max())
        lam_te = (X_te[:, 0].min(), X_te[:, 0].max())
        print(f"\n[{direction}]  train λ∈[{lam_tr[0]:.2f},{lam_tr[1]:.2f}]  "
              f"test λ∈[{lam_te[0]:.2f},{lam_te[1]:.2f}]  n_tr={len(y_tr)} n_te={len(y_te)}")

        # Fit SR on training half
        try:
            fit = _fit_pysr(X_tr, y_tr, timeout=timeout, niter=niter,
                            maxsize=20, seed=seed)
            print(f"  SR eq: {fit['equation']}")
        except Exception as e:
            results[direction] = {"error": f"{type(e).__name__}: {e}"}
            continue

        # Predict on test half
        preds_sr = _predict(fit["model"], X_te)
        sr_rmse = float(np.sqrt(np.mean((preds_sr - y_te) ** 2))) if preds_sr is not None else None

        # Predict Allen-Dynes on test half
        preds_ad, _, _ = allen_dynes(X_te[:, 0], X_te[:, 1], X_te[:, 2])
        mask = np.isfinite(preds_ad)
        ad_rmse = float(np.sqrt(np.mean((preds_ad[mask] - y_te[mask]) ** 2))) if mask.any() else None

        # In-sample SR error
        preds_sr_train = _predict(fit["model"], X_tr)
        sr_train_rmse = float(np.sqrt(np.mean((preds_sr_train - y_tr) ** 2))) if preds_sr_train is not None else None

        res = {
            "train_lambda_range": lam_tr,
            "test_lambda_range": lam_te,
            "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
            "equation": fit["equation"],
            "sr_train_rmse": sr_train_rmse,
            "sr_test_rmse": sr_rmse,
            "ad_test_rmse": ad_rmse,
            "sr_extrapolation_ratio": (sr_rmse / sr_train_rmse) if (sr_rmse and sr_train_rmse and sr_train_rmse > 0) else None,
            "sr_beats_ad_on_extrapolation": bool(sr_rmse is not None and ad_rmse is not None and sr_rmse < ad_rmse),
        }
        results[direction] = res
        print(f"  SR train_rmse={sr_train_rmse:.2f}  test_rmse={sr_rmse:.2f}  "
              f"AD test_rmse={ad_rmse:.2f}  SR_beats={'YES' if res['sr_beats_ad_on_extrapolation'] else 'NO'}")
        print(f"  extrapolation_ratio={res['sr_extrapolation_ratio']:.2f}x  "
              f"(1.0 = perfect extrapolation, >3.0 = local fit only)")

    Path(out_path).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwritten: {out_path}")

    # Verdict
    print("\n=== VERDICT ===")
    lt = results.get("low_to_high", {})
    hl = results.get("high_to_low", {})
    beats_both = lt.get("sr_beats_ad_on_extrapolation") and hl.get("sr_beats_ad_on_extrapolation")
    ratio_lt = lt.get("sr_extrapolation_ratio") or 0
    ratio_hl = hl.get("sr_extrapolation_ratio") or 0
    stable = ratio_lt < 3.0 and ratio_hl < 3.0
    if beats_both and stable:
        print("STRONG: SR linear form extrapolates AND beats Allen-Dynes both directions.")
        print("        → this is a publishable result if you check it isn't already in the literature")
    elif beats_both:
        print("MIXED: SR beats AD both directions but extrapolation ratio is high.")
        print("       → linear form is a better fit inside the data range, not a replacement law")
    else:
        print("WEAK: SR does not beat AD on extrapolation.")
        print("      → the 7.6x in-sample improvement is real but confined to the trained λ range")
        print("      → publishable as 'empirical fit to hydride Tc data', not as a new Tc law")

    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="extrapolation_results.json")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--niter", type=int, default=120)
    args = ap.parse_args()
    run_extrapolation(out_path=args.out, timeout=args.timeout, niter=args.niter)
