"""The decisive hydride Tc test: fit and cross-validate on REAL data only,
excluding data_artificial.csv entirely. Compare to Allen-Dynes.
"""
import json
from pathlib import Path
import numpy as np

from purediscover.quantum_frontier_ext.loaders import load_eliashberg_real_only
from purediscover.quantum_frontier_ext.runner import (
    _fit_pysr, _predict, _holdout_split,
)
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def _ad_rmse(ds):
    pred, _, _ = allen_dynes(ds["X"][:, 0], ds["X"][:, 1], ds["X"][:, 2])
    mask = np.isfinite(pred)
    return float(np.sqrt(np.mean((pred[mask] - ds["y"][mask]) ** 2))), int(mask.sum())


def _kfold_cv(ds, k=5, timeout=180, niter=100, seed=42):
    X, y = ds["X"], ds["y"]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    rmses_sr, rmses_ad, eqs = [], [], []
    for fold_i, te_idx in enumerate(folds):
        tr_idx = np.concatenate([f for j, f in enumerate(folds) if j != fold_i])
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        try:
            fit = _fit_pysr(X_tr, y_tr, timeout=timeout, niter=niter,
                            maxsize=20, seed=seed)
            preds = _predict(fit["model"], X_te)
            if preds is not None:
                rmses_sr.append(float(np.sqrt(np.mean((preds - y_te) ** 2))))
                eqs.append(fit["equation"])
        except Exception:
            continue
        pred_ad, _, _ = allen_dynes(X_te[:, 0], X_te[:, 1], X_te[:, 2])
        m = np.isfinite(pred_ad)
        if m.any():
            rmses_ad.append(float(np.sqrt(np.mean((pred_ad[m] - y_te[m]) ** 2))))
        print(f"  fold {fold_i}: n_train={len(y_tr)} n_test={len(y_te)}  "
              f"SR_rmse={rmses_sr[-1] if rmses_sr else float('nan'):.2f}  "
              f"AD_rmse={rmses_ad[-1] if rmses_ad else float('nan'):.2f}")
    return {
        "n_folds": k,
        "sr_rmse_mean": float(np.mean(rmses_sr)) if rmses_sr else None,
        "sr_rmse_std": float(np.std(rmses_sr)) if rmses_sr else None,
        "ad_rmse_mean": float(np.mean(rmses_ad)) if rmses_ad else None,
        "ad_rmse_std": float(np.std(rmses_ad)) if rmses_ad else None,
        "sr_beats_ad": (np.mean(rmses_sr) < np.mean(rmses_ad))
                       if rmses_sr and rmses_ad else None,
        "equations": eqs,
    }


def run(out_path="real_only_cv.json", timeout=180, niter=100, k=5, seed=42):
    ds = load_eliashberg_real_only()
    print(f"REAL data only: n={ds['n']}  origins={ds['origins']}")
    print(f"  λ range: [{ds['X'][:,0].min():.2f}, {ds['X'][:,0].max():.2f}]")
    print(f"  y range: [{ds['y'].min():.2f}, {ds['y'].max():.2f}]")

    ad_rmse_full, n_used = _ad_rmse(ds)
    print(f"\n  Allen-Dynes RMSE on full set: {ad_rmse_full:.2f} K (n={n_used})")

    print(f"\n--- {k}-fold CV on REAL data ---")
    cv = _kfold_cv(ds, k=k, timeout=timeout, niter=niter, seed=seed)

    results = {
        "n": ds["n"],
        "origins": ds["origins"],
        "lambda_range": (float(ds["X"][:,0].min()), float(ds["X"][:,0].max())),
        "ad_full_rmse": ad_rmse_full,
        "ad_full_n": n_used,
        "cv": cv,
    }
    Path(out_path).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwritten: {out_path}")

    # Verdict
    print("\n=== VERDICT (real-data only) ===")
    if cv["sr_beats_ad"] is None:
        print("UNDEFINED: fit or AD failed on some folds")
    elif cv["sr_beats_ad"]:
        print(f"POSITIVE: SR beats AD on real hydride data.")
        print(f"  SR 5-fold RMSE: {cv['sr_rmse_mean']:.2f} ± {cv['sr_rmse_std']:.2f} K")
        print(f"  AD 5-fold RMSE: {cv['ad_rmse_mean']:.2f} ± {cv['ad_rmse_std']:.2f} K")
        print(f"  Improvement: {cv['ad_rmse_mean']/cv['sr_rmse_mean']:.2f}x")
        print(f"  Candidate formulas across folds:")
        for i, eq in enumerate(cv["equations"]):
            print(f"    fold {i}: {eq}")
        print(f"  → READ THIS BEFORE WRITING: are the fold equations stable?")
        print(f"     If all folds converge on the same form, this is a candidate result.")
        print(f"     If they differ wildly, 227 points is too few and this is overfit.")
    else:
        print(f"NEGATIVE: SR does not beat Allen-Dynes on real hydride data.")
        print(f"  SR 5-fold RMSE: {cv['sr_rmse_mean']:.2f} K")
        print(f"  AD 5-fold RMSE: {cv['ad_rmse_mean']:.2f} K")
        print(f"  → The 7.6x 'improvement' from the all-data run was circular,")
        print(f"    driven entirely by data_artificial.csv. No publishable result here.")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="real_only_cv.json")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--niter", type=int, default=100)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    run(out_path=args.out, timeout=args.timeout, niter=args.niter, k=args.k)
