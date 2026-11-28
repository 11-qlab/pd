"""Decisive stability test for the hydride Tc result.

If the 6.42x improvement is real generalisation, one model trained on 80%
predicts the held-out 20% at ~9K.  If it is an artifact of averaging five
incompatible fold models, the single-split error is much higher.
"""
import json
from pathlib import Path
import numpy as np

from purediscover.quantum_frontier_ext.loaders import load_eliashberg_real_only
from purediscover.quantum_frontier_ext.runner import _fit_pysr, _predict
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def single_split_test(seed=42, frac=0.2, n_repeats=5, timeout=180, niter=100):
    ds = load_eliashberg_real_only()
    X, y = ds["X"], ds["y"]
    rmses, eqs = [], []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        idx = rng.permutation(len(y))
        n_te = max(1, int(len(y) * frac))
        te_idx = idx[:n_te]; tr_idx = idx[n_te:]
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        try:
            fit = _fit_pysr(X_tr, y_tr, timeout=timeout, niter=niter,
                            maxsize=18, seed=seed + rep)
            preds = _predict(fit["model"], X_te)
            if preds is None:
                continue
            rmse = float(np.sqrt(np.mean((preds - y_te) ** 2)))
            rmses.append(rmse)
            eqs.append(fit["equation"])
            print(f"  repeat {rep}:  rmse={rmse:6.2f} K   eq: {fit['equation'][:70]}")
        except Exception as e:
            print(f"  repeat {rep}: FAILED {type(e).__name__}: {e}")
    if not rmses:
        return {"error": "all repeats failed"}
    print(f"\n  single-split RMSE: mean={np.mean(rmses):.2f}  std={np.std(rmses):.2f}  n={len(rmses)}")
    print(f"  CV-5 RMSE         : 9.20 ± 7.73")
    ratio = np.mean(rmses) / 9.20
    if ratio < 1.5:
        print(f"  RATIO single/CV = {ratio:.2f}  → consistent, generalisation is real")
    elif ratio < 2.5:
        print(f"  RATIO single/CV = {ratio:.2f}  → marginal, some of the CV was luck")
    else:
        print(f"  RATIO single/CV = {ratio:.2f}  → CV was fold-averaging luck, NOT generalisation")
    return {"rmses": rmses, "mean": float(np.mean(rmses)),
            "std": float(np.std(rmses)), "equations": eqs, "ratio_to_cv": float(ratio)}


if __name__ == "__main__":
    print("=== Single-split generalisation test ===")
    res = single_split_test()
    Path("stability_result.json").write_text(json.dumps(res, indent=2, default=str))
