"""Benchmark registry. Each baseline: compute(X, y) -> dict with rmse."""
import numpy as np
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def _allen_dynes(X, y):
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    pred, formula, ref = allen_dynes(lam, w, mu)
    mask = np.isfinite(pred)
    rmse = float(np.sqrt(np.mean((pred[mask] - y[mask]) ** 2))) if mask.any() else None
    return {"ok": True, "rmse": rmse, "n_used": int(mask.sum()),
            "formula": formula, "ref": ref}


BASELINES = {
    "allen_dynes": {
        "fn": _allen_dynes,
        "requires_features": ("lambda", "omega_log", "mu_star"),
        "description": "Allen-Dynes 1975 PRB 12, 905",
    },
}


def compute_baseline(name, dataset):
    if name not in BASELINES:
        return {"ok": False, "error": f"unknown baseline {name}"}
    # Feature-compatibility check (same discipline as methods)
    req = BASELINES[name].get("requires_features")
    cols = dataset.get("columns") or []
    if req and cols:
        missing = [f for f in req if f not in cols]
        if missing:
            return {"ok": False,
                    "error": f"baseline needs features {req}; dataset has {cols}"}
    try:
        return BASELINES[name]["fn"](dataset["X"], dataset["y"])
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
