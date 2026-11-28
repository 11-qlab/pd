"""Which functional form fits the observed correction ratio best?

Compares four models on the experimental data:
  1. Linear:      ratio = a·λ + b
  2. Exponential: ratio = exp(a·λ + b)
  3. Power law:   ratio = a·λ^b
  4. McMillan+λ:  Tc_obs = Tc_McMillan·(1 + a·λ)
"""
import numpy as np
from scipy import stats, optimize
import sys
sys.path.insert(0, "/root/projects/genesis/purediscover")
from purediscover.quantum_scientist.datasets import DATASETS
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def fit_models(lam, ratio):
    """Return dict with (params, r2, aic) for each model."""
    out = {}

    # 1. Linear
    slope, intercept, r, _, _ = stats.linregress(lam, ratio)
    pred = slope * lam + intercept
    rss = np.sum((ratio - pred) ** 2)
    n = len(lam)
    aic = n * np.log(rss / n) + 2 * 2  # 2 params
    out["linear"] = {"params": (slope, intercept), "r2": r**2, "aic": aic}

    # 2. Exponential
    log_r = np.log(np.clip(ratio, 1e-6, None))
    slope, intercept, r, _, _ = stats.linregress(lam, log_r)
    pred = np.exp(slope * lam + intercept)
    rss = np.sum((ratio - pred) ** 2)
    aic = n * np.log(rss / n) + 2 * 2
    out["exponential"] = {"params": (slope, intercept), "r2": r**2, "aic": aic}

    # 3. Power law
    try:
        def model_pow(lam, a, b):
            return a * np.power(np.clip(lam, 1e-6, None), b)
        popt, _ = optimize.curve_fit(model_pow, lam, ratio, p0=[0.5, 0.5],
                                       maxfev=10000)
        pred = model_pow(lam, *popt)
        rss = np.sum((ratio - pred) ** 2)
        r2 = 1 - rss / np.sum((ratio - ratio.mean()) ** 2)
        aic = n * np.log(rss / n) + 2 * 2
        out["power_law"] = {"params": popt.tolist(), "r2": r2, "aic": aic}
    except Exception as e:
        out["power_law"] = {"error": str(e)}

    # 4. McMillan × (1 + a·λ)  — 1 additional parameter
    # Fit parameter a
    try:
        def model_mc(lambda_val):
            # ratio = 1 + a·lambda
            def f(a):
                return 1 + a * lambda_val
            return f
        # Simple least squares on a: minimize sum((1+a·lam - ratio)^2)
        denom = np.sum(lam * lam)
        numer = np.sum((ratio - 1) * lam)
        a = numer / denom
        pred = 1 + a * lam
        rss = np.sum((ratio - pred) ** 2)
        r2 = 1 - rss / np.sum((ratio - ratio.mean()) ** 2)
        aic = n * np.log(rss / n) + 2 * 1
        out["mcmillan_corrected"] = {"params": [a], "r2": r2, "aic": aic}
    except Exception as e:
        out["mcmillan_corrected"] = {"error": str(e)}

    return out, n


for ds_name in ["hydrides_real", "hydrides_experimental_verified"]:
    ds = DATASETS[ds_name]()
    X = ds["X"]; y = ds["y"]
    lam = X[:, 0]; wlog = X[:, 1] * 11.6045 if X[:, 1].max() < 300 else X[:, 1]
    mu = X[:, 2]
    pred, _, _ = allen_dynes(lam, wlog, mu)
    mask = np.isfinite(pred) & (pred > 0) & (y > 0)
    lam, y, pred = lam[mask], y[mask], pred[mask]
    ratio = y / pred

    print(f"\n=== {ds_name}  (n={len(y)}) ===")
    models, n = fit_models(lam, ratio)
    print(f"  {'model':22s}  {'params':40s}  {'r²':>6s}  {'AIC':>8s}")
    for name, m in models.items():
        if "error" in m:
            print(f"  {name:22s}  {m['error'][:40]}")
            continue
        params_str = str([f"{p:.4f}" for p in m["params"]])
        print(f"  {name:22s}  {params_str:40s}  {m['r2']:>6.3f}  {m['aic']:>8.1f}")

    # Best model is lowest AIC
    best = min(models.items(),
                key=lambda kv: kv[1].get("aic", float("inf")))
    print(f"  → best model (lowest AIC): {best[0]}")
