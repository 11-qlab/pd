"""Fit four candidate physical families to the hydride Tc data.

If a family with 4-5 parameters matches unconstrained SR's CV RMSE (9.2K),
the family is right and the SR result was interpolation.  If the family
falls far short, SR found something outside physics families — but then
the fold instability says it will not extrapolate.

Families (all from known Tc literature or the SISSO paper's hypothesis space):
  P1  A · λ^a · ω_log^b · μ*^c                       (4 params, pure power)
  P2  A · λ^a · ω_log^b · exp(-c·μ*)                 (4 params, μ* exponential)
  P3  A · ω_log · exp(-B / (λ - C·μ*))               (3 params, McMillan)
  P4  A · ω_log · exp(-B(1+λ) / (λ - C·μ*(1+D·λ)))   (5 params, Allen-Dynes family)
  P5  A · ω_log · λ / (λ + B·μ*)                     (3 params, saturating)
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

from purediscover.quantum_frontier_ext.loaders import load_eliashberg_real_only
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def P1(X, A, a, b, c):
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    return A * np.power(np.clip(lam, 1e-3, None), a) * \
               np.power(np.clip(wlog, 1e-3, None), b) * \
               np.power(np.clip(mu, 1e-3, None), c)


def P2(X, A, a, b, c):
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    return A * np.power(np.clip(lam, 1e-3, None), a) * \
               np.power(np.clip(wlog, 1e-3, None), b) * np.exp(-c * mu)


def P3(X, A, B, C):
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    denom = np.where(lam - C * mu > 0.02, lam - C * mu, 0.02)
    return A * wlog * np.exp(-B / denom)


def P4(X, A, B, C, D):
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    denom = np.where(lam - C * mu * (1 + D * lam) > 0.02,
                     lam - C * mu * (1 + D * lam), 0.02)
    return A * wlog * np.exp(-B * (1 + lam) / denom)


def P5(X, A, B):
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    return A * wlog * lam / np.where(lam + B * mu > 0.02, lam + B * mu, 0.02)


FAMILIES = {
    "P1_power":       (P1, [200, 1.0, 0.5, -0.2]),
    "P2_power_exp":   (P2, [200, 1.0, 0.5, 1.0]),
    "P3_mcmillan":    (P3, [0.8, 1.04, 1.0]),
    "P4_ad_family":   (P4, [0.8, 1.04, 1.0, 0.62]),
    "P5_saturating":  (P5, [200, 0.5]),
}


def fit_family(fn, p0, X_tr, y_tr):
    try:
        popt, _ = curve_fit(fn, X_tr, y_tr, p0=p0, maxfev=50000,
                            method="trf", loss="soft_l1", f_scale=20.0)
        return popt
    except Exception as e:
        return None


def kfold_family(name, fn, p0, X, y, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    rmses = []
    params = []
    for i, te in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
        popt = fit_family(fn, p0, X[tr], y[tr])
        if popt is None:
            rmses.append(float("nan")); params.append(None); continue
        pred = fn(X[te], *popt)
        rmses.append(float(np.sqrt(np.mean((pred - y[te]) ** 2))))
        params.append(popt.tolist())
    return {"family": name, "n_params": len(p0),
            "cv_rmse_mean": float(np.nanmean(rmses)),
            "cv_rmse_std":  float(np.nanstd(rmses)),
            "rmses": rmses, "params_per_fold": params}


def run():
    ds = load_eliashberg_real_only()
    X, y = ds["X"], ds["y"]

    # Reference: Allen-Dynes fixed (no fitting)
    pred_ad, _, _ = allen_dynes(X[:, 0], X[:, 1], X[:, 2])
    m = np.isfinite(pred_ad)
    ad_rmse = float(np.sqrt(np.mean((pred_ad[m] - y[m]) ** 2)))
    print(f"Reference Allen-Dynes RMSE: {ad_rmse:.2f} K (n={m.sum()})")
    print(f"Reference unconstrained SR CV: 9.20 ± 7.73 K")
    print()

    results = {"ad_rmse": ad_rmse, "sr_unconstrained_cv": 9.20, "families": {}}
    for name, (fn, p0) in FAMILIES.items():
        r = kfold_family(name, fn, p0, X, y)
        results["families"][name] = r
        print(f"{name:18s}  params={r['n_params']}  "
              f"CV={r['cv_rmse_mean']:6.2f} ± {r['cv_rmse_std']:5.2f} K")
        # Print the fitted params from the first successful fold
        if r["params_per_fold"] and r["params_per_fold"][0]:
            print(f"    fold-0 params: {[f'{p:.3g}' for p in r['params_per_fold'][0]]}")

    Path("family_cv.json").write_text(json.dumps(results, indent=2))

    print("\n=== INTERPRETATION ===")
    print(f"If a family's CV is ≈ 9 K, unconstrained SR was rediscovering that family.")
    print(f"If a family's CV is 20-40 K, SR found something outside the family — but")
    print(f"   the 5 fold SR equations disagree, so it will not extrapolate.")
    print(f"If every family CV > AD's {ad_rmse:.0f} K, the families do not fit; SR might,")
    print(f"   but only because complexity-18 can fit any 227 noisy points.")
    return results


if __name__ == "__main__":
    run()
