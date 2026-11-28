"""Test the 5-parameter extended McMillan family:

    Tc = A * omega_log^b * exp(-B/lambda) * exp(-D*mu*)

On the full 227 rows and on the λ > 1.5 subset separately.

If b != 1 or D > 0 significantly, the 3-parameter form is misspecified
in the hydride regime. Report parameter estimates and bootstrap CIs.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
from purediscover.quantum_frontier_ext.loaders import load_eliashberg_real_only


def ext5(X, A, b, B, D):
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    return A * np.power(np.clip(wlog, 1e-3, None), b) * \
               np.exp(-B / np.clip(lam, 1e-3, None)) * \
               np.exp(-D * mu)


def ext3(X, A, B, D):
    """McMillan form with separate mu* (D>0) but fixed omega_log^1."""
    lam, wlog, mu = X[:, 0], X[:, 1], X[:, 2]
    return A * wlog * np.exp(-B / np.clip(lam, 1e-3, None)) * np.exp(-D * mu)


def fit_nonlin(fn, X, y, p0, bounds):
    try:
        popt, pcov = curve_fit(fn, X, y, p0=p0, bounds=bounds,
                                maxfev=500000, method="trf",
                                loss="soft_l1", f_scale=20.0)
        pred = fn(X, *popt)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        return popt, rmse, pcov
    except Exception as e:
        return None, None, str(e)


def bootstrap_ci(fn, X, y, p0, bounds, n_res=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = []
    for _ in range(n_res):
        idx = rng.integers(0, n, size=n)
        try:
            popt, _ = curve_fit(fn, X[idx], y[idx], p0=p0, bounds=bounds,
                                 maxfev=100000, method="trf",
                                 loss="soft_l1", f_scale=20.0)
            samples.append(popt)
        except Exception:
            pass
    if not samples:
        return None
    samples = np.array(samples)
    return {
        "median": np.median(samples, axis=0).tolist(),
        "ci68_lo": np.percentile(samples, 16, axis=0).tolist(),
        "ci68_hi": np.percentile(samples, 84, axis=0).tolist(),
        "ci95_lo": np.percentile(samples, 2.5, axis=0).tolist(),
        "ci95_hi": np.percentile(samples, 97.5, axis=0).tolist(),
        "n_valid": len(samples),
    }


def fit_and_report(name, fn, X, y, p0, bounds):
    popt, rmse, pcov = fit_nonlin(fn, X, y, p0, bounds)
    if popt is None:
        print(f"  {name:30s}  FAILED: {pcov}")
        return None
    print(f"\n  {name}   n={len(y)}")
    print(f"    parameters: {[f'{v:.3f}' for v in popt]}")
    print(f"    RMSE: {rmse:.3f} K")
    boot = bootstrap_ci(fn, X, y, p0, bounds, n_res=500)
    if boot:
        print(f"    68% CIs:    {[f'{v:.2f}' for v in boot['ci68_lo']]} "
              f"to {[f'{v:.2f}' for v in boot['ci68_hi']]}")
    return {"name": name, "n": int(len(y)), "popt": popt.tolist(),
            "rmse": rmse, "bootstrap": boot}


def main():
    ds = load_eliashberg_real_only()
    X, y = ds["X"], ds["y"]
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]

    results = {}

    print("=" * 70)
    print("FULL 227 ROWS")
    print("=" * 70)

    # 3-param baseline
    p0_3 = [8, 2.4, 0.5]
    bd_3 = ([0.01, 0.1, 0.0], [1000, 10, 5])
    results["full_ext3"] = fit_and_report(
        "ext3: A*w*exp(-B/lam)*exp(-D*mu*)", ext3, X, y, p0_3, bd_3)

    # 5-param full
    p0_5 = [8, 1.0, 2.4, 0.5]
    bd_5 = ([0.01, 0.1, 0.1, 0.0], [1000, 3.0, 10, 20])
    results["full_ext5"] = fit_and_report(
        "ext5: A*w^b*exp(-B/lam)*exp(-D*mu*)", ext5, X, y, p0_5, bd_5)

    print("\n" + "=" * 70)
    print("HYDRIDE REGIME: λ > 1.5 (42 rows)")
    print("=" * 70)

    mask = lam > 1.5
    X_h, y_h = X[mask], y[mask]
    print(f"  n={mask.sum()} rows with λ > 1.5")

    results["hyd_ext3"] = fit_and_report(
        "ext3 hydride", ext3, X_h, y_h, p0_3, bd_3)

    results["hyd_ext5"] = fit_and_report(
        "ext5 hydride", ext5, X_h, y_h, p0_5, bd_5)

    print("\n" + "=" * 70)
    print("LOW-λ REGIME: λ <= 1.5 (185 rows)")
    print("=" * 70)

    mask = lam <= 1.5
    X_l, y_l = X[mask], y[mask]
    print(f"  n={mask.sum()} rows with λ <= 1.5")

    results["low_ext3"] = fit_and_report(
        "ext3 low-lambda", ext3, X_l, y_l, p0_3, bd_3)

    results["low_ext5"] = fit_and_report(
        "ext5 low-lambda", ext5, X_l, y_l, p0_5, bd_5)

    # ---------- Interpretation ----------
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    full5 = results.get("full_ext5")
    hyd5 = results.get("hyd_ext5")
    if full5 and full5["popt"]:
        A, b, B, D = full5["popt"]
        print(f"\nFull ext5:   A={A:.2f}  b={b:.3f}  B={B:.2f}  D={D:.3f}")
        if abs(b - 1.0) > 0.15:
            print(f"  → b = {b:.2f} differs from 1.0 by {abs(b-1.0)*100:.0f}% "
                  f"(expected omega_log exponent)")
            print(f"    McMillan's Tc ∝ omega_log^1 assumption is VIOLATED.")
        else:
            print(f"  → b ≈ 1.0 — the omega_log^1 assumption holds.")
        if D > 0.5:
            print(f"  → D = {D:.2f} > 0.5 — mu* matters significantly.")
        else:
            print(f"  → D = {D:.2f} — mu* effect is small in full data.")

    if hyd5 and hyd5["popt"]:
        A, b, B, D = hyd5["popt"]
        print(f"\nHyd ext5:    A={A:.2f}  b={b:.3f}  B={B:.2f}  D={D:.3f}  "
              f"(n={hyd5['n']})")
        boot = hyd5.get("bootstrap", {})
        if boot:
            print(f"  b 68% CI: [{boot['ci68_lo'][1]:.2f}, {boot['ci68_hi'][1]:.2f}]")
            print(f"  D 68% CI: [{boot['ci68_lo'][3]:.2f}, {boot['ci68_hi'][3]:.2f}]")
            if boot['ci68_lo'][1] > 1.05:
                print(f"  → b > 1 with 68% confidence: omega_log exponent > 1 in hydrides")
            if boot['ci68_lo'][3] > 0.0:
                print(f"  → D > 0 with 68% confidence: mu* effect present")
            if boot['ci68_lo'][1] <= 1.0 <= boot['ci68_hi'][1]:
                print(f"  → b CI includes 1.0: cannot rule out omega_log^1")
            if boot['ci68_lo'][3] <= 0.0 <= boot['ci68_hi'][3]:
                print(f"  → D CI includes 0: mu* effect not significant at n={hyd5['n']}")

    Path("extended_form.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwritten: extended_form.json")


if __name__ == "__main__":
    main()
