"""Bootstrap confidence intervals on the global (A, B) of the exponential fit.

Model: Tc = A * omega_log * exp(-B / lambda)
Fit method: both log-space linear regression and nonlinear least squares.
Report 68% and 95% bootstrap CIs for both.

If the two methods agree on the CI overlap, the parameters are well-defined.
If they disagree, that means the residual structure is heteroscedastic and
the linear fit in log space is not the right objective.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
from purediscover.quantum_frontier_ext.loaders import load_eliashberg_real_only

REAL = load_eliashberg_real_only()
X, y = REAL["X"], REAL["y"]


def fit_log_linear(X, y):
    lam, wlog = X[:, 0], X[:, 1]
    m = (wlog > 0) & (y > 0) & (lam > 0)
    z = np.log(y[m] / wlog[m])
    inv_lam = 1.0 / lam[m]
    B_neg, intercept = np.polyfit(inv_lam, z, 1)
    return np.exp(intercept), -B_neg


def fit_nonlinear(X, y):
    lam, wlog = X[:, 0], X[:, 1]
    def f(Xin, A, B):
        return A * Xin[:, 1] * np.exp(-B / Xin[:, 0])
    popt, _ = curve_fit(f, X, y, p0=[10, 2], maxfev=50000)
    return popt[0], popt[1]


def bootstrap(n_resamples=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    A_log, B_log = [], []
    A_nl, B_nl = [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            a, b = fit_log_linear(X[idx], y[idx])
            A_log.append(a); B_log.append(b)
        except Exception:
            pass
        try:
            a, b = fit_nonlinear(X[idx], y[idx])
            A_nl.append(a); B_nl.append(b)
        except Exception:
            pass

    def report(name, vals, point):
        vals = np.asarray(vals)
        ci68 = np.percentile(vals, [16, 84])
        ci95 = np.percentile(vals, [2.5, 97.5])
        print(f"\n  {name}:")
        print(f"    point estimate: {point:.4f}")
        print(f"    68% CI:  [{ci68[0]:.4f}, {ci68[1]:.4f}]  (width {ci68[1]-ci68[0]:.4f})")
        print(f"    95% CI:  [{ci95[0]:.4f}, {ci95[1]:.4f}]  (width {ci95[1]-ci95[0]:.4f})")
        print(f"    CV(σ/μ): {vals.std()/vals.mean()*100:.1f}%  (n_resamples={len(vals)})")
        return {"point": float(point), "ci68": ci68.tolist(), "ci95": ci95.tolist(),
                "rel_std_pct": float(vals.std()/vals.mean()*100),
                "n_resamples": len(vals)}

    print(f"=== Bootstrap on {len(y)} real hydride measurements ===")
    A_log_pt, B_log_pt = fit_log_linear(X, y)
    A_nl_pt, B_nl_pt = fit_nonlinear(X, y)
    print(f"\n  Log-linear point: A={A_log_pt:.4f}, B={B_log_pt:.4f}")
    print(f"  Nonlinear point:  A={A_nl_pt:.4f}, B={B_nl_pt:.4f}")

    res = {
        "n": int(len(y)),
        "log_linear_point": {"A": float(A_log_pt), "B": float(B_log_pt)},
        "nonlinear_point":  {"A": float(A_nl_pt), "B": float(B_nl_pt)},
        "A_log": report("A from log-linear fit", A_log, A_log_pt),
        "B_log": report("B from log-linear fit", B_log, B_log_pt),
        "A_nl":  report("A from nonlinear fit ", A_nl,  A_nl_pt),
        "B_nl":  report("B from nonlinear fit ", B_nl,  B_nl_pt),
    }
    return res


def outlier_check():
    """Which rows contribute most to the RMSE?"""
    A, B = fit_nonlinear(X, y)
    pred = A * X[:, 1] * np.exp(-B / X[:, 0])
    resid = y - pred
    abs_resid = np.abs(resid)

    print(f"\n=== Outlier check (nonlinear fit A={A:.3f}, B={B:.3f}) ===")
    print(f"  RMSE = {np.sqrt(np.mean(resid**2)):.2f} K")
    print(f"  Median |resid| = {np.median(abs_resid):.2f} K")
    print(f"  Max |resid| = {abs_resid.max():.2f} K")

    # Top 10 worst rows
    order = np.argsort(-abs_resid)[:10]
    print(f"\n  Top-10 worst rows:")
    print(f"  {'idx':>4s}  {'lambda':>8s}  {'wlog':>8s}  {'mu*':>7s}  "
          f"{'Tc_obs':>8s}  {'Tc_pred':>8s}  {'resid':>8s}")
    for i in order:
        print(f"  {i:>4d}  {X[i,0]:>8.3f}  {X[i,1]:>8.2f}  {X[i,2]:>7.3f}  "
              f"{y[i]:>8.2f}  {pred[i]:>8.2f}  {resid[i]:>+8.2f}")

    # Contribution to RMSE
    squared = resid**2
    total = squared.sum()
    top10_frac = squared[order].sum() / total
    print(f"\n  Top-10 rows contribute {100*top10_frac:.1f}% of total SSE "
          f"({len(order)}/{len(y)} rows)")

    # If top-10 contribute >40%, the fit is driven by a handful of points
    return {
        "rmse": float(np.sqrt(np.mean(resid**2))),
        "max_abs_resid": float(abs_resid.max()),
        "top10_fraction_of_sse": float(top10_frac),
        "worst_indices": order.tolist(),
        "worst_residuals": resid[order].tolist(),
    }


if __name__ == "__main__":
    boot = bootstrap(n_resamples=2000, seed=42)
    out = outlier_check()

    result = {**boot, "outliers": out}
    Path("bootstrap_result.json").write_text(json.dumps(result, indent=2))
    print("\nwritten: bootstrap_result.json")

    # Verdict
    print("\n=== VERDICT ===")
    A_rel = boot["A_nl"]["rel_std_pct"]
    B_rel = boot["B_nl"]["rel_std_pct"]
    if A_rel < 15 and B_rel < 15:
        print(f"Parameters are well-identified: "
              f"A = {boot['nonlinear_point']['A']:.2f} ± {A_rel:.0f}%, "
              f"B = {boot['nonlinear_point']['B']:.2f} ± {B_rel:.0f}%")
        print(f"→ Report A, B with 95% CIs in the paper.")
    else:
        print(f"Parameters are marginal: A ± {A_rel:.0f}%, B ± {B_rel:.0f}%")
        print(f"→ Report A, B as approximate, and note the wider uncertainty.")

    if out["top10_fraction_of_sse"] > 0.40:
        print(f"\nWARNING: top-10 rows contribute {100*out['top10_fraction_of_sse']:.0f}% "
              f"of total error")
        print(f"→ Inspect these rows; the fit may be data-driven by a few points.")
    else:
        print(f"\nTop-10 rows contribute only "
              f"{100*out['top10_fraction_of_sse']:.0f}% of total error")
        print(f"→ Fit is not dominated by outliers.")
