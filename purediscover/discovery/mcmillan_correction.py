"""Measure the McMillan under-prediction factor as a function of lambda.

Hypothesis: Tc_obs / Tc_McMillan grows monotonically with lambda.
Tests against experimental hydride data (measured Tc) and clean DFT
data (Eliashberg-computed Tc) separately.

If the slope is positive and significant, the McMillan formula's failure
mode is a lambda-dependent correction law, not a uniform underestimation.
"""
import numpy as np
from scipy import stats
from pathlib import Path
import csv
import sys

sys.path.insert(0, ".")

try:
    from purediscover.quantum_scientist.datasets import DATASETS
except ImportError:
    sys.path.insert(0, "/root/projects/genesis/purediscover")
    from purediscover.quantum_scientist.datasets import DATASETS

from purediscover.quantum_frontier_ext.benchmarks import allen_dynes


def analyze(dataset_name, label):
    ds = DATASETS[dataset_name]()
    X = ds["X"]
    y = ds["y"]
    lam = X[:, 0]
    wlog = X[:, 1]
    mu = X[:, 2]

    # McMillan (Allen-Dynes) prediction
    pred, _, _ = allen_dynes(lam, wlog, mu)
    mask = np.isfinite(pred) & (pred > 0) & (y > 0)
    lam = lam[mask]
    y = y[mask]
    pred = pred[mask]

    if len(y) < 5:
        print(f"\n[{label}] too few valid rows: {len(y)}")
        return None

    ratio = y / pred
    log_ratio = np.log(ratio)

    # Linear fit: ratio = a * lambda + b
    slope_lin, intercept_lin, r_lin, p_lin, _ = stats.linregress(lam, ratio)

    # Log-linear fit: ln(ratio) = a * lambda + b
    slope_exp, intercept_exp, r_exp, p_exp, _ = stats.linregress(lam, log_ratio)

    print(f"\n=== {label}  (n={len(y)}) ===")
    print(f"  lambda range: [{lam.min():.2f}, {lam.max():.2f}]")
    print(f"  Tc range:     [{y.min():.1f}, {y.max():.1f}] K")
    print(f"  ratio range:  [{ratio.min():.2f}, {ratio.max():.2f}]")
    print()
    print(f"  Linear model:   ratio = {slope_lin:+.3f} * lambda + {intercept_lin:+.3f}")
    print(f"                    r^2 = {r_lin**2:.3f},  p = {p_lin:.4f}")
    print(f"  Exponential:    ratio = exp({slope_exp:+.3f} * lambda + {intercept_exp:+.3f})")
    print(f"                    r^2 = {r_exp**2:.3f},  p = {p_exp:.4f}")
    print()

    # Bin by lambda and show means
    bins = [(0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0)]
    print(f"  lambda bins:  {'bin':12s}  {'n':>3s}  {'mean ratio':>10s}  {'std':>6s}")
    for lo, hi in bins:
        m = (lam >= lo) & (lam < hi)
        if m.sum() >= 2:
            print(f"                [{lo:.1f},{hi:.1f})     {m.sum():>3d}  "
                  f"{ratio[m].mean():>10.3f}  {ratio[m].std():>6.3f}")

    return {
        "label": label,
        "n": len(y),
        "linear": {"slope": slope_lin, "intercept": intercept_lin,
                   "r2": r_lin**2, "p": p_lin},
        "exponential": {"slope": slope_exp, "intercept": intercept_exp,
                        "r2": r_exp**2, "p": p_exp},
        "lambda": lam.tolist(),
        "ratio": ratio.tolist(),
    }


def report(results):
    if not results:
        return
    print("\n" + "=" * 70)
    print("HEADLINE")
    print("=" * 70)
    for r in results:
        if r is None:
            continue
        s = r["linear"]["slope"]
        p = r["linear"]["p"]
        r2 = r["linear"]["r2"]
        sig = "SIGNIFICANT" if p < 0.05 else "not significant"
        print(f"  {r['label']:40s}")
        print(f"    slope = {s:+.4f} per unit lambda,  p = {p:.4f}  ({sig})")
        print(f"    r^2   = {r2:.3f}")
        print(f"    interpretation: at lambda=2, ratio ≈ "
              f"{2*s + r['linear']['intercept']:.2f};  "
              f"at lambda=3, ratio ≈ {3*s + r['linear']['intercept']:.2f}")
        print()


if __name__ == "__main__":
    datasets = [
        ("hydrides_experimental_verified", "Experimental hydrides (15 rows, measured Tc)"),
        ("hydrides_dft_clean",             "Clean DFT hydrides (34 rows, Eliashberg Tc)"),
        ("hydrides_real",                  "Hydrides_real (227 rows, mixed experimental)"),
        ("lanthanide_dft",                 "Lanthanide DFT (23 rows, low lambda)"),
        ("mh18_dft",                       "MH18 superhydrides (11 rows, high lambda)"),
    ]
    results = []
    for name, label in datasets:
        try:
            r = analyze(name, label)
            results.append(r)
        except Exception as e:
            print(f"[{name}] failed: {type(e).__name__}: {e}")
    report(results)
