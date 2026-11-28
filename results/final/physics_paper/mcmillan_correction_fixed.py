"""Corrected McMillan correction analysis.

Three fixes:
  1. hydrides_real: convert omega_log meV -> K before passing to Allen-Dynes.
  2. hydrides_dft_clean: use per-row mu* (preserved by rewriting seeds).
  3. Report experimental and hydrides_real slopes together.
"""
import numpy as np
from scipy import stats
import sys
sys.path.insert(0, "/root/projects/genesis/purediscover")
from purediscover.quantum_scientist.datasets import DATASETS
from purediscover.quantum_frontier_ext.benchmarks import allen_dynes
import csv
from pathlib import Path


def correct_units_and_mu(dataset_name):
    """Return (lam, wlog_K, mu, Tc) with units and mu* corrected."""
    ds = DATASETS[dataset_name]()
    X = ds["X"]; y = ds["y"]
    lam = X[:, 0]; wlog_raw = X[:, 1]; mu = X[:, 2]

    # Detect unit: if median wlog < 300, assume meV and convert
    median_wlog = float(np.median(wlog_raw))
    if median_wlog < 300:
        wlog_K = wlog_raw * 11.6045
        units = "meV->K"
    else:
        wlog_K = wlog_raw
        units = "already K"

    return lam, wlog_K, mu, y, units


def analyze(dataset_name, label, override_mu=None):
    lam, wlog, mu, y, units = correct_units_and_mu(dataset_name)
    if override_mu is not None:
        mu = np.full_like(mu, override_mu)
        mu_note = f"mu*={override_mu}"
    else:
        mu_note = f"mu* from dataset"

    pred, _, _ = allen_dynes(lam, wlog, mu)
    mask = np.isfinite(pred) & (pred > 0) & (y > 0)
    lam = lam[mask]; y = y[mask]; pred = pred[mask]

    if len(y) < 5:
        return None
    ratio = y / pred
    slope, intercept, r, p, _ = stats.linregress(lam, ratio)

    print(f"\n=== {label} ===")
    print(f"  n = {len(y)},  units = {units},  {mu_note}")
    print(f"  lambda range: [{lam.min():.2f}, {lam.max():.2f}]")
    print(f"  ratio range:  [{ratio.min():.2f}, {ratio.max():.2f}]")
    print(f"  linear fit:   ratio = {slope:+.4f}·λ + {intercept:+.4f}")
    print(f"                r² = {r**2:.3f},  p = {p:.4f}")
    print(f"  interpretation:")
    for lam_pt in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        ratio_pred = slope * lam_pt + intercept
        under_pct = (ratio_pred - 1.0) * 100
        sign = "under" if under_pct > 0 else "over"
        print(f"    λ={lam_pt}: ratio ≈ {ratio_pred:.2f}  "
              f"(McMillan {sign}-predicts by {abs(under_pct):.0f}%)")

    return {"label": label, "n": len(y), "slope": slope,
            "intercept": intercept, "r2": r**2, "p": p}


if __name__ == "__main__":
    results = []
    results.append(analyze("hydrides_real",
                            "hydrides_real (227, units fixed)",
                            override_mu=None))
    results.append(analyze("hydrides_experimental_verified",
                            "Experimental (15)"))
    results.append(analyze("hydrides_dft_clean",
                            "DFT (34, mu* should be per-paper)"))
    results.append(analyze("lanthanide_dft",
                            "Lanthanide DFT (23, mu*=0.10)"))
    results.append(analyze("mh18_dft",
                            "MH18 DFT (11, mu*=0.10)"))

    print("\n" + "=" * 70)
    print("HEADLINE — is the slope consistent across independent datasets?")
    print("=" * 70)
    for r in results:
        if r is None: continue
        print(f"  {r['label']:45s}  "
              f"slope={r['slope']:+.4f}  r²={r['r2']:.3f}  p={r['p']:.4f}  n={r['n']}")
