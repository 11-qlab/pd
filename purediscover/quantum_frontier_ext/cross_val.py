"""Cross-validation runner: fit on one dataset, evaluate on another."""
import json
from pathlib import Path
import numpy as np

from purediscover.quantum_frontier_ext.loaders import (
    load_eliashberg_hydrides, load_eliashberg_all,
)
from purediscover.quantum_frontier_ext.runner import _cross_validate, _holdout_split


def run_cv(out_path="cross_val_results.json", timeout=240, niter=120):
    results = {}

    # --- Test 1: fit on hydrides (n=19), test on eliashberg_all ---
    print("\n=== Test 1: fit hydrides (n=19), test on eliashberg_all ===")
    try:
        hyd = load_eliashberg_hydrides()
        all_ = load_eliashberg_all()
        # overlap: exclude hydride rows from "all" by exact X match
        hyd_set = {tuple(r) for r in hyd["X"]}
        keep = np.array([tuple(r) not in hyd_set for r in all_["X"]])
        all_heldout = {"X": all_["X"][keep], "y": all_["y"][keep]}
        print(f"  hydrides n={hyd['n']}  heldout from all n={len(all_heldout['y'])}")
        results["hydrides_to_all"] = _cross_validate(
            "hydrides->all", hyd["X"], hyd["y"],
            all_heldout["X"], all_heldout["y"],
            bench_name="allen_dynes", timeout=timeout, niter=niter,
        )
    except Exception as e:
        results["hydrides_to_all"] = {"error": f"{type(e).__name__}: {e}"}

    # --- Test 2: 80/20 holdout on eliashberg_all ---
    print("\n=== Test 2: 80/20 holdout on eliashberg_all ===")
    try:
        all_ = load_eliashberg_all()
        Xtr, ytr, Xte, yte = _holdout_split(all_["X"], all_["y"], frac=0.2, seed=42)
        print(f"  n_train={len(ytr)}  n_test={len(yte)}")
        results["all_holdout"] = _cross_validate(
            "all_holdout", Xtr, ytr, Xte, yte,
            bench_name="allen_dynes", timeout=timeout, niter=niter,
        )
    except Exception as e:
        results["all_holdout"] = {"error": f"{type(e).__name__}: {e}"}

    Path(out_path).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwritten: {out_path}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cross_val_results.json")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--niter", type=int, default=120)
    args = ap.parse_args()
    run_cv(out_path=args.out, timeout=args.timeout, niter=args.niter)
