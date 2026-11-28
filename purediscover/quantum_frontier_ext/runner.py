"""End-to-end frontier runner."""
import json
import time
from pathlib import Path
import numpy as np

from purediscover.quantum_frontier_ext.loaders import (
    load_eliashberg_hydrides, load_eliashberg_all, load_eliashberg_real_only,
    load_ligo_events, load_muon_g2, load_hepdata_table,
    load_qdataset_calibration,
)
from purediscover.quantum_frontier_ext.benchmarks import benchmark_dataset
from purediscover.quantum_frontier_ext.residual_anomaly import (
    scan_residuals, classify_residual,
)

try:
    from pysr import PySRRegressor
    HAVE_PYSR = True
except Exception as _e:
    HAVE_PYSR = False
    _PYSR_ERR = repr(_e)


def _fit_pysr(X, y, timeout=180, niter=80, maxsize=25, seed=42):
    if not HAVE_PYSR:
        raise RuntimeError(
            f"PySR not installed ({_PYSR_ERR}). "
            "pip install pysr && python -c 'import pysr; pysr.install()'"
        )
    m = PySRRegressor(
        niterations=niter, populations=15, population_size=50,
        maxsize=maxsize,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["square", "cube", "sqrt", "exp", "log"],
        timeout_in_seconds=timeout, random_state=seed,
        deterministic=False, procs=1, verbosity=0, progress=False,
    )
    m.fit(X, y)
    best = m.get_best()
    return {"equation": str(best["equation"]),
            "sympy": str(best["sympy_format"]),
            "loss": float(best["loss"]),
            "complexity": int(best["complexity"]),
            "model": m}


def _holdout_split(X, y, frac=0.2, seed=42):
    """Return (train_X, train_y, test_X, test_y)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_test = max(1, int(n * frac))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def _cross_validate(name, X_train, y_train, X_test, y_test,
                    bench_name=None, timeout=180, niter=80,
                    maxsize=25, seed=42):
    """Fit on train, evaluate on test. Compare to benchmark on test."""
    from purediscover.quantum_frontier_ext.benchmarks import benchmark_dataset
    print(f"\n[{name}] cross-validate n_train={len(y_train)} n_test={len(y_test)}")
    try:
        fit = _fit_pysr(X_train, y_train, timeout=timeout, niter=niter,
                        maxsize=maxsize, seed=seed)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    preds = _predict(fit["model"], X_test)
    out = {
        "equation": fit["equation"],
        "complexity": fit["complexity"],
        "train_loss": fit["loss"],
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
    if preds is not None:
        test_rmse = float(np.sqrt(np.mean((preds - y_test) ** 2)))
        test_mape = float(np.mean(np.abs((preds - y_test) /
                                          np.where(y_test == 0, 1, y_test))))
        out["test_rmse"] = test_rmse
        out["test_mape"] = test_mape
    if bench_name:
        try:
            bench_ds = {"X": X_test, "y": y_test, "columns": [], "target": ""}
            bench = benchmark_dataset(bench_ds, sr_predictions=preds,
                                       benchmark_name=bench_name)
            out["benchmark"] = bench
            print(f"  equation: {fit['equation']}")
            print(f"  SR test_rmse={out.get('test_rmse', float('nan')):.4g}  "
                  f"bench test_rmse={bench['benchmark_rmse']:.4g}  "
                  f"beats={'YES' if bench.get('sr_beats_benchmark') else 'no'}")
        except Exception as e:
            out["benchmark_error"] = f"{type(e).__name__}: {e}"
    return out


def _predict(model, X):
    try:
        return np.asarray(model.predict(X), dtype=float)
    except Exception:
        return None


RUNNERS = {
    "hydrides":     (load_eliashberg_hydrides, "allen_dynes"),
    "hydrides_all": (load_eliashberg_all,      "allen_dynes"),
    "hydrides_real":(load_eliashberg_real_only,"allen_dynes"),
    "ligo":         (load_ligo_events,         "kerr_qnm"),
    "muon_g2":      (load_muon_g2,             None),
    "hepdata_1":    (lambda: load_hepdata_table(1), None),
    "hepdata_5":    (lambda: load_hepdata_table(5), None),
    "qdataset":     (lambda: load_qdataset_calibration("S_1q_X"), None),
}


def run_one(name, timeout=180, niter=80, maxsize=25, seed=42, dry_run=False):
    if name not in RUNNERS:
        raise ValueError(f"unknown runner {name}; choices={list(RUNNERS)}")
    loader, bench_name = RUNNERS[name]

    print(f"[{name}] loading...", end=" ", flush=True)
    try:
        ds = loader()
    except Exception as e:
        msg = f"LOAD_FAILED: {type(e).__name__}: {e}"
        print(msg)
        return {"dataset": name, "error": msg}
    print(f"n={ds['n']}  cols={ds['columns']}  target={ds['target']}")
    if ds.get("skipped"):
        print(f"  skipped rows: {ds['skipped']}")

    out = {
        "dataset": name, "n": ds["n"], "source": ds["source"],
        "columns": ds["columns"], "target": ds["target"],
        "provenance": ds.get("provenance"),
        "origins": ds.get("origins"),
    }

    # Always compute benchmark on raw data if applicable
    if bench_name:
        try:
            bench = benchmark_dataset(ds, benchmark_name=bench_name)
            out["benchmark"] = bench
            print(f"  benchmark={bench['benchmark']}  "
                  f"bench_rmse={bench['benchmark_rmse']:.4g}  "
                  f"n_used={bench['n']}")
        except Exception as e:
            out["benchmark_error"] = f"{type(e).__name__}: {e}"

    if dry_run:
        out["dry_run"] = True
        return out

    if not HAVE_PYSR:
        out["error"] = (
            "PySR not installed — pip install pysr && python -c 'import pysr; pysr.install()'"
        )
        print(f"  {out['error']}")
        return out

    try:
        fit = _fit_pysr(ds["X"], ds["y"], timeout=timeout, niter=niter,
                        maxsize=maxsize, seed=seed)
    except Exception as e:
        msg = f"PYSR_FAILED: {type(e).__name__}: {e}"
        out["error"] = msg
        print(f"  {msg}")
        return out

    print(f"  equation: {fit['equation']}  "
          f"(loss={fit['loss']:.4g}, cplx={fit['complexity']})")
    out["sr_equation"] = fit["equation"]
    out["sr_loss"] = fit["loss"]
    out["sr_complexity"] = fit["complexity"]

    preds = _predict(fit["model"], ds["X"])
    if bench_name and preds is not None:
        try:
            bench = benchmark_dataset(ds, sr_predictions=preds,
                                       benchmark_name=bench_name)
            out["benchmark"] = bench
            print(f"  SR_rmse={bench['sr_rmse']:.4g}  "
                  f"bench_rmse={bench['benchmark_rmse']:.4g}  "
                  f"SR_beats={'YES' if bench['sr_beats_benchmark'] else 'no'}  "
                  f"improvement={bench['improvement_factor']:.2f}x")
        except Exception as e:
            out["benchmark_error"] = f"{type(e).__name__}: {e}"

    if preds is not None:
        rep = scan_residuals(ds["y"], preds, label=name)
        out["residual"] = {
            "rms": rep.rms, "sigma": rep.noise_sigma_estimate,
            "max_abs_snr": rep.max_abs_snr, "dw": rep.durbin_watson,
            "flatness": rep.spectral_flatness, "kurtosis": rep.kurtosis,
            "kurt_threshold": rep.kurt_threshold,
            "dw_threshold": rep.dw_threshold,
            "systematic": rep.systematic,
            "classification": classify_residual(rep),
            "n_flagged": len(rep.candidate_anomaly_idx),
            "interpretation": rep.interpretation,
        }
        print(f"  residual: {out['residual']['classification']}  "
              f"dw={rep.durbin_watson:.2f}  flatness={rep.spectral_flatness:.2f}  "
              f"kurt={rep.kurtosis:.2f}  flagged={len(rep.candidate_anomaly_idx)}")
    return out


def run_many(names, out_path="frontier_results.json", **kwargs):
    results = {}
    t0 = time.time()
    for n in names:
        try:
            results[n] = run_one(n, **kwargs)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            print(f"[{n}] EXCEPTION: {msg}")
            results[n] = {"dataset": n, "error": msg}
    Path(out_path).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwritten: {out_path}   total={round(time.time() - t0, 1)}s")
    # Summary table
    print("\n--- summary ---")
    for n, r in results.items():
        if "error" in r:
            print(f"  {n:15s} ERROR  {r['error'][:80]}")
        elif "benchmark" in r and "sr_rmse" in r.get("benchmark", {}):
            b = r["benchmark"]
            print(f"  {n:15s} SR_rmse={b['sr_rmse']:.3g}  "
                  f"bench_rmse={b['benchmark_rmse']:.3g}  "
                  f"beats={'YES' if b.get('sr_beats_benchmark') else 'no'}  "
                  f"residual={r.get('residual', {}).get('classification','-')}")
        elif "sr_equation" in r:
            print(f"  {n:15s} eq={r['sr_equation'][:40]}  "
                  f"residual={r.get('residual', {}).get('classification','-')}")
        else:
            print(f"  {n:15s} loaded only (dry-run)")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["hydrides", "ligo"])
    ap.add_argument("--out", default="frontier_results.json")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--niter", type=int, default=80)
    ap.add_argument("--maxsize", type=int, default=25)
    ap.add_argument("--dry-run", action="store_true",
                    help="load + benchmark only, skip PySR")
    args = ap.parse_args()
    run_many(args.only, out_path=args.out, timeout=args.timeout,
             niter=args.niter, maxsize=args.maxsize, dry_run=args.dry_run)
