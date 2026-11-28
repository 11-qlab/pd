"""Discovery loop: subsample curve + method complexity scaling.

Answers the question the current pipeline cannot:
    At what n does each method become identifiable?

For each method, subsample the largest dataset to n ∈ {30, 50, 100, 200,
400, 600, 921}, run 5-fold CV under 3 seeds, and record CV-mean.
Report the n at which each method:
    - beats the null baseline (predict mean)
    - beats mc3_no_mu (the simplest McMillan)
    - reaches within 10% of its asymptotic CV

Output:
    .cache/discovery/matrix.json   full (method × n × seed) table
    .cache/discovery/findings.md   auto-generated findings
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from purediscover.quantum_scientist.datasets import DATASETS
from purediscover.quantum_scientist.methods import METHODS, fit_method
from purediscover.quantum_scientist.core import _cv_score


N_VALUES = [24, 30, 50, 100, 150, 225, 350, 500, 700, 921]
SEEDS = [42, 7, 2024]
METHODS_TO_TEST = [
    "mc3_no_mu",
    "mc3_with_mu",
    "mc4_free_b",
    "mc7_logwlog",
    "mc8_tanh_corr",
    "power_3var",
]
OUT_DIR = Path(".cache/discovery")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def stratified_subsample(X, y, n, seed):
    """Sample n rows stratified by λ bin so high-λ rows survive."""
    rng = np.random.default_rng(seed)
    lam = X[:, 0]
    bins = [(0, 1.5), (1.5, 2.5), (2.5, 100)]
    frac = n / len(y)
    chosen = []
    for lo, hi in bins:
        mask = (lam >= lo) & (lam < hi)
        k = max(1, int(round(frac * mask.sum())))
        k = min(k, int(mask.sum()))
        idx_in_bin = np.where(mask)[0]
        picks = rng.choice(idx_in_bin, size=k, replace=False)
        chosen.extend(picks.tolist())
    # top up if under n
    remaining = [i for i in range(len(y)) if i not in set(chosen)]
    if len(chosen) < n and remaining:
        extra = rng.choice(remaining, size=min(n - len(chosen), len(remaining)),
                            replace=False)
        chosen.extend(extra.tolist())
    chosen = chosen[:n]
    return X[chosen], y[chosen]


def null_baseline_cv(X, y, seed, k=5):
    """CV of the constant-mean predictor."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    rmses = []
    for te in folds:
        tr = np.concatenate([f for f in folds if not np.array_equal(f, te)])
        mean_tr = float(np.mean(y[tr]))
        rmses.append(float(np.sqrt(np.mean((y[te] - mean_tr) ** 2))))
    return float(np.mean(rmses)), float(np.std(rmses))


def run_method_at_n(X, y, method, n, seed):
    """Fit one method at one subsample size with 5-fold CV."""
    Xs, ys = stratified_subsample(X, y, n, seed)
    if len(ys) < 5:
        return None
    # Run fit on full subsample to get in-sample rmse
    r = fit_method(method, Xs, ys, min_n=5)
    if not r["ok"]:
        return {"n": n, "seed": seed, "ok": False, "error": r["error"]}
    # CV
    cv = _cv_score(method, Xs, ys, k=min(5, max(2, len(ys) // 5)), seed=seed)
    if not cv.get("ok"):
        return {"n": n, "seed": seed, "ok": False, "error": cv.get("error")}
    return {
        "n": n,
        "seed": seed,
        "ok": True,
        "cv_mean": cv["mean"],
        "cv_std": cv["std"],
        "rmse": r["rmse"],
        "cv_ratio": cv["std"] / max(cv["mean"], 1e-9),
    }


def main():
    # Load the largest hydride dataset
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hydrides_unified")
    ap.add_argument("--n_values", nargs="+", type=int,
                    default=N_VALUES)
    args = ap.parse_args()
    ds = DATASETS[args.dataset]()
    n_values = args.n_values
    X, y = ds["X"], ds["y"]
    print(f"[matrix] dataset: {args.dataset}  n={len(y)}")
    print(f"[matrix] n_values: {n_values}")
    print(f"[matrix] methods: {METHODS_TO_TEST}")
    print(f"[matrix] seeds:   {SEEDS}")
    print()

    results = defaultdict(list)  # (method, n) -> list of cv_mean
    null_results = defaultdict(list)  # n -> list of null cv

    total = len(n_values) * len(SEEDS) * len(METHODS_TO_TEST)
    done = 0
    for n in n_values:
        for seed in SEEDS:
            null_cv, _ = null_baseline_cv(X, y, seed, k=5)
            null_results[n].append(null_cv)
            for method in METHODS_TO_TEST:
                done += 1
                r = run_method_at_n(X, y, method, n, seed)
                if r and r.get("ok"):
                    results[(method, n)].append({
                        "cv_mean": r["cv_mean"],
                        "cv_std": r["cv_std"],
                        "cv_ratio": r["cv_ratio"],
                        "rmse": r["rmse"],
                        "seed": seed,
                    })
                else:
                    results[(method, n)].append({
                        "error": (r or {}).get("error", "unknown"),
                        "seed": seed,
                    })
                print(f"[{done}/{total}] {method:15s} n={n:4d} seed={seed:>5} "
                      f"-> {results[(method, n)][-1].get('cv_mean', 'FAIL'):}"
                      if 'cv_mean' in results[(method, n)][-1]
                      else f"[{done}/{total}] {method:15s} n={n:4d} seed={seed:>5} -> FAIL")

    # Aggregate
    print("\n[matrix] aggregating...")
    matrix = {}
    for (method, n), entries in results.items():
        oks = [e for e in entries if "cv_mean" in e]
        if not oks:
            matrix[f"{method}@{n}"] = {"n": n, "method": method, "ok": False}
            continue
        cv_means = [e["cv_mean"] for e in oks]
        cv_ratios = [e["cv_ratio"] for e in oks]
        # Cross-seed stability: how much does the CV mean swing between seeds?
        cross_seed_ratio = (float(np.std(cv_means)) / max(float(np.mean(cv_means)), 1e-9)
                            if len(cv_means) >= 2 else None)
        matrix[f"{method}@{n}"] = {
            "n": n,
            "method": method,
            "ok": True,
            "cv_mean_mean": float(np.mean(cv_means)),
            "cv_mean_std": float(np.std(cv_means)),
            "cv_ratio_mean": float(np.mean(cv_ratios)),
            "cross_seed_ratio": cross_seed_ratio,
            "n_success": len(oks),
            "n_total": len(entries),
        }
    null_agg = {
        str(n): {
            "cv_mean": float(np.mean(null_results[n])),
            "cv_std": float(np.std(null_results[n])),
        }
        for n in null_results
    }

    output = {"matrix": matrix, "null": null_agg,
              "n_values": n_values, "methods": METHODS_TO_TEST, "seeds": SEEDS}
    (OUT_DIR / "matrix.json").write_text(json.dumps(output, indent=2))
    print(f"\n[matrix] wrote {OUT_DIR / 'matrix.json'}")

    # Generate findings
    findings = generate_findings(matrix, null_agg, n_values)
    (OUT_DIR / "findings.md").write_text(findings)
    print(f"[matrix] wrote {OUT_DIR / 'findings.md'}")
    print()
    print(findings)


def generate_findings(matrix, null_agg, n_values):
    """Turn the matrix into a markdown findings report."""
    lines = ["# Discovery loop findings — method identifiability vs n\n"]
    lines.append(f"Dataset: matrix  n_max={max(int(k.split('@')[1]) for k in matrix)}\n")

    lines.append("\n## CV vs n for each method\n")
    lines.append("| n | null | " + " | ".join(METHODS_TO_TEST) + " |")
    lines.append("|---|---|" + "|".join(["---"] * len(METHODS_TO_TEST)) + "|")
    for n in n_values:
        if str(n) not in null_agg:
            continue
        row = [f"| {n} | {null_agg[str(n)]['cv_mean']:.1f} |"]
        for method in METHODS_TO_TEST:
            key = f"{method}@{n}"
            if key in matrix and matrix[key]["ok"]:
                m = matrix[key]
                cv = m["cv_mean_mean"]
                cvr = m["cv_ratio_mean"]
                flag = " *" if cvr > 0.5 else ""
                row.append(f" {cv:.1f}{flag} |")
            else:
                row.append(" FAIL |")
        lines.append("".join(row))

    lines.append("\n* * = CV std / CV mean > 0.5 (overfit signature)\n")

    # Find identifiability threshold per method
    lines.append("\n## Identifiability thresholds\n")
    lines.append("For each method, the minimum n at which:")
    lines.append("- CV mean < null baseline (beats mean predictor)")
    lines.append("- CV ratio < 0.5 (stable across folds)\n")
    lines.append("| method | min n beating null | min n stable | asymptotic CV |")
    lines.append("|---|---|---|---|")
    for method in METHODS_TO_TEST:
        min_n_null = None
        min_n_stable = None
        asymptotic = None
        for n in n_values:
            key = f"{method}@{n}"
            if key not in matrix or not matrix[key]["ok"]:
                continue
            m = matrix[key]
            null_cv = null_agg.get(str(n), {}).get("cv_mean", float("inf"))
            if min_n_null is None and m["cv_mean_mean"] < null_cv:
                min_n_null = n
            if min_n_stable is None and m["cv_ratio_mean"] < 0.5:
                min_n_stable = n
            asymptotic = m["cv_mean_mean"]
        lines.append(
            f"| {method} | {min_n_null or 'never'} | {min_n_stable or 'never'} | "
            f"{asymptotic:.2f} |" if asymptotic else
            f"| {method} | {min_n_null or 'never'} | {min_n_stable or 'never'} | FAIL |"
        )

    # Find crossovers between methods
    lines.append("\n## Method crossovers\n")
    lines.append("n at which method A first beats method B (lower CV)\n")
    for i, m_a in enumerate(METHODS_TO_TEST):
        for m_b in METHODS_TO_TEST[i + 1:]:
            cross = None
            for n in n_values:
                ka, kb = f"{m_a}@{n}", f"{m_b}@{n}"
                if ka in matrix and kb in matrix and matrix[ka]["ok"] and matrix[kb]["ok"]:
                    if matrix[m_a + f"@{n}"]["cv_mean_mean"] < matrix[m_b + f"@{n}"]["cv_mean_mean"]:
                        cross = n
                        break
            if cross:
                lines.append(f"- {m_a} beats {m_b} starting at n = {cross}")

    # Complexity scaling
    lines.append("\n## Complexity vs data requirement\n")
    lines.append("For each method, how much data does each parameter need?\n")
    lines.append("| method | params | min stable n | n per parameter |")
    lines.append("|---|---|---|---|")
    for method in METHODS_TO_TEST:
        n_par = METHODS[method]["n_params"]
        min_n = None
        for n in n_values:
            key = f"{method}@{n}"
            if key in matrix and matrix[key]["ok"] and matrix[key]["cv_ratio_mean"] < 0.5:
                min_n = n
                break
        if min_n:
            lines.append(f"| {method} | {n_par} | {min_n} | {min_n / n_par:.0f} |")

    return "\n".join(lines)


if __name__ == "__main__":
    main()
