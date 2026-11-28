"""Compare two matrix.json files and produce the headline table.

Usage:
    python3 -m purediscover.discovery.compare_matrices \
        --a .cache/discovery/matrix_experimental.json \
        --b .cache/discovery/matrix_dft.json \
        --labels experimental DFT \
        --out results/final/discovery_loop/headline.md
"""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def cross_seed_ratio_at(m, method, n):
    key = f"{method}@{n}"
    if key not in m["matrix"]:
        return None
    entry = m["matrix"][key]
    if not entry.get("ok"):
        return None
    return entry.get("cross_seed_ratio")


def cv_at(m, method, n):
    key = f"{method}@{n}"
    if key not in m["matrix"]:
        return None
    entry = m["matrix"][key]
    if not entry.get("ok"):
        return None
    return entry.get("cv_mean_mean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--out", default=".cache/discovery/compare.md")
    args = ap.parse_args()

    A = load(args.a)
    B = load(args.b)

    methods = sorted(set(
        k.split("@")[0] for k in A["matrix"].keys()
    ) & set(
        k.split("@")[0] for k in B["matrix"].keys()
    ))
    n_a = sorted(set(A.get("n_values", [])) | {int(k.split("@")[1]) for k in A["matrix"]})
    n_b = sorted(set(B.get("n_values", [])) | {int(k.split("@")[1]) for k in B["matrix"]})
    common_n = sorted(set(n_a) & set(n_b))

    lines = [f"# Matrix comparison — {args.labels[0]} vs {args.labels[1]}\n"]
    lines.append(f"A = {args.a}")
    lines.append(f"B = {args.b}\n")

    lines.append("## Headline: CV at the largest common n\n")
    n_max = common_n[-1]
    lines.append(f"n = {n_max}\n")
    lines.append(f"| method | {args.labels[0]} CV | {args.labels[1]} CV | ratio |")
    lines.append("|---|---|---|---|")
    for m in methods:
        a_cv = cv_at(A, m, n_max)
        b_cv = cv_at(B, m, n_max)
        if a_cv is None or b_cv is None:
            continue
        ratio = a_cv / max(b_cv, 1e-12)
        lines.append(f"| {m} | {a_cv:.3f} K | {b_cv:.3e} K | {ratio:.0f}× |")

    lines.append("\n## Cross-seed stability — the real identifiability signal\n")
    lines.append("Lower cross-seed ratio = more stable CV mean across random seeds.\n")
    lines.append("| n | " + " | ".join(methods) + " |")
    lines.append("|---|" + "|".join(["---"] * len(methods)) + "|")
    for n in common_n:
        row = [f"| {n} |"]
        for m in methods:
            r = cross_seed_ratio_at(A, m, n)
            if r is None:
                row.append(" — |")
            else:
                flag = " *" if r > 0.25 else ""
                row.append(f" {r:.3f}{flag} |")
        lines.append("".join(row))
    lines.append("\n* * = cross-seed ratio > 0.25 (unstable)\n")

    lines.append(f"\n## Cross-seed ratio for {args.labels[1]} (reference — should be stable)\n")
    lines.append("| n | " + " | ".join(methods) + " |")
    lines.append("|---|" + "|".join(["---"] * len(methods)) + "|")
    for n in common_n:
        row = [f"| {n} |"]
        for m in methods:
            r = cross_seed_ratio_at(B, m, n)
            if r is None:
                row.append(" — |")
            else:
                row.append(f" {r:.3f} |")
        lines.append("".join(row))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out}")
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
