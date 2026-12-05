#!/usr/bin/env python3
"""
Parse EPW lambda_pairs output to extract band-resolved lambda_ij.

The file 'prefix.lambda_pairs' contains the anisotropic coupling
lambda_{nk, mk+q} on the Fermi surface. We aggregate this into a
matrix lambda_ij by averaging over all k-points on band i and
all q-points connecting to band j.
"""
import numpy as np
import sys
from collections import defaultdict

def parse_lambda_pairs(filename):
    """
    Returns a dictionary: {(i, j): lambda_ij} where i, j are band indices.
    The file format (EPW 6.0) is: band_k  band_kq  lambda  weight
    """
    data = defaultdict(list)
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                i = int(parts[0])
                j = int(parts[1])
                lam = float(parts[2])
                w = float(parts[3]) if len(parts) > 3 else 1.0
                data[(i, j)].append((lam, w))
            except ValueError:
                continue

    result = {}
    for (i, j), vals in data.items():
        lams = np.array([v[0] for v in vals])
        weights = np.array([v[1] for v in vals])
        if weights.sum() > 0:
            result[(i, j)] = float(np.average(lams, weights=weights))
    return result

def format_matrix(result, n_bands):
    """Print a square matrix lambda_ij."""
    print(f"\n{'':>6}", end="")
    for j in range(n_bands):
        print(f"band {j+1:>2d}", end="  ")
    print()
    for i in range(n_bands):
        print(f"band {i+1:>2d}", end="  ")
        for j in range(n_bands):
            val = result.get((i+1, j+1), 0.0)
            print(f"{val:8.4f}", end="  ")
        print()

    total = sum(result.values())
    print(f"\n  Sum lambda_ij (total) = {total:.4f}")

if __name__ == "__main__":
    fn = sys.argv[1] if len(sys.argv) > 1 else "metal.lambda_pairs"
    print(f"Parsing {fn}...")
    try:
        res = parse_lambda_pairs(fn)
    except FileNotFoundError:
        print(f"File {fn} not found. Did the EPW run finish?")
        sys.exit(1)

    if not res:
        print("No data parsed.")
        sys.exit(1)
    max_band = max(max(k) for k in res.keys())
    print(f"Detected {max_band} bands.")

    format_matrix(res, max_band)

    print("\n  Intraband couplings (diagonal):")
    for i in range(1, max_band+1):
        val = res.get((i, i), 0.0)
        print(f"    lambda_{i}{i} = {val:.4f}")

    print("\n  Interband couplings (off-diagonal):")
    for i in range(1, max_band+1):
        for j in range(1, max_band+1):
            if i != j:
                val = res.get((i, j), 0.0)
                if val > 1e-6:
                    print(f"    lambda_{i}{j} = {val:.4f}")
