"""
Beam-search candidate generator.

Not brute-force BFS (that explodes). Instead:
  1. Seed with variables + constants
  2. Iteratively apply operators to the best-K expressions
  3. Dedupe by signature
  4. Keep the K best by current fit score
  5. Every iteration produces a larger, smarter frontier

This is the method symbolic-regression libraries use. Complexity budget
limits the search to expressions of size <= max_size.
"""
import numpy as np
from typing import List, Tuple
from .rt_grammar_v2 import (
    Expr, var, const, BINARY, UNARY, evaluate, rmse, score, canonicalize
)

def generate(
    env: dict,
    target: np.ndarray,
    max_size: int = 12,
    beam_width: int = 200,
    constants: Tuple[float, ...] = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, np.pi, np.e),
    verbose: bool = False,
) -> List[Tuple[Expr, float]]:
    """
    Return top beam_width expressions by score.
    env: {var_name: np.array}
    target: np.array
    """
    # seed frontier
    seeds: List[Expr] = []
    for name in env:
        seeds.append(var(name))
    for c in constants:
        seeds.append(const(c))

    # dedupe seeds by signature
    seen = {}
    for e in seeds:
        seen[e.signature()] = e

    frontier = list(seen.values())

    # iterative expansion
    for iteration in range(max_size):
        # score current frontier
        scored = []
        for e in frontier:
            try:
                s = score(e, env, target)
            except Exception:
                s = float('inf')
            scored.append((e, s))
        scored.sort(key=lambda x: x[1])
        # keep beam
        frontier = [e for e, s in scored[:beam_width]]

        if verbose:
            best = scored[0]
            print(f"  iter {iteration}: frontier={len(frontier)}, "
                  f"best={best[1]:.4f}, expr={best[0]}")

        # expand
        new = {}
        for e in frontier:
            # unary
            for opn in UNARY:
                try:
                    child = Expr(opn, (e,))
                    if child.size <= max_size * 2:
                        child = canonicalize(child)
                        new[child.signature()] = child
                except Exception:
                    pass
            # binary with other frontier members (limited to avoid N^2 explosion)
            for e2 in frontier[:50]:
                for opn in BINARY:
                    try:
                        child = Expr(opn, (e, e2))
                        if child.size <= max_size * 2:
                            child = canonicalize(child)
                            new[child.signature()] = child
                    except Exception:
                        pass

        # check termination
        if not new:
            break
        frontier = list(new.values())

    # final scoring
    scored = []
    for e in frontier:
        try:
            s = score(e, env, target)
        except Exception:
            s = float('inf')
        scored.append((e, s))
    scored.sort(key=lambda x: x[1])
    return scored[:beam_width]
