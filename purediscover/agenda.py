"""Proactive hypothesis generation from corpus gaps. Handles list or dict corpus."""

from itertools import combinations
from sympy import Symbol

try:
    from purediscover.resource.laws import REGISTRY
except Exception:
    try:
        from purediscover.laws import REGISTRY
    except Exception:
        REGISTRY = []


def _iter_laws(corpus):
    if isinstance(corpus, dict):
        return list(corpus.values())
    try:
        return list(corpus)
    except Exception:
        return []


def _law_expr(law):
    if hasattr(law, "expr"):
        return law.expr
    if isinstance(law, dict):
        return law.get("expr") or law.get("expression")
    return None


class Agenda:
    def __init__(self, corpus=None):
        self.corpus = corpus if corpus is not None else REGISTRY

    def present_variables(self):
        present = set()
        for law in _iter_laws(self.corpus):
            expr = _law_expr(law)
            if expr is None:
                continue
            try:
                present |= set(str(s) for s in expr.free_symbols)
            except Exception:
                continue
        return present

    def missing_variable_combinations(self, max_vars=3, universe=None):
        universe = universe or ["m", "v", "r", "t", "T", "q", "E", "B", "g", "F", "a", "p"]
        present = self.present_variables()
        candidates = set()
        for r in range(2, max_vars + 1):
            for combo in combinations(universe, r):
                if not all(c in present for c in combo):
                    candidates.add(combo)
        return candidates

    def propose_laws(self, n=5):
        out = []
        for combo in list(self.missing_variable_combinations())[:n]:
            vars_ = [Symbol(c) for c in combo]
            if len(vars_) >= 2:
                expr = vars_[0] * vars_[1] ** 2
            else:
                expr = vars_[0]
            out.append({"target": expr, "vars": combo, "reason": "missing_variable_gap"})
        return out
