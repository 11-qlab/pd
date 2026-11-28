"""Persistent outer loop. Handles list/dict corpus, reduces multi-var laws,
supports default/quantum/all corpus selection."""

import json
import time
import sympy as sp
from pathlib import Path
from dataclasses import dataclass, asdict

try:
    from purediscover.closed_loop import ClosedLoopDiscovery
except Exception:
    from .closed_loop import ClosedLoopDiscovery

try:
    from purediscover.resource.laws import REGISTRY
except Exception:
    try:
        from purediscover.laws import REGISTRY
    except Exception:
        REGISTRY = []


def _law_name(item, index):
    for attr in ("name", "id", "law_name", "title"):
        if hasattr(item, attr):
            v = getattr(item, attr)
            if v:
                return str(v)
    if isinstance(item, dict):
        for key in ("name", "id", "law_name", "title"):
            if item.get(key):
                return str(item[key])
    return f"law_{index}"


def normalize_corpus(corpus):
    if corpus is None:
        return {}
    if isinstance(corpus, dict):
        return dict(corpus)
    try:
        return {_law_name(it, i): it for i, it in enumerate(corpus)}
    except Exception:
        return {}


def _law_expr(law):
    expr = None
    if hasattr(law, "expr"):
        expr = law.expr
    elif isinstance(law, dict):
        expr = law.get("expr") or law.get("expression")
    if expr is None:
        return None
    if isinstance(expr, str):
        try:
            return sp.sympify(expr)
        except Exception:
            return None
    return expr


def _reduce_to_univariate(expr, constants=None):
    """Fix every free symbol except the alphabetically-first one."""
    syms = sorted(expr.free_symbols, key=str)
    if len(syms) <= 1:
        return expr, len(syms)
    primary = syms[0]
    fixed = {}
    for i, s in enumerate(syms[1:], start=1):
        if constants and str(s) in constants:
            fixed[s] = constants[str(s)]
        else:
            fixed[s] = 1.0 + 0.3 * i
    return expr.subs(fixed), len(syms)


@dataclass
class RunRecord:
    law_name: str
    iteration: int
    expression: str
    fit_error: float
    novelty_class: str
    audit_accept: bool
    n_variables: int
    timestamp: float


class ResearchDaemon:
    def __init__(self, state_path="daemon_state.json", corpus=None, budget_s=3600):
        self.state_path = Path(state_path)
        self.corpus = normalize_corpus(corpus if corpus is not None else REGISTRY)
        self.budget_s = budget_s
        self.history = []
        self._load()

    def _load(self):
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text())
                # tolerate missing n_variables on old records
                for r in raw:
                    r.setdefault("n_variables", 1)
                self.history = [RunRecord(**r) for r in raw]
            except Exception:
                self.history = []

    def _save(self):
        self.state_path.write_text(
            json.dumps([asdict(r) for r in self.history], indent=2)
        )

    def run_once(self, law_name):
        if law_name not in self.corpus:
            return None
        raw_expr = _law_expr(self.corpus[law_name])
        if raw_expr is None:
            print(f"  [{law_name}] no expr, skipped")
            return None
        expr, n_vars = _reduce_to_univariate(raw_expr)
        if n_vars > 1:
            print(f"  [{law_name}] reduced {n_vars}-var -> {expr}")

        # pre-check: does the ground truth produce non-zero data?
        try:
            samples = [float(expr.subs({list(expr.free_symbols)[0] if expr.free_symbols else sp.Symbol('x'): x}))
                       for x in (0.5, 1.0, 2.0)]
            if all(abs(v) < 1e-15 for v in samples):
                print(f"  [{law_name}] WARN ground truth is zero for all samples - skipped")
                return None
        except Exception:
            pass

        loop = ClosedLoopDiscovery(
            ground_truth_expr=expr,
            x_range=(0.1, 10.0),
            max_iterations=5,
            time_budget_direct=2.0,
            time_budget_compose=5.0,
        )
        result = loop.run()
        discovered = getattr(result, "discovered_expr", None)
        novelty_class = "NONE"
        try:
            from purediscover.novelty import classify_novelty
            if discovered is not None:
                novelty_class = classify_novelty(discovered)["class"]
        except Exception:
            pass
        audit_accept = False
        try:
            from purediscover.audit import audit_discovery
            node_count = sum(1 for _ in discovered.preorder_traversal()) if discovered is not None else 0
            audit_accept = audit_discovery(
                law_name=law_name,
                node_count=node_count,
                consistency_error=getattr(result, "discovered_fit", 1.0) or 1.0,
            ).accept
        except Exception:
            pass
        record = RunRecord(
            law_name=law_name,
            iteration=getattr(result, "final_iteration", 0),
            expression=str(discovered) if discovered is not None else "",
            fit_error=getattr(result, "discovered_fit", 1.0) or 1.0,
            novelty_class=novelty_class,
            audit_accept=audit_accept,
            n_variables=n_vars,
            timestamp=time.time(),
        )
        self.history.append(record)
        self._save()
        return record

    def run_forever(self, interval_s=60):
        start = time.time()
        names = list(self.corpus.keys())
        while time.time() - start < self.budget_s:
            for name in names:
                try:
                    self.run_once(name)
                except Exception:
                    continue
            time.sleep(interval_s)


def _load_corpus(kind):
    if kind == "default":
        return REGISTRY
    if kind == "quantum":
        from purediscover.quantum_laws import QUANTUM_LAWS
        return QUANTUM_LAWS
    if kind == "all":
        try:
            from purediscover.quantum_laws import QUANTUM_LAWS
        except Exception:
            QUANTUM_LAWS = []
        base = normalize_corpus(REGISTRY)
        quantum = normalize_corpus(QUANTUM_LAWS)
        return {**base, **quantum}
    return REGISTRY


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=3600)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--state", default="daemon_state.json")
    ap.add_argument("--corpus", choices=["default", "quantum", "all"], default="default")
    args = ap.parse_args()
    corpus = _load_corpus(args.corpus)
    d = ResearchDaemon(state_path=args.state, corpus=corpus, budget_s=args.budget)
    print(f"corpus={args.corpus}  laws={len(d.corpus)}")
    if not d.corpus:
        print("empty corpus - check REGISTRY / quantum_laws import path")
        return
    if args.once:
        for name in list(d.corpus.keys()):
            r = d.run_once(name)
            print(r)
    else:
        d.run_forever(interval_s=args.interval)


if __name__ == "__main__":
    main()
