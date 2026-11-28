"""Verification: baseline, provenance, directive, calibration."""

import sympy as sp

try:
    from purediscover.resource.laws import REGISTRY
except Exception:
    try:
        from purediscover.laws import REGISTRY
    except Exception:
        REGISTRY = []


def _law_name(law, index):
    for attr in ("name", "id", "law_name", "title"):
        if hasattr(law, attr):
            v = getattr(law, attr)
            if v:
                return str(v)
    if isinstance(law, dict):
        for key in ("name", "id", "law_name", "title"):
            if law.get(key):
                return str(law[key])
    return f"law_{index}"


def _lookup_registry(name):
    if isinstance(REGISTRY, dict):
        return REGISTRY.get(name)
    try:
        for i, item in enumerate(REGISTRY):
            if _law_name(item, i) == name:
                return item
    except Exception:
        return None
    return None


def _law_expr(law):
    if law is None:
        return None
    if hasattr(law, "expr"):
        return law.expr
    if isinstance(law, dict):
        return law.get("expr") or law.get("expression")
    return None


def beats_baseline(expr, data, var_names=None, margin=0.05):
    if not data:
        return False
    y_vals = [y for _, y in data]
    mean_y = sum(y_vals) / len(y_vals)
    baseline_err = sum(abs(y - mean_y) for y in y_vals) / len(y_vals)
    model_errors = []
    for env, y in data:
        sub = {}
        for k, v in env.items():
            try:
                sub[sp.Symbol(str(k))] = v
            except Exception:
                continue
        try:
            pred = float(expr.subs(sub))
            model_errors.append(abs(pred - y))
        except Exception:
            continue
    if not model_errors:
        return False
    model_err = sum(model_errors) / len(model_errors)
    if baseline_err == 0:
        return model_err == 0
    return model_err < baseline_err * (1 - margin)


def provenance_record(law_name, data_path, budget_s):
    return {"law": law_name, "data": str(data_path), "budget_s": budget_s}


def directive_complete(target_name, discovered_expr):
    law = _lookup_registry(target_name)
    target = _law_expr(law)
    if target is None or discovered_expr is None:
        return False
    try:
        return sp.simplify(discovered_expr - target) == 0
    except Exception:
        return False


def brier_score(predictions, outcomes):
    if not predictions or len(predictions) != len(outcomes):
        return None
    return sum((p - o) ** 2 for p, o in zip(predictions, outcomes)) / len(predictions)
