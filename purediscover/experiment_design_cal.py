"""Calibration wrapper around experiment_design. Gap 8."""

import sympy as sp

try:
    from purediscover.experiment_design import propose_experiment
except Exception:
    from .experiment_design import propose_experiment


def propose_experiment_calibrated(candidates, data, var_names, x_range, **kwargs):
    x = propose_experiment(candidates, data, var_names, x_range, **kwargs)
    x_sym = sp.Symbol(var_names[0]) if var_names else None
    preds = []
    for c in candidates:
        try:
            expr = c["expr"] if isinstance(c, dict) else c
            preds.append(float(expr.subs({x_sym: x})))
        except Exception:
            preds.append(0.0)
    return x, preds
