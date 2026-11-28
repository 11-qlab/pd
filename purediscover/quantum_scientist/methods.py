"""Fit-method registry."""
import numpy as np
from scipy.optimize import curve_fit


def _mc3_full(X, A, B, C):
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    denom = np.clip(lam - C * mu, 0.02, None)
    return A * w * np.exp(-np.clip(B / denom, -50, 50))


def _mc3_no_mu(X, A, B):
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    return A * w * np.exp(-np.clip(B / np.clip(lam, 1e-3, None), -50, 50))


def _mc4_free_b(X, A, b, B):
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    return A * np.power(np.clip(w, 1e-3, None), b) * np.exp(-np.clip(B / np.clip(lam, 1e-3, None), -50, 50))


def _mc5_full(X, A, b, B, D):
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    return (A * np.power(np.clip(w, 1e-3, None), b)
              * np.exp(-np.clip(B / np.clip(lam, 1e-3, None), -50, 50))
              * np.exp(-D * mu))


def _mc6_extended(X, A, b, B0, B1, D):
    """Extended: linear lambda in the exponent (from lambda_dependent test).

    Tc = A * omega_log^b * exp(-(B0 + B1*lambda)/lambda) * exp(-D*mu*)

    Reduces to mc5 when B1=0. Adds one parameter to allow exponent
    shape to vary with lambda.  Used when mc5_full is winner AND residuals
    remain systematic.
    """
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    return (A * np.power(np.clip(w, 1e-3, None), b)
              * np.exp(-np.clip((B0 + B1 * lam) / np.clip(lam, 1e-3, None), -50, 50))
              * np.exp(-D * mu))


def _mc7_logwlog(X, A, b, B, D):
    """Extended with log(omega_log)^b instead of omega_log^b.

    log(omega_log) is sublinear at high omega_log, matching the residual
    signature seen on hydrides_real (over-prediction at high omega_log).
    This is the new_method proposal in agenda.json for hydrides_real.
    """
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    logw = np.log(np.clip(w, 1.01, None))
    return (A * np.power(np.clip(logw, 1e-3, None), b)
              * np.exp(-np.clip(B / np.clip(lam, 1e-3, None), -50, 50))
              * np.exp(-D * mu))


def _power_3var(X, A, a, b, c):
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    return (A * np.power(np.clip(lam, 1e-3, None), a)
              * np.power(np.clip(w, 1e-3, None), b)
              * np.power(np.clip(mu, 1e-3, None), c))


def _fit(fn, p0, bounds, X, y):
    try:
        popt, _ = curve_fit(fn, X, y, p0=p0, bounds=bounds,
                              maxfev=500000, method="trf",
                              loss="soft_l1", f_scale=20.0)
        pred = fn(X, *popt)
        return {"ok": True, "params": popt.tolist(),
                "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
                "pred": pred, "fn": fn,
    "power_5var": {"fn": _power_nvar, "n_params": 6,
                    "p0": [100, 1, 1, 1, 1, 1],
                    "bounds": ([0.01, -3, -3, -3, -3, -3], [1e5, 3, 3, 3, 3, 3]),
                    "features": None},
}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _power_nvar(X, *params):
    """Generic: y = A * x_0^a0 * x_1^a1 * ... * x_{n-2}^{a_{n-2}}
    First param is A, remaining params are the exponents.
    """
    n_exponents = len(params) - 1
    A = params[0]
    exponents = params[1:]
    result = np.full(X.shape[0], float(A))
    for i in range(min(n_exponents, X.shape[1])):
        result *= np.power(np.clip(X[:, i], 1e-3, None), exponents[i])
    return result


METHODS = {
    "mc3_no_mu":   {"fn": _mc3_no_mu,   "n_params": 2,
                     "features": ("lambda", "omega_log"),
                     "p0": [8, 2.4], "bounds": ([0.01, 0.1], [1000, 10])},
    "mc3_with_mu": {"fn": _mc3_full,    "n_params": 3,
                     "features": ("lambda", "omega_log", "mu_star"),
                     "p0": [8, 2.4, 0.5], "bounds": ([0.01, 0.1, -5], [1000, 10, 20])},
    "mc4_free_b":  {"fn": _mc4_free_b,  "n_params": 3,
                     "features": ("lambda", "omega_log"),
                     "p0": [8, 1.0, 2.4], "bounds": ([0.01, 0.1, 0.1], [1000, 3, 10])},
    "mc5_full":    {"fn": _mc5_full,    "n_params": 4,
                     "features": ("lambda", "omega_log", "mu_star"),
                     "p0": [8, 1.0, 2.4, 0.5], "bounds": ([0.01, 0.1, 0.1, -5], [1000, 3, 10, 20])},
    "power_3var":  {"fn": _power_3var,  "n_params": 4,
                     "features": None,  # any 3 features
                     "p0": [100, 1.0, 0.5, -0.2],
                     "bounds": ([0.01, -3, -3, -3], [1e5, 3, 3, 3])},
    "mc6_extended": {"fn": _mc6_extended, "n_params": 5,
                     "features": ("lambda", "omega_log", "mu_star"),
                     "p0": [8, 1.0, 2.4, 0.0, 0.5],
                     "bounds": ([0.01, 0.1, 0.1, -5, -5], [1000, 3, 10, 5, 20])},
    "mc7_logwlog": {"fn": _mc7_logwlog, "n_params": 4,
                     "features": ("lambda", "omega_log", "mu_star"),
                     "p0": [10, 1.0, 2.4, 0.5],
                     "bounds": ([0.01, 0.1, 0.1, -5], [1000, 5, 10, 20])},
    "power_5var": {"fn": _power_nvar, "n_params": 6,
                    "p0": [100, 1, 1, 1, 1, 1],
                    "bounds": ([0.01, -3, -3, -3, -3, -3], [1e5, 3, 3, 3, 3, 3]),
                    "features": None},
}


def fit_method(name, X, y, min_n=5):
    if name not in METHODS:
        raise ValueError(f"unknown method {name}")
    if len(y) < min_n:
        return {"ok": False, "error": f"n={len(y)} < min_n={min_n}"}
    m = METHODS[name]
    return _fit(m["fn"], m["p0"], m["bounds"], X, y)


# Load any persisted LLM-adopted methods
try:
    from purediscover.quantum_scientist import methods_llm
    if hasattr(methods_llm, "LLM_METHODS_SPEC"):
        METHODS.update(methods_llm.LLM_METHODS_SPEC)
except ImportError:
    pass
