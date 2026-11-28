"""LLM-adopted methods. Auto-appended by grammar_proposer on adoption."""
import numpy as np

LLM_METHODS_SPEC = {}

# --- LLM-adopted (recovered from prior session): mc8_tanh_corr ---
# Tc = A * log(1+omega)^b * exp(-B/lambda) * exp(-D*mu) * (1 + C*tanh(E*(lambda-2)))
# CV on hydrides_real: 3.675 ± 1.088 K  (+14.2% over mc7)

def _mc8_tanh_corr_fn(X, A, b, B, D, C, E):
    import numpy as np
    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
    logw = np.log1p(np.clip(w, 1e-3, None))
    return (A * np.power(np.clip(logw, 1e-3, None), b)
              * np.exp(-np.clip(B / np.clip(lam, 1e-3, None), -50, 50))
              * np.exp(-D * mu)
              * (1.0 + C * np.tanh(E * (lam - 2.0))))

LLM_METHODS_SPEC["mc8_tanh_corr"] = {
    "fn": _mc8_tanh_corr_fn,
    "n_params": 6,
    "p0": [7, 3.2, 2.4, 2.4, 0.3, 1.0],
    "bounds": ([0.01, 0.1, 0.1, -5, -2, 0.1],
                [1000, 6, 10, 20, 2, 5]),
    "features": ("lambda", "omega_log", "mu_star"),
    "llm_generated": True,
    "description": "mc8_tanh_corr: log-parametrized McMillan with tanh regime change at lambda=2",
}
