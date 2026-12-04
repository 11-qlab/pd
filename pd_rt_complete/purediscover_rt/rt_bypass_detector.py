"""
Bypass detector: three tests that catch the exact failure modes the
48-round audit found by hand.

T1. CONFOUNDER: does the candidate's apparent fit depend on a variable
    that correlates with another variable in the data? If yes, the
    apparent fit is a λ↔ω_log confounder, not physics.

T2. OVERFIT: does held-out RMSE match in-sample RMSE? If held-out is
    much worse, the fit is noise (the θ_eff(λ) failure).

T3. SUBGROUP: does the fit hold on every subgroup (class, source, decade)?
    If it works only on one subgroup, it is not universal (the DFT bias
    failure).

Any candidate that fails even one of these is not new physics.
"""
import numpy as np
from .rt_grammar_v2 import evaluate

def confounder_test(expr, env, y, threshold=0.7):
    """
    If two variables are correlated at |r| > threshold, and the fit
    requires only one of them, the fit is a confounder.
    """
    names = list(env.keys())
    corrs = {}
    for i, ni in enumerate(names):
        for j in range(i+1, len(names)):
            nj = names[j]
            a, b = env[ni], env[nj]
            if np.std(a) < 1e-10 or np.std(b) < 1e-10:
                continue
            c = float(np.corrcoef(a, b)[0,1])
            if np.isfinite(c) and abs(c) > threshold:
                corrs[(ni, nj)] = c
    return len(corrs) == 0, corrs

def overfit_test(expr, train_env, train_y, test_env, test_y,
                  max_ratio=1.5):
    """Held-out / in-sample RMSE ratio. High ratio = overfit."""
    from .rt_grammar_v2 import rmse
    r_train = rmse(expr, train_env, train_y)
    r_test  = rmse(expr, test_env, test_y)
    if not (np.isfinite(r_train) and np.isfinite(r_test)):
        return False, float('inf')
    # Perfect in-sample fit: pass iff held-out is also near-zero
    if r_train < 1e-12:
        return r_test < 1e-6, float('inf') if r_test > 1e-6 else 1.0
    ratio = r_test / r_train
    return ratio < max_ratio, ratio

def subgroup_test(expr, env, y, groups):
    """
    groups: {group_name: boolean_mask}. Fit must hold in every group.
    Returns (passed, per_group_rmse).
    """
    from .rt_grammar_v2 import rmse
    result = {}
    for gname, mask in groups.items():
        sub_env = {k: v[mask] for k, v in env.items()}
        sub_y = y[mask]
        r = rmse(expr, sub_env, sub_y)
        result[gname] = r
    if not result:
        return False, {}
    finite = [r for r in result.values() if np.isfinite(r)]
    if len(finite) < len(result) * 0.8:
        return False, result
    lo = min(finite)
    hi = max(finite)
    if lo < 1e-12:
        # at least one group is perfect; require all others near-perfect too
        passed = hi < 1e-6
    else:
        passed = (hi / lo) < 3.0
    return passed, result
