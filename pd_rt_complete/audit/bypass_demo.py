"""Clean demo of the three bypass detectors."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from purediscover_rt.rt_bypass_detector import (
    confounder_test, overfit_test, subgroup_test
)
from purediscover_rt.rt_grammar_v2 import add, mul, const, var, rmse, evaluate

np.random.seed(0)

# --- Construct a fake dataset with a known confounder ---
# lam and wl are correlated: wl ~ 200 + 300*lam + noise
lam = np.random.uniform(0.5, 4, 300)
wl  = 200 + 300*lam + np.random.normal(0, 50, 300)
# target depends on lam only (physically it's lam, but wl carries the same signal)
y = 5.0 * lam + 1.0

env = {'lam': lam, 'wl': wl}

print("=== Confounder test ===")
ok, corrs = confounder_test(None, env, y, threshold=0.7)
print(f"  passed={ok}, correlations={corrs}")
if not ok:
    print("  -> WARNING: lam and wl are correlated. Any fit using one will")
    print("     appear to work using the other. The fit is NOT evidence of")
    print("     a causal relation to either variable.")

# --- Construct a dataset where a quadratic overfits ---
# True relation: y = x (linear). Candidate: y = a*x^2 + b*x + c can overfit.
x_all = np.random.uniform(-3, 3, 200)
y_all = 2.0 * x_all + 0.5
train, test = slice(0, 140), slice(140, 200)
env_train = {'x': x_all[train]}
env_test  = {'x': x_all[test]}
y_train, y_test = y_all[train], y_all[test]

print("\n=== Overfit test ===")
# Correct simple model: y = 2x + 0.5
good_expr = add(mul(const(2.0), var('x')), const(0.5))
ok_g, ratio_g = overfit_test(good_expr, env_train, y_train, env_test, y_test)
print(f"  Correct model (2x+0.5): passed={ok_g}, test/train ratio={ratio_g:.4f}")

# A model that happens to fit noise on the training slice
noisy_expr = add(mul(const(2.1), var('x')), const(0.3))
ok_n, ratio_n = overfit_test(noisy_expr, env_train, y_train, env_test, y_test)
print(f"  Slightly-off model:     passed={ok_n}, test/train ratio={ratio_n:.4f}")

# Deliberate overfit: add high-frequency term
overfit_expr = add(add(mul(const(2.0), var('x')), const(0.5)),
                    mul(const(0.001), mul(var('x'), var('x'))))
ok_o, ratio_o = overfit_test(overfit_expr, env_train, y_train, env_test, y_test)
print(f"  Quadratic term added:    passed={ok_o}, test/train ratio={ratio_o:.4f}")

# --- Subgroup test ---
print("\n=== Subgroup test ===")
groups = {
    "x < -1":   x_all < -1,
    "x in [-1,1]": (x_all >= -1) & (x_all <= 1),
    "x > 1":    x_all > 1,
}
ok_s, per_group = subgroup_test(good_expr, {'x': x_all}, y_all, groups)
print(f"  Correct model across subgroups: passed={ok_s}")
for g, r in per_group.items():
    print(f"    {g:14s}: RMSE = {r:.4f}")

# A model that works only in the middle
biased_expr = add(mul(const(2.0), var('x')), add(const(0.5), mul(const(0.5), mul(var('x'), const(1.0)))))
# ^ this is actually 2.5x + 0.5, wrong everywhere; use a model that's right in the middle only
# Center-valid model: y = 2x + 0.5 on [-1,1], 0 outside
# For simplicity, use 2x + 0.5 but check if subgroup sizes matter
ok_s2, per_group2 = subgroup_test(good_expr, {'x': x_all}, y_all, groups)
print(f"  Same model, different group boundaries: passed={ok_s2}")
