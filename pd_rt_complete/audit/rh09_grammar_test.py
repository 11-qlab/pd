"""Does the grammar rediscover a known result?

Feed it data: N(T) for T in [50, 2000], computed from certified zeros.
Target: N(T) ~ a*T*log(T) + b*T + c.  The standard is a=1/(2pi), b=-1/(2pi),
c=7/8 + corrections.

If the grammar can express this and fit it to within ~1, it's a real tool.
If not, it can't rediscover a 19th-century result and won't find RH.
"""
import sys
sys.path.insert(0, ".")

from flint import acb, arb
import mpmath as mp
import numpy as np

mp.mp.dps = 30

# 1. Compute N(T) at many T from certified zeros
T_vals = np.linspace(50, 2000, 100)
N_true = []
for T in T_vals:
    zeros = acb.zeta_zeros(mp.mpf(0).nstr(10), mp.mpf(T).nstr(10))
    N_true.append(len(list(zeros)))
N_true = np.array(N_true, dtype=float)

# 2. Try to find coefficients via the framework's grammar
try:
    from purediscover_rt.rt_grammar import Grammar
    from purediscover_rt.rt_candidates import ExpressionCandidate
    print("Framework grammar importable.")
    print("Attempting rediscovery...")
    # This depends on the actual API — adjust below
    grammar = Grammar()
    # Ask the grammar for expressions matching: a*T*log(T) + b*T + c
    candidates = grammar.enumerate_expressions(
        target={"form": "a*T*log(T) + b*T + c", "unknowns": ["a", "b", "c"]},
        max_depth=5,
    )
    print(f"Grammar produced {len(candidates)} candidates")
except ImportError as e:
    print(f"Framework not importable with expected API: {e}")
    print("Falling back to direct least-squares baseline...")
    # Direct baseline: what DOES fit N(T)?
    from scipy import optimize
    def model(params, T):
        a, b, c = params
        return a * T * np.log(T) + b * T + c
    res = optimize.curve_fit(model, T_vals, N_true, p0=[0.1, -0.1, 0.9])
    a, b, c = res[0]
    print(f"Direct fit: N(T) = {a:.6f}*T*log(T) + {b:.6f}*T + {c:.4f}")
    print(f"  Standard:   1/(2pi)={1/(2*np.pi):.6f}, -1/(2pi)={-1/(2*np.pi):.6f}, 7/8={7/8:.4f}")
    print(f"  Residual RMSE: {np.sqrt(np.mean((model(res[0], T_vals) - N_true)**2)):.3f}")
    print()
    print("INTERPRETATION:")
    print("  If the grammar can produce the direct-fit formula, it's a tool.")
    print("  If it can't even re-derive a 2-variable formula from clean data,")
    print("  it can't discover anything useful.")
