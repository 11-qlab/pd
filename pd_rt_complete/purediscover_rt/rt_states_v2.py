"""
Extended state machine. Adds three validation gates that the 48-round
audit found by hand:

  GATE_FIT          - in-sample fit beats baseline (old S5)
  GATE_HELD_OUT     - held-out fit beats baseline (NEW - this is Fermi)
  GATE_RESIDUAL     - residual has no remaining structure (NEW - this is Pauli)
  GATE_CANONICAL    - survives canonical control set (NEW - the T41 gate)

Fermi principle: a candidate that only fits training data is not evidence.
Dirac principle: prefer lower complexity among equal-fit candidates.
Pauli principle: symmetry check - does the candidate hold up under
                  permutation of variable order / unit rescaling?
"""
from enum import Enum
import numpy as np

class Stage(str, Enum):
    S0_INITIALIZED     = "S0"
    S1_BASELINE        = "S1"
    S2_GRAMMAR         = "S2"
    S3_CANDIDATE       = "S3"
    S4_SYMBOLIC        = "S4"
    S5_NUMERICAL       = "S5"
    S6_FALSIFICATION   = "S6"
    S7_PROOF           = "S7"
    S8_FORMAL          = "S8"
    S9_AUDIT           = "S9"
    S10_HELD_OUT       = "S10"   # NEW: primary Fermi gate
    S11_RESIDUAL       = "S11"   # NEW: is there structure left?
    S12_CANONICAL      = "S12"   # NEW: does it hold on control data?
    S13_ACCEPTED       = "S13"   # only after all three new gates pass

ORDER = list(Stage)

class TransitionError(RuntimeError): pass

class Candidate:
    def __init__(self, name, expr, evidence=None):
        self.name = name
        self.expr = expr
        self.evidence = evidence or {}
        self.stage = Stage.S0_INITIALIZED

    def record(self, key, value, passed):
        self.evidence[key] = {"value": value, "passed": passed}

    def has(self, key, passed=True):
        e = self.evidence.get(key)
        return e is not None and (e["passed"] == passed)

    def advance(self, target: Stage):
        if target == Stage.S13_ACCEPTED:
            required = ["held_out", "residual", "canonical"]
            missing = [k for k in required if not self.has(k)]
            if missing:
                raise TransitionError(f"Cannot accept: missing gates {missing}")
        i = ORDER.index(self.stage)
        j = ORDER.index(target)
        if j != i + 1:
            raise TransitionError(f"Non-adjacent: {self.stage} -> {target}")
        # per-stage evidence requirements
        need = {
            Stage.S10_HELD_OUT: "held_out",
            Stage.S11_RESIDUAL: "residual",
            Stage.S12_CANONICAL: "canonical",
        }.get(target)
        if need and not self.has(need):
            raise TransitionError(f"Blocked: missing {need} evidence")
        self.stage = target
        return self.stage

# --- the three new gates -------------------------------------------------

def gate_held_out(expr, train_env, train_y, test_env, test_y,
                   baseline_rmse_fn, delta=0.10):
    """
    Fermi gate: does candidate beat baseline by >delta on held-out data?
    Returns (passed, ratio).
    """
    from .rt_grammar_v2 import rmse
    try:
        cand_test = rmse(expr, test_env, test_y)
        base_test = baseline_rmse_fn(test_env, test_y)
    except Exception:
        return False, float('inf')
    if not np.isfinite(cand_test) or not np.isfinite(base_test) or base_test == 0:
        return False, float('inf')
    ratio = cand_test / base_test
    return ratio < (1 - delta), ratio

def gate_residual(expr, env, y, max_remaining_corr=0.30):
    """
    Pauli gate: after subtracting prediction, is there structure left?
    If residuals correlate with any input variable at |r| > threshold, fail.
    """
    from .rt_grammar_v2 import evaluate
    pred = evaluate(expr, env)
    resid = y - pred
    mask = np.isfinite(resid) & np.isfinite(pred)
    if mask.sum() < 20:
        return False, {}
    r = resid[mask]
    corrs = {}
    for name, vals in env.items():
        v = vals[mask]
        if np.std(v) < 1e-12: continue
        c = float(np.corrcoef(v, r)[0,1])
        if np.isfinite(c):
            corrs[name] = c
    max_abs = max((abs(v) for v in corrs.values()), default=0)
    return max_abs < max_remaining_corr, corrs

def gate_canonical(expr, canonical_fn, tol=0.20):
    """
    Does the expression, applied to a canonical test set, give predictions
    within tol (relative) of the true values?
    canonical_fn: callable(expr) -> (passed, details)
    """
    return canonical_fn(expr)
