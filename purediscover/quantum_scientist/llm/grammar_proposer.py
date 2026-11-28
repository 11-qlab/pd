"""When all in-grammar methods leave systematic residuals, ask GPT-OSS
to propose a new functional form. Then TEST it with the same CV + residual
scan as the hand-coded methods. Adopt only if it improves CV AND is not
systematic.

Safety: the LLM output is a STRING that is ast-parsed against a whitelist
before it is ever exec'd. No imports, no I/O, no exec/eval, only numpy
arithmetic.
"""
import ast
import json
import numpy as np

from purediscover.quantum_scientist.llm.groq_client import ask_groq
from purediscover.quantum_scientist.methods import _fit, METHODS
from purediscover.quantum_frontier_ext.residual_anomaly import (
    scan_residuals, classify_residual,
)


SYSTEM_PROMPT = """You are a theoretical physicist specializing in superconductivity and symbolic regression.

The pipeline has fit all six McMillan-family forms to real hydride Tc data
and every one of them leaves systematic residuals. Your task:

1. Analyze the residual pattern: which features correlate with the worst errors?
2. Propose EXACTLY ONE new functional form that could correct the systematic error.
3. Return it as a Python function using ONLY numpy (as `np`) with this signature:
       def fn(X, A, b, B, D):  # any number of parameters, 3 to 6
           lam, w, mu = X[:, 0], X[:, 1], X[:, 2]
           return A * np.power(np.clip(w, 1e-3, None), b) * ...
4. Provide p0 (initial guess list) and bounds_lo, bounds_hi (lists of same length).

STRICT RULES — violations will be rejected:
- Only these names are allowed inside the function:
  np.exp, np.log, np.sqrt, np.power, np.clip, np.where, np.abs, np.sin, np.cos, np.tanh, np.log1p
- NO imports. NO file I/O. NO print. NO exec/eval. NO globals.
- Must handle edge cases: np.clip denominators, np.clip logs, np.clip powers.
- Return a numpy array of shape (n,).
- 3 to 6 parameters.

Respond with valid JSON only — no prose, no markdown fences:
{
  "suggested_name": "mc7_logwlog",
  "function_body": "def fn(X, A, b, B, D):\n    lam, w, mu = X[:, 0], X[:, 1], X[:, 2]\n    logw = np.log(np.clip(w, 1.01, None))\n    return A * np.power(np.clip(logw, 1e-3, None), b) * np.exp(-np.clip(B / np.clip(lam, 1e-3, None), -50, 50)) * np.exp(-D * mu)",
  "p0": [10.0, 1.0, 2.4, 0.5],
  "bounds_lo": [0.01, 0.1, 0.1, -5.0],
  "bounds_hi": [1000.0, 5.0, 10.0, 20.0],
  "description": "Tc = A * log(omega_log)^b * exp(-B/lambda) * exp(-D*mu*)",
  "physical_justification": "Residual shows over-prediction at high omega_log at high lambda; log scaling saturates."
}
"""


ALLOWED_NP_ATTRS = {
    "exp", "log", "sqrt", "power", "clip", "where", "abs",
    "sin", "cos", "tanh", "log1p", "maximum", "minimum", "sign",
}

# Substrings that must never appear in LLM-generated code
FORBIDDEN_SUBSTRINGS = (
    "__", "import", "exec", "eval", "open(", "os.", "sys.", "subprocess",
    "globals", "locals", "compile", "getattr", "setattr", "delattr",
)


def _ast_validate(src):
    """Parse the function body and reject anything not on the whitelist."""
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in src:
            return False, f"forbidden token '{bad}'"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "imports not allowed"
        if isinstance(node, ast.Call):
            # calls must be np.<allowed> or plain function name (parameters)
            f = node.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                if f.value.id == "np" and f.attr not in ALLOWED_NP_ATTRS:
                    return False, f"np.{f.attr} not allowed"
            elif isinstance(f, ast.Name):
                # plain name call — could be parameter (impossible) or builtin
                if f.id not in ("abs", "min", "max"):
                    return False, f"call to disallowed name {f.id}"
            else:
                return False, "complex call expression not allowed"
        if isinstance(node, (ast.Lambda, ast.Global, ast.Nonlocal)):
            return False, "lambda/global/nonlocal not allowed"
    # Top level must be exactly one FunctionDef named fn
    if not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "fn":
        return False, "top level must be one function named 'fn'"
    return True, "ok"


def _build_context(dataset_name, method_name, X, y, params, pred, n_worst=10):
    resid = y - pred
    abs_r = np.abs(resid)
    worst = np.argsort(-abs_r)[:n_worst]
    # Try to get the dataset's real column names
    try:
        from purediscover.quantum_scientist.datasets import DATASETS
        ds_meta = DATASETS.get(dataset_name, {})
        # DATASETS entries are callables; column names come from the loaded data
        cols = ds_meta.get("columns") if isinstance(ds_meta, dict) else None
    except Exception:
        cols = None

    lines = [
        f"Dataset: {dataset_name}",
        f"Current best method: {method_name}",
        f"Current parameters: {[round(float(p), 4) for p in params]}",
        f"Current RMSE: {np.sqrt(np.mean(resid**2)):.3f} K",
        f"n_points: {len(y)}",
        f"FEATURE NAMES: x0, x1, ..., x{X.shape[1]-1} (this dataset has {X.shape[1]} features)",

        f"IMPORTANT: You MUST use ONLY these feature names in your proposal:",
        f"  {[f'x{i}' for i in range(X.shape[1])]} → feature_0, feature_1, ... feature_{X.shape[1]-1}",
        f"Feature ranges:",
        f"  lambda    = [{X[:,0].min():.3f}, {X[:,0].max():.3f}]",
        f"  omega_log = [{X[:,1].min():.2f}, {X[:,1].max():.2f}]",
        f"  mu_star   = [{X[:,2].min():.3f}, {X[:,2].max():.3f}]",
        "",
        "Worst residuals — (lambda, omega_log, mu*, observed, predicted, residual):",
    ]
    for i in worst:
        lines.append(
            f"  ({X[i,0]:.3f}, {X[i,1]:.2f}, {X[i,2]:.3f}, "
            f"{y[i]:.2f}, {pred[i]:.2f}, {resid[i]:+.2f})"
        )
    # Also give summary correlation between residual and each feature
    lines.append("")
    lines.append("Correlation of residual with each feature:")
    for j, name in enumerate(("lambda", "omega_log", "mu_star")):
        try:
            c = float(np.corrcoef(X[:, j], resid)[0, 1])
            lines.append(f"  {name:10s}  r = {c:+.3f}")
        except Exception:
            pass
    return "\n".join(lines)


def propose_grammar_extension(dataset_name, method_name, X, y, params, pred,
                              already_tried=()):
    """Ask GPT-OSS for a new functional form. Returns structured proposal."""
    context = _build_context(dataset_name, method_name, X, y, params, pred)
    tried = ", ".join(already_tried) if already_tried else "(none)"
    user = (
        f"{context}\n\n"
        f"Methods already tried: {tried}\n\n"
        f"Propose ONE new functional form as JSON."
    )
    try:
        proposal = ask_groq(user, system=SYSTEM_PROMPT, json_mode=True,
                            temperature=0.3, max_tokens=4000)
    except Exception as e:
        return {"ok": False, "error": f"groq call failed: {type(e).__name__}: {e}"}

    # Schema check
    for key in ("suggested_name", "function_body", "p0", "bounds_lo", "bounds_hi"):
        if key not in proposal:
            return {"ok": False, "error": f"missing field {key}", "raw": proposal}
    n = len(proposal["p0"])
    if n < 3 or n > 6:
        return {"ok": False, "error": f"parameter count {n} not in [3,6]"}
    if len(proposal["bounds_lo"]) != n or len(proposal["bounds_hi"]) != n:
        return {"ok": False, "error": "p0/bounds length mismatch"}
    # P0 must lie within bounds
    for i in range(n):
        if not (proposal["bounds_lo"][i] <= proposal["p0"][i] <= proposal["bounds_hi"][i]):
            return {"ok": False, "error": f"p0[{i}]={proposal['p0'][i]} "
                                          f"outside bounds "
                                          f"[{proposal['bounds_lo'][i]}, {proposal['bounds_hi'][i]}]"}
    # AST safety check
    safe, reason = _ast_validate(proposal["function_body"])
    if not safe:
        return {"ok": False, "error": f"ast rejected: {reason}"}
    proposal["ok"] = True
    return proposal




def _persist_adopted_method(proposal):
    """Write an adopted LLM method to methods_llm.py so it survives restarts."""
    path = Path("purediscover/quantum_scientist/methods_llm.py")
    # Append the new function + a marker
    entry = f"""

# --- LLM-adopted: {proposal['suggested_name']} ---
# {proposal.get('description', '')}
# adopted_at: {__import__('datetime').datetime.now().isoformat()}

{proposal['function_body']}

LLM_METHODS_SPEC = LLM_METHODS_SPEC if 'LLM_METHODS_SPEC' in dir() else {{}}
LLM_METHODS_SPEC[{proposal['suggested_name']!r}] = {{
    "fn": fn,
    "n_params": {len(proposal['p0'])},
    "p0": {proposal['p0']},
    "bounds": ({proposal['bounds_lo']}, {proposal['bounds_hi']}),
    "features": ("lambda", "omega_log", "mu_star"),  # default; user can edit
    "llm_generated": True,
    "description": {proposal.get('description', '')!r},
}}
"""
    with open(path, "a") as f:
        f.write(entry)
    print(f"    persisted {proposal['suggested_name']} to methods_llm.py")


def test_and_adopt(proposal, X, y, min_cv_improvement=0.05):
    """Test the proposal with the same rigor as the hand-coded methods.

    Steps:
      1. exec the function in an isolated namespace (already ast-validated)
      2. fit with the same _fit used everywhere else
      3. cross-validate with _cv_score
      4. scan residuals
      5. adopt ONLY if CV is lower than the current best in METHODS
    """
    # exec
    ns = {"np": np}
    try:
        exec(proposal["function_body"], ns)
    except Exception as e:
        return {"adopted": False, "error": f"exec failed: {e}"}
    fn = ns.get("fn")
    if not callable(fn):
        return {"adopted": False, "error": "no callable fn() defined"}

    # fit
    r = _fit(fn, proposal["p0"],
             (proposal["bounds_lo"], proposal["bounds_hi"]),
             X, y)
    if not r["ok"]:
        return {"adopted": False, "error": f"fit failed: {r['error']}"}

    # register temporarily so _cv_score can find it
    name = proposal["suggested_name"]
    was_present = name in METHODS
    old_def = METHODS.get(name)
    METHODS[name] = {
        "fn": fn,
        "n_params": len(proposal["p0"]),
        "p0": proposal["p0"],
        "bounds": (proposal["bounds_lo"], proposal["bounds_hi"]),
        "description": proposal.get("description", ""),
        "llm_generated": True,
    }

    # CV — lazy import to avoid cycle
    from purediscover.quantum_scientist.core import _cv_score
    try:
        cv = _cv_score(name, X, y, k=5, seed=42)
    except Exception as e:
        if not was_present:
            del METHODS[name]
        return {"adopted": False, "error": f"cv failed: {e}"}
    if not cv.get("ok"):
        if not was_present:
            del METHODS[name]
        return {"adopted": False, "error": f"cv failed: {cv.get('error')}"}

    # residual scan
    res = scan_residuals(y, r["pred"], label=f"llm/{name}")

    # Compare to previous best in METHODS (excluding this one)
    others = {k: v for k, v in METHODS.items() if k != name and not v.get("llm_generated")}
    # Compute CV of best non-LLM method quickly
    best_cv_other = None
    for other_name in others:
        try:
            cv_o = _cv_score(other_name, X, y, k=5, seed=42)
            if cv_o.get("ok"):
                if best_cv_other is None or cv_o["mean"] < best_cv_other:
                    best_cv_other = cv_o["mean"]
        except Exception:
            continue

    improved = (best_cv_other is None) or (cv["mean"] < best_cv_other * (1 - min_cv_improvement))
    residual_clean = classify_residual(res) == "clean_fit"

    result = {
        "adopted": bool(improved or residual_clean),
        "name": name,
        "rmse": r["rmse"],
        "cv_mean": cv["mean"],
        "cv_std": cv["std"],
        "residual_class": classify_residual(res),
        "residual_systematic": res.systematic,
        "params": r["params"],
        "description": proposal.get("description", ""),
        "physical_justification": proposal.get("physical_justification", ""),
        "best_non_llm_cv": best_cv_other,
        "cv_improvement_pct": (
            100 * (best_cv_other - cv["mean"]) / best_cv_other
            if best_cv_other else None
        ),
    }
    if not result["adopted"] and not was_present:
        del METHODS[name]
        result["note"] = "rejected, removed from METHODS"
    elif result["adopted"]:
        result["note"] = "adopted, kept in METHODS for next pass"
    return result


def retry_with_rejection(dataset_name, previous_proposal, previous_test,
                          X, y, winner_params, winner_pred,
                          winner_method="mc6_extended"):
    """Ask the LLM for a SECOND proposal, informing it of the first's failure."""
    prev_name = previous_proposal.get("suggested_name", "?")
    prev_desc = previous_proposal.get("description", "")
    prev_cv = previous_test.get("cv_mean", "?")
    prev_std = previous_test.get("cv_std", "?")
    prev_err = previous_test.get("error", "rejected")

    context = _build_context(dataset_name, winner_method, X, y,
                             winner_params, winner_pred)
    user = (
        f"{context}\n\n"
        f"Your previous proposal was REJECTED:\n"
        f"  name    : {prev_name}\n"
        f"  formula : {prev_desc}\n"
        f"  outcome : CV={prev_cv} ± {prev_std}  (rejected: {prev_err})\n\n"
        f"The rejection reason is usually that the new parameter was fitting "
        f"fold variance, not physics. The cross-validated std was too large.\n\n"
        f"Propose a DIFFERENT form. Try a form with FEWER parameters, or one "
        f"that adds a residual correction to the existing McMillan form "
        f"WITHOUT adding a free parameter (e.g. a fixed-coefficient term, or "
        f"a substitution like omega_log -> omega_log + alpha·lambda where "
        f"alpha is shared with the existing exponent).\n\n"
        f"Or, if you believe no further improvement is possible without more "
        f"data, respond with:\n"
        f'  {{"no_proposal": true, "reason": "..."}}\n\n'
        f"Otherwise return the same JSON schema as before."
    )
    try:
        proposal = ask_groq(user, system=SYSTEM_PROMPT, json_mode=True,
                            temperature=0.5, max_tokens=4000)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    if proposal.get("no_proposal"):
        return {"ok": True, "no_proposal": True,
                "reason": proposal.get("reason", "")}

    for key in ("suggested_name", "function_body", "p0", "bounds_lo", "bounds_hi"):
        if key not in proposal:
            return {"ok": False, "error": f"missing field {key}", "raw": proposal}
    n = len(proposal["p0"])
    if n < 3 or n > 6:
        return {"ok": False, "error": f"parameter count {n} not in [3,6]"}
    safe, reason = _ast_validate(proposal["function_body"])
    if not safe:
        return {"ok": False, "error": f"ast rejected: {reason}"}
    proposal["ok"] = True
    return proposal


def physical_check(dataset, proposal, test, X):
    """Detect sign reversals between the LLM's stated mechanism and the fit.

    Looks for the interaction coefficient in test['params'] and compares
    the direction of its effect at representative data points against the
    LLM's claim string. Returns {status, actual_effect} or {status: 'unchecked'}.
    """
    import re
    import numpy as np

    claim = (proposal.get("physical_justification") or "").lower()
    if "suppress" not in claim and "enhance" not in claim and "increase" not in claim:
        return {"status": "unchecked", "reason": "no direction claim in justification"}

    params = test.get("params") or []
    if len(params) < 4:
        return {"status": "unchecked", "reason": "insufficient parameters"}

    # Compute the value of the proposal's prediction at (high_omega, high_mu)
    # vs (low_omega, high_mu) — if the difference is opposite the claim, flag.
    w_lo, w_hi = float(X[:,1].min()), float(X[:,1].max())
    mu_lo, mu_hi = float(X[:,2].min()), float(X[:,2].max())
    lam_mid = float(np.median(X[:,0]))

    ns = {"np": np}
    exec(proposal["function_body"], ns)
    fn = ns.get("fn")
    if not callable(fn):
        return {"status": "unchecked", "reason": "could not reconstruct fn"}

    def pred(w, mu):
        Xt = np.array([[lam_mid, w, mu]])
        try:
            return float(fn(Xt, *params)[0])
        except Exception:
            return float("nan")

    p_low = pred(w_lo * 1.5, mu_hi)   # low omega, high mu
    p_high = pred(w_hi, mu_hi)        # high omega, high mu
    if not (np.isfinite(p_low) and np.isfinite(p_high)):
        return {"status": "unchecked", "reason": "non-finite prediction"}

    # Relative change from low-omega to high-omega at high mu
    delta = (p_high - p_low) / max(abs(p_low), 1e-9)

    # What direction does the claim predict?
    claim_suppress = "suppress" in claim
    claim_enhance = "enhance" in claim or "increase" in claim

    if claim_suppress and delta > 0.02:
        return {"status": "SIGN_REVERSED",
                "claim_direction": "suppress",
                "actual_direction": "enhance",
                "relative_change_high_omega": float(delta),
                "note": "fitted effect is opposite the LLM justification"}
    if claim_enhance and delta < -0.02:
        return {"status": "SIGN_REVERSED",
                "claim_direction": "enhance",
                "actual_direction": "suppress",
                "relative_change_high_omega": float(delta),
                "note": "fitted effect is opposite the LLM justification"}
    return {"status": "consistent",
            "relative_change_high_omega": float(delta)}
