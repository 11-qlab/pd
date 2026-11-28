"""When two candidate formulas fit equally well, propose a discriminating
experiment: a feature combination where their predictions diverge the most.
"""
import numpy as np
from purediscover.quantum_scientist.llm.groq_client import ask_groq


SYSTEM_PROMPT = """You are a physicist designing a deciding experiment.

Two candidate formulas fit the same data equally well. Propose the single
experimental measurement that would discriminate them most cleanly.

Respond with JSON only:
{
  "feature_values": [lambda, omega_log, mu_star],
  "prediction_A": <number>,
  "prediction_B": <number>,
  "separation": <number>,
  "rationale": "one sentence"
}

Rules:
- feature_values must lie inside the current data range
- separation must be |prediction_A - prediction_B| / max(|A|, |B|, 1) > 0.10
  otherwise the experiment cannot distinguish them
- If NO point in the range separates them, respond:
  {"feature_values": null, "separation": null,
   "rationale": "candidates observationally equivalent in range"}
"""


def propose_discriminating_experiment(dataset_name, candidate_a, candidate_b,
                                      X, bounds=None, range_summary=None):
    """candidate_a/b: dict with keys 'name', 'description', 'params'."""
    if range_summary is None:
        range_summary = {
            "lambda": [float(X[:, 0].min()), float(X[:, 0].max())],
            "omega_log": [float(X[:, 1].min()), float(X[:, 1].max())],
            "mu_star": [float(X[:, 2].min()), float(X[:, 2].max())],
        }
    user = (
        f"Dataset: {dataset_name}\n"
        f"Data range: {range_summary}\n\n"
        f"Candidate A:\n"
        f"  name        : {candidate_a['name']}\n"
        f"  description : {candidate_a.get('description', '')}\n"
        f"  params      : {[round(float(p), 4) for p in candidate_a['params']]}\n"
        f"  CV RMSE     : {candidate_a.get('cv_mean', '?')}\n\n"
        f"Candidate B:\n"
        f"  name        : {candidate_b['name']}\n"
        f"  description : {candidate_b.get('description', '')}\n"
        f"  params      : {[round(float(p), 4) for p in candidate_b['params']]}\n"
        f"  CV RMSE     : {candidate_b.get('cv_mean', '?')}\n\n"
        f"Propose the deciding measurement."
    )
    try:
        resp = ask_groq(user, system=SYSTEM_PROMPT, json_mode=True,
                        temperature=0.2, max_tokens=600)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    if resp.get("feature_values") is None:
        return {
            "ok": True,
            "discriminable": False,
            "rationale": resp.get("rationale", "no separating point"),
        }

    vals = resp["feature_values"]
    if not isinstance(vals, list) or len(vals) != 3:
        return {"ok": False, "error": f"bad feature_values: {vals}"}
    # Validate inside range
    for i, key in enumerate(("lambda", "omega_log", "mu_star")):
        lo, hi = range_summary[key]
        if not (lo <= vals[i] <= hi):
            return {"ok": False,
                    "error": f"{key}={vals[i]} outside range [{lo}, {hi}]"}

    return {
        "ok": True,
        "discriminable": True,
        "feature_values": vals,
        "prediction_A": resp.get("prediction_A"),
        "prediction_B": resp.get("prediction_B"),
        "separation": resp.get("separation"),
        "rationale": resp.get("rationale", ""),
    }
