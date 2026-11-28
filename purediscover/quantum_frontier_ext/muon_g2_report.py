"""Muon g-2: report the numbers. Do not fit — there is no signal."""
import numpy as np
from purediscover.quantum_frontier_ext.loaders import load_muon_g2


def report():
    d = load_muon_g2()
    y = d["y"]; err = d.get("y_err", np.zeros_like(y))
    labels = d.get("labels", [f"row_{i}" for i in range(len(y))])
    mean = float(np.mean(y))
    spread = float(y.max() - y.min())
    rel = spread / mean
    print(f"Muon g-2  n={d['n']}")
    for lbl, val, e in zip(labels, y, err):
        print(f"  {lbl:30s}  a_mu = {val:.10f}  ± {e:.3e}")
    print(f"\n  spread:       {spread:.3e}")
    print(f"  relative:     {rel:.3e}")
    print(f"  world mean:   {mean:.10f}")
    print(f"\n  verdict: the four results agree to {rel:.1e} relative precision.")
    print(f"           This is a precision-measurement series, not a signal to fit.")
    print(f"           Useful as a sanity check for the pipeline, not a frontier.")
    return {
        "n": d["n"],
        "mean": mean,
        "spread": spread,
        "relative_spread": rel,
        "labels": labels,
        "values": y.tolist(),
        "uncertainties": err.tolist(),
        "verdict": "precision-limited series, no SR signal",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(report(), indent=2, default=str))
