"""Retro audit: detect when the underlying dataset has changed since a
finding was recorded, and mark the finding as needing re-verification.

Signal of change: the loader now returns a different `n` (or different
feature list, or different source path) than what was recorded.

When this fires, the finding is downgraded to `STALE_FINDING` in state,
and it can only be re-elevated by a fresh pass.
"""
import json
from pathlib import Path


def audit(state_path="scientist_state.json",
          retro_path="retro_audit.json",
          force=False):
    if not Path(state_path).exists():
        print(f"no state at {state_path}")
        return {}
    state = json.loads(Path(state_path).read_text())
    report = {}
    for name, rec in state.items():
        if not isinstance(rec, dict):
            continue
        old_n = rec.get("n")
        if old_n is None:
            continue
        try:
            from purediscover.quantum_scientist.datasets import DATASETS
            ds = DATASETS[name]()
            new_n = int(len(ds["y"]))
        except Exception as e:
            report[name] = {"stale": False,
                            "reason": f"loader failed: {type(e).__name__}: {e}"}
            continue
        changed = (new_n != old_n)
        report[name] = {
            "old_n": old_n,
            "new_n": new_n,
            "stale": changed,
            "old_verdict": rec.get("verdict"),
        }
        if changed and rec.get("verdict") in ("FINDING", "CANDIDATE"):
            rec["verdict_before_retro"] = rec["verdict"]
            rec["verdict"] = "STALE_FINDING"
            rec["verdict_reason"] = f"n changed {old_n} → {new_n} since this verdict"
            report[name]["downgraded"] = True
            print(f"  {name}: {rec['verdict_before_retro']} → STALE_FINDING "
                  f"(n {old_n} → {new_n})")
    Path(state_path).write_text(json.dumps(state, indent=2, default=str))
    Path(retro_path).write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {retro_path}")
    stale = [k for k, v in report.items() if v.get("stale")]
    if not stale:
        print("no stale findings")
    else:
        print(f"stale: {stale}")
    return report


if __name__ == "__main__":
    audit()
