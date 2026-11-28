"""Meta-tuner: adjust method p0/bounds from historical failure logs.

Rules:
  - If a method fails more than 50% of the time across datasets, widen its
    bounds by 2x on the parameter that most often hits a bound.
  - If a method loses to its neighbor (mc3 vs mc4) by >2x consistently,
    leave it alone — it is a benchmark, not a candidate.
  - If a method wins but residuals are systematic, do NOT change p0 —
    the fit is finding the same optimum. The problem is form, not init.
"""
import json
from pathlib import Path
from purediscover.quantum_scientist.methods import METHODS


def _widen(bounds, factor=2.0, params_to_widen=None):
    lo, hi = bounds
    new_lo = list(lo); new_hi = list(hi)
    for i in range(len(lo)):
        if params_to_widen is None or i in params_to_widen:
            mid = (lo[i] + hi[i]) / 2
            span = (hi[i] - lo[i]) * factor / 2
            new_lo[i] = mid - span
            new_hi[i] = mid + span
    return tuple(new_lo), tuple(new_hi)


def tune_from_history(state_path="scientist_state.json",
                      meta_path="meta_tuning.json"):
    if not Path(state_path).exists():
        print("no state")
        return {}
    state = json.loads(Path(state_path).read_text())
    total = len([r for r in state.values() if isinstance(r, dict) and "verdict" in r])
    # Count datasets that actually contributed to tuning (excluded types
    # are filtered below; this pre-check sees the raw count).
    tunable_kinds = {"real_measurement", "mixed_real_and_synthetic"}
    tunable = [r for r in state.values()
               if isinstance(r, dict)
               and r.get("kind") in tunable_kinds
               and r.get("verdict") not in
                   ("SKIPPED_NO_METHOD_APPLICABLE", "SKIPPED_LOADER")]
    if len(tunable) < 5:
        print(f"only {len(tunable)} tunable datasets; need 5+ to tune "
              f"(skipping — success rates from {len(tunable)} are not meaningful)")
        tuning_empty = {}
        Path(meta_path).write_text(json.dumps(tuning_empty, indent=2))
        return tuning_empty

    # Datasets whose wins are not physics evidence — do not let them
    # influence tuning.
    NON_TUNABLE_KINDS = {"published_table", "simulator_calibration"}
    fail_counts = {}
    win_counts = {}
    for name, rec in state.items():
        if not isinstance(rec, dict):
            continue
        kind = rec.get("kind")
        if kind in NON_TUNABLE_KINDS:
            continue
        verdict = rec.get("verdict", "")
        if verdict in ("SKIPPED_NO_METHOD_APPLICABLE", "SKIPPED_LOADER"):
            continue
        for mname, entry in rec.get("methods_tried", {}).items():
            if entry.get("ok"):
                win_counts[mname] = win_counts.get(mname, 0) + 1
            else:
                fail_counts[mname] = fail_counts.get(mname, 0) + 1
        w = rec.get("winner") or {}
        if w.get("method"):
            win_counts[w["method"]] = win_counts.get(w["method"], 0) + 1

    print(f"\nMethod success across {total} datasets:")
    tuning = {}
    for mname in METHODS:
        wins = win_counts.get(mname, 0)
        fails = fail_counts.get(mname, 0)
        rate = wins / max(wins + fails, 1)
        print(f"  {mname:15s}  wins={wins}  fails={fails}  success={rate:.0%}")
        if fails > wins and fails >= 2:
            new_lo, new_hi = _widen(METHODS[mname]["bounds"], factor=2.0)
            tuning[mname] = {
                "action": "widen_bounds_2x",
                "old_bounds": METHODS[mname]["bounds"],
                "new_bounds": (new_lo, new_hi),
                "reason": f"success {rate:.0%} across {wins+fails} attempts",
            }
            print(f"    → widen bounds 2x")

    Path(meta_path).write_text(json.dumps(tuning, indent=2, default=str))
    print(f"\nwrote {meta_path}")
    return tuning


if __name__ == "__main__":
    tune_from_history()
