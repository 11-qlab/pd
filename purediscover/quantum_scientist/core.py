"""The autonomous scientist. One pass = try every method on every dataset,
pick the winner, escalate when residuals are systematic, record findings,
persist state. Loop until --forever kills it."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from purediscover.quantum_scientist.datasets import DATASETS
from purediscover.quantum_scientist.methods import METHODS, fit_method
from purediscover.quantum_scientist.baselines import compute_baseline
from purediscover.quantum_frontier_ext.residual_anomaly import (
    scan_residuals, classify_residual,
)
from purediscover.quantum_frontier_ext.runner import _holdout_split


def _now():
    return datetime.now(timezone.utc).isoformat()


def _cv_score(method_name, X, y, k=5, seed=42):
    # Adaptive fold count for small datasets
    n_rows = len(y)
    if n_rows < k * 3:
        k_adaptive = max(2, min(k, n_rows // 4))
        if k_adaptive < 2:
            return {"ok": False, "error": f"n={n_rows} too small for any CV"}
        print(f"    [cv] reducing to {k_adaptive}-fold for n={n_rows}")
        k = k_adaptive

    """CV using the method's own p0 and bounds — critical: p0 length must
    match the number of parameters, or curve_fit raises and every fold fails."""
    from scipy.optimize import curve_fit
    if method_name not in METHODS:
        return {"ok": False, "error": f"unknown method {method_name}"}
    m = METHODS[method_name]
    fn = m["fn"]; p0 = m["p0"]; bounds = m["bounds"]
    if len(y) < k * 3:
        return {"ok": False, "error": f"too few rows for {k}-fold: n={len(y)}"}
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    rmses = []
    fold_errors = []
    for te in folds:
        tr = np.concatenate([f for f in folds if not np.array_equal(f, te)])
        Xt, yt = X[tr], y[tr]
        Xe, ye = X[te], y[te]
        try:
            popt, _ = curve_fit(fn, Xt, yt, p0=p0, bounds=bounds,
                                 maxfev=100000, method="trf",
                                 loss="soft_l1", f_scale=20.0)
            pred = fn(Xe, *popt)
            rmses.append(float(np.sqrt(np.mean((pred - ye) ** 2))))
        except Exception as e:
            fold_errors.append(f"{type(e).__name__}: {e}")
            continue
    if not rmses:
        return {"ok": False,
                "error": f"all folds failed: {fold_errors[:2]}"}
    return {"ok": True, "mean": float(np.mean(rmses)),
            "std": float(np.std(rmses)), "n_folds": len(rmses),
            "fold_errors": fold_errors}


class QuantumScientist:
    def __init__(self, state_path="scientist_state.json",
                 log_path="discovery_log.jsonl",
                 datasets=None, methods=None):
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.dataset_names = datasets or list(DATASETS.keys())
        self.method_names = methods or list(METHODS.keys())
        self.state = self._load_state()

    def _load_state(self):
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text())
            except Exception:
                return {}
        return {}

    def _save_state(self):
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str))

    def _log_finding(self, record):
        # Deduplicate: skip if an identical (dataset, method, verdict, params) is already logged
        import json as _json
        key = (
            record.get("dataset"),
            (record.get("winner") or {}).get("method")
                or (record.get("final_finding") or {}).get("method"),
            record.get("verdict"),
        )
        # Read existing entries, build a set of keys
        seen = set()
        if self.log_path.exists():
            try:
                for line in self.log_path.read_text().splitlines():
                    if not line.strip():
                        continue
                    old = _json.loads(line)
                    old_key = (
                        old.get("dataset"),
                        (old.get("winner") or {}).get("method")
                            or (old.get("final_finding") or {}).get("method"),
                        old.get("verdict"),
                    )
                    seen.add(old_key)
            except Exception:
                pass
        if key in seen:
            print(f"  (finding already logged: {key}; skipping)")
            return
        with self.log_path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def _dataset_signature(self, dataset_name):
        """Short hash-like signature: dataset + expected n. If n changes,
        the loader produces different data and previous findings are stale."""
        meta = DATASETS[dataset_name](
        ) if False else {}
        # We do not re-load here. Signature is dataset name + n from last run.
        prev = self.state.get(dataset_name, {}).get("signature")
        return prev

    def _try_dataset(self, dataset_name, max_llm_calls=2):
        llm_calls_this_pass = 0
        """Load, try all methods, pick winner, cross-validate, record."""
        print(f"\n[{dataset_name}] loading...")
        try:
            ds = DATASETS[dataset_name]()
        except Exception as e:
            msg = f"LOAD_FAILED: {type(e).__name__}: {e}"
            print(f"  {msg}")
            record = {
                "dataset": dataset_name, "error": msg, "when": _now(),
            }
            try:
                meta = DATASETS[dataset_name].__wrapped__() if hasattr(DATASETS[dataset_name], "__wrapped__") else None
            except Exception:
                meta = None
            record["verdict"] = "SKIPPED_LOADER"
            self.state[dataset_name] = record
            self._save_state()
            return record

        X, y = ds["X"], ds["y"]
        n = int(len(y))
        print(f"  n={n}  features={ds.get('features')}  target={ds.get('target')}")

        record = {
            "dataset": dataset_name,
            "when": _now(),
            "n": n,
            "kind": ds.get("kind"),
            "regime": ds.get("regime"),
            "benchmark": ds.get("benchmark"),
            "methods_tried": {},
        }

        # Baseline first
        if ds.get("benchmark"):
            base = compute_baseline(ds["benchmark"], ds)
            record["baseline"] = base
            print(f"  baseline {ds['benchmark']}: rmse={base.get('rmse')}")

        # Try every method
        best = None
        # Pre-flight: check dataset columns against method requirements
        dataset_cols = ds.get("columns") or []

        def _feature_check(method_name):
            req = METHODS[method_name].get("features")
            n_params = METHODS[method_name].get("n_params", 0)
            n_cols = len(dataset_cols) if dataset_cols else X.shape[1]
            if req is not None:
                # Named-feature method: only check the names, not the count
                if dataset_cols:
                    missing = [f for f in req if f not in dataset_cols]
                    if missing:
                        return False, f"needs features {req}; dataset has {dataset_cols}"
                return True, None
            # Generic method (features=None): needs n_params-1 columns
            if n_params > 4 and n_cols < n_params - 1:
                return False, f"needs {n_params-1} columns; dataset has {n_cols}"
            return True, None

        for mname in self.method_names:
            ok, reason = _feature_check(mname)
            if not ok:
                record["methods_tried"][mname] = {"ok": False, "error": f"SKIPPED: {reason}"}
                print(f"  {mname:15s} SKIPPED  {reason}")
                continue
            r = fit_method(mname, X, y, min_n=5)
            if not r["ok"]:
                record["methods_tried"][mname] = {"ok": False, "error": r["error"]}
                print(f"  {mname:15s} FAILED  {r['error']}")
                continue

            # Compute CV BEFORE printing — the print reads cv_mean.
            cv_m = _cv_score(mname, X, y, k=5, seed=42)
            cv_mean = cv_m.get("mean") if cv_m.get("ok") else r["rmse"] * 2
            cv_std = cv_m.get("std") if cv_m.get("ok") else None
            cv_ok = cv_m.get("ok", False)

            res = scan_residuals(y, r["pred"], label=f"{dataset_name}/{mname}")
            residual_class = classify_residual(res)

            entry = {
                "ok": True,
                "params": r["params"],
                "rmse": r["rmse"],
                "cv_mean": float(cv_mean),
                "cv_std": float(cv_std) if cv_std is not None else None,
                "cv_ok": cv_ok,
                "residual_class": residual_class,
                "residual_systematic": res.systematic,
                "n_params": METHODS[mname]["n_params"],
            }
            record["methods_tried"][mname] = entry

            cv_str = f"{cv_mean:6.3f}" if cv_ok else "  --  "
            std_str = f"±{cv_std:5.3f}" if cv_std is not None else ""
            print(f"  {mname:15s} rmse={r['rmse']:7.3f}  "
                  f"cv={cv_str}{std_str}  "
                  f"residual={residual_class}")

            # Candidate ranking: clean residual first, then CROSS-VALIDATED
            # error, then fewer parameters.
            score = (0 if res.systematic else 1,
                     1.0 / (cv_mean + 1e-9),
                     -METHODS[mname]["n_params"])
            if best is None or score > best[0]:
                best = (score, mname, r, res)

        if best is None:
            record["winner"] = None
            record["verdict"] = "SKIPPED_NO_METHOD_APPLICABLE"
            record["reason"] = (
                f"all {len(self.method_names)} methods failed "
                f"(n={n}; likely below min_n threshold for every model)"
            )
            print(f"  verdict: SKIPPED_NO_METHOD_APPLICABLE — {record['reason']}")
            self.state[dataset_name] = record
            self._save_state()
            return record

        _, winner_name, winner_r, winner_res = best
        record["winner"] = {
            "method": winner_name,
            "params": winner_r["params"],
            "rmse": winner_r["rmse"],
            "n_params": METHODS[winner_name]["n_params"],
            "residual_class": classify_residual(winner_res),
            "residual_systematic": winner_res.systematic,
        }
        print(f"  → winner: {winner_name}")

        # CV the winner
        cv = _cv_score(winner_name, X, y, k=5, seed=42)
        record["cv"] = cv
        if cv["ok"]:
            _k = cv.get("n_folds", 5)
            print(f"  CV: {cv['mean']:.3f} ± {cv['std']:.3f} K  ({_k}-fold)")

        # Compute improvement over baseline
        base_rmse = record.get("baseline", {}).get("rmse")
        if base_rmse and winner_r["rmse"]:
            imp = base_rmse / winner_r["rmse"]
            record["improvement_over_baseline"] = float(imp)
            print(f"  improvement over {ds['benchmark']}: {imp:.2f}×")

        # Escalation ladder: mc3 → mc5 → mc6
        # If winner is mc3_*, escalate to mc5. If mc5_full and still
        # systematic, escalate to mc6_extended. Terminal at mc6.
        escalate_to = None
        if winner_res.systematic:
            if winner_name.startswith("mc3") or winner_name == "mc4_free_b":
                escalate_to = "mc5_full"
            elif winner_name == "mc5_full":
                escalate_to = "mc6_extended"

        if escalate_to:
            print(f"  ↳ systematic residual — escalating to {escalate_to}")
            r5 = fit_method(escalate_to, X, y, min_n=5)
            if r5["ok"]:
                res5 = scan_residuals(y, r5["pred"], label=f"{dataset_name}/{escalate_to}")
                record["escalation"] = {
                    "method": escalate_to,
                    "params": r5["params"],
                    "rmse": r5["rmse"],
                    "residual_class": classify_residual(res5),
                    "residual_systematic": res5.systematic,
                }
                print(f"  escalated {escalate_to} rmse={r5['rmse']:.3f}  "
                      f"residual={record['escalation']['residual_class']}")
                # If escalation improved > 15%, use escalated as the finding
                if r5["rmse"] < 0.85 * winner_r["rmse"]:
                    record["final_finding"] = record["escalation"]
                    record["final_finding"]["method"] = f"{escalate_to} (escalated)"
                    print(f"  → escalation adopted as final finding")


        # --- LLM grammar proposal (only if systematic residual persists) ---
        # Guard: skip if the winner itself was LLM-generated (avoid infinite recursion)
        # Guard: skip if GROQ_API_KEY missing or budget exhausted (soft fail)
        final_for_llm = record.get("final_finding", record.get("winner", {}))
        is_llm_winner = METHODS.get(final_for_llm.get("method", ""), {}).get("llm_generated")
        if final_for_llm.get("residual_systematic") and not is_llm_winner:
            try:
                from purediscover.quantum_scientist.llm.groq_client import GroqClient
                _has_key = bool(GroqClient._load_key())
            except Exception:
                _has_key = False
            if _has_key and llm_calls_this_pass < max_llm_calls:
                llm_calls_this_pass += 1
                try:
                    from purediscover.quantum_scientist.llm.grammar_proposer import (
                        propose_grammar_extension, test_and_adopt,
                    )
                    winner_method = final_for_llm.get("method")
                    winner_params = final_for_llm.get("params", [])
                    # Reconstruct the prediction for context
                    winner_fn = METHODS[winner_method]["fn"]
                    winner_pred = winner_fn(X, *winner_params)
                    print(f"  ↳ asking GPT-OSS for a new functional form...")
                    proposal = propose_grammar_extension(
                        dataset_name, winner_method, X, y,
                        winner_params, winner_pred,
                        already_tried=tuple(self.method_names),
                    )
                    if proposal.get("ok"):
                        print(f"    proposed: {proposal['suggested_name']}")
                        print(f"    formula:  {proposal.get('description', '')}")
                        print(f"    reason:   {proposal.get('physical_justification', '')}")
                        test = test_and_adopt(proposal, X, y)
                        from purediscover.quantum_scientist.llm.grammar_proposer import physical_check
                        pcheck = physical_check(dataset_name, proposal, test, X)
                        test["physical_check"] = pcheck
                        if pcheck.get("status") == "SIGN_REVERSED":
                            print(f"    ⚠ physical sign reversed: claim={pcheck.get('claim_direction')} actual={pcheck.get('actual_direction')}")
                        record["llm_proposal"] = {
                            "dataset": dataset_name,
                            "when": _now(),
                            "proposal": {
                                "name": proposal["suggested_name"],
                                "description": proposal.get("description", ""),
                                "physical_justification":
                                    proposal.get("physical_justification", ""),
                                "function_body": proposal["function_body"],
                            },
                            "test": test,
                        }
                        if test.get("adopted"):
                            print(f"    ADOPTED: rmse={test['rmse']:.3f} "
                                  f"CV={test['cv_mean']:.3f}±{test['cv_std']:.3f} "
                                  f"residual={test['residual_class']}")
                            if test.get("cv_improvement_pct") is not None:
                                print(f"    CV improvement: {test['cv_improvement_pct']:+.1f}%")
                            # If LLM beats baseline+CV+clean, elevate verdict
                            if (test["residual_class"] == "clean_fit"
                                and test["cv_mean"] < final_for_llm.get("rmse", 1e9) * 1.1
                                and (record.get("improvement_over_baseline", 0) >= 2.0)):
                                record["verdict"] = "FINDING"
                                record["final_finding"] = {
                                    "method": test["name"],
                                    "params": test["params"],
                                    "rmse": test["rmse"],
                                    "cv_mean": test["cv_mean"],
                                    "cv_std": test["cv_std"],
                                    "n_params": len(test["params"]),
                                    "residual_class": test["residual_class"],
                                    "residual_systematic": test["residual_systematic"],
                                    "llm_generated": True,
                                    "physical_justification":
                                        test.get("physical_justification", ""),
                                }
                                print(f"    → ELEVATED to FINDING with LLM-generated formula")
                        else:
                            print(f"    REJECTED: {test.get('error', 'no improvement')}")
                    else:
                        print(f"    proposal failed: {proposal.get('error', '?')}")
                        record["llm_proposal"] = {
                            "dataset": dataset_name, "when": _now(),
                            "proposal": {"error": proposal.get("error", "?")},
                            "test": {"adopted": False, "error": "proposal invalid"},
                        }
                except Exception as e:
                    print(f"    LLM step failed: {type(e).__name__}: {e}")
                    record["llm_proposal"] = {
                        "dataset": dataset_name, "when": _now(),
                        "error": f"{type(e).__name__}: {e}",
                    }
            else:
                print(f"  (GROQ_API_KEY not set — skipping LLM proposal)")

                # Finding criteria
        cv_stable = cv["ok"] and (cv["std"] / max(cv["mean"], 1e-9) < 0.35)
        beats_baseline_2x = (record.get("improvement_over_baseline", 0) >= 2.0)
        final = record.get("final_finding", record["winner"])
        final_clean = final.get("residual_class") == "clean_fit"

        has_benchmark = (
            ds.get("benchmark") is not None
            and record.get("baseline", {}).get("ok", False)
        )
        if not has_benchmark:
            record["verdict"] = (
                "MEASURED_CLEAN" if (cv_stable and final_clean)
                else "MEASURED"
            )
        else:
            raw_verdict = (
                "FINDING" if (cv_stable and beats_baseline_2x and final_clean)
                else "CANDIDATE" if (cv_stable and beats_baseline_2x)
                else "PROMISING" if beats_baseline_2x
                else "NO_IMPROVEMENT"
            )
            warning = ds.get("circular_warning")
            if warning:
                record["verdict"] = "PROMISING"
                record["verdict_downgraded_from"] = raw_verdict
                record["verdict_reason"] = f"circular_warning: {warning}"
                print(f"  ⚠ circular_warning — downgrading {raw_verdict} → PROMISING")
            else:
                record["verdict"] = raw_verdict

        record["is_loggable_finding"] = (
            record["verdict"] in ("FINDING",)
            and not ds.get("circular_warning")
        )

                # Gate 1: minimum dataset size for FINDING
        MIN_N_FOR_FINDING = 30
        if n < MIN_N_FOR_FINDING and record["verdict"] == "FINDING":
            record["verdict_downgraded_from"] = "FINDING"
            record["verdict"] = "UNDERPOWERED"
            record["verdict_reason"] = (
                f"n={n} < {MIN_N_FOR_FINDING}; CV on tiny datasets is unreliable"
            )
            print(f"  WARN n={n} < {MIN_N_FOR_FINDING} - downgrading FINDING -> UNDERPOWERED")

        if (record.get("kind") == "dft_calculation"
                and record.get("benchmark") in ("allen_dynes", "mcmillan")
                and record["verdict"] == "FINDING"):
            record["verdict_downgraded_from"] = "FINDING"
            record["verdict"] = "MEASURED_CIRCULAR"
            record["verdict_reason"] = (
                "DFT Tc values are computed via Migdal-Eliashberg theory; "
                "refitting McMillan-family free parameters to Eliashberg output "
                "is exact by construction. This is a refit, not a discovery."
            )
            print(f"  WARN DFT data + McMillan baseline = circular - downgrading FINDING -> MEASURED_CIRCULAR")

        print(f"  verdict: {record['verdict']}")

        # Recompute loggability — verdict may have been downgraded above
        record["is_loggable_finding"] = (
            record["verdict"] in ("FINDING",)
            and not ds.get("circular_warning")
        )

        self.state[dataset_name] = record
        self._save_state()

        if record.get("is_loggable_finding", False):
            self._log_finding(record)
            print(f"  * logged to discovery_log.jsonl")
        elif record["verdict"] == "CANDIDATE":
            self._log_finding(record)
            print(f"  - logged as CANDIDATE (not a finding)")

        return record

    def _apply_meta_tuning(self):
        """Load meta_tuning.json and update METHODS bounds if present."""
        p = Path("meta_tuning.json")
        if not p.exists():
            return
        try:
            tuning = json.loads(p.read_text())
        except Exception:
            return
        from purediscover.quantum_scientist.methods import METHODS
        for mname, spec in tuning.items():
            if mname in METHODS and "new_bounds" in spec:
                lo, hi = spec["new_bounds"]
                METHODS[mname]["bounds"] = (lo, hi)
                print(f"  [meta] applied widened bounds to {mname}")

    def run_once(self, self_improve=True, max_llm_calls=2):
        self._apply_meta_tuning()
        print(f"\n{'='*60}\n  QUANTUM SCIENTIST  —  pass at {_now()}\n{'='*60}")
        results = {}
        llm_calls_this_pass = 0
        for dname in self.dataset_names:
            try:
                results[dname] = self._try_dataset(dname, max_llm_calls=max_llm_calls)
            except Exception as e:
                print(f"[{dname}] EXCEPTION: {type(e).__name__}: {e}")
                results[dname] = {"error": f"{type(e).__name__}: {e}"}

        if self_improve:
            print(f"\n{'='*60}\n  SELF-IMPROVEMENT LAYER\n{'='*60}")
            # 1. Retro audit — mark stale findings when data changed
            try:
                from purediscover.quantum_scientist.retro import audit
                print("\n[retro] checking for stale findings...")
                audit(state_path=str(self.state_path))
            except Exception as e:
                print(f"  retro failed: {type(e).__name__}: {e}")
            # 2. Lit-check — downgrade findings whose formula is in the literature
            try:
                from purediscover.quantum_scientist.lit_check import audit_all
                print("\n[lit-check] searching local literature...")
                audit_all(state_path=str(self.state_path))
            except Exception as e:
                print(f"  lit-check failed: {type(e).__name__}: {e}")
            # 3. Agenda — propose what to try next
            try:
                from purediscover.quantum_scientist.agenda import generate_agenda
                print("\n[agenda] generating proposals...")
                generate_agenda(state_path=str(self.state_path))
            except Exception as e:
                print(f"  agenda failed: {type(e).__name__}: {e}")
            # 4. Meta-tuner — adjust method bounds from history
            try:
                from purediscover.quantum_scientist.meta import tune_from_history
                print("\n[meta] tuning from history...")
                tune_from_history(state_path=str(self.state_path))
            except Exception as e:
                print(f"  meta failed: {type(e).__name__}: {e}")

        return results

    def _compute_state_signature(self):
        """Hash of what actually changed. Includes:
           - dataset names + n values + feature names
           - winner method + its parameters (first 4 decimal places)
           - verdicts
        If nothing changed, this signature is identical → skip the pass.
        """
        import hashlib
        import json as _json
        snapshot = {}
        for name, rec in self.state.items():
            if not isinstance(rec, dict):
                continue
            w = rec.get("winner") or {}
            params = w.get("params") or []
            snapshot[name] = {
                "n": rec.get("n"),
                "features": rec.get("features"),
                "verdict": rec.get("verdict"),
                "method": w.get("method"),
                "params": [round(float(p), 4) for p in params if isinstance(p, (int, float))],
                "cv_mean": round(float(w.get("cv_mean") or 0), 3),
            }
        payload = _json.dumps(snapshot, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _compute_data_signature(self):
        """Fast check on the source files themselves — catches new CSVs,
        file mtime changes, remote dataset fetch results being stale."""
        import hashlib
        h = hashlib.sha256()
        data_root = self.state_path.parent / "data"
        if not data_root.exists():
            data_root = Path("data")
        for suffix in (".csv", ".json", ".jsonl"):
            for f in data_root.rglob(f"*{suffix}"):
                if f.stat().st_size > 5_000_000:
                    continue
                h.update(f.name.encode())
                h.update(str(int(f.stat().st_mtime)).encode())
        return h.hexdigest()[:16]

    def run_forever(self, interval_s=6 * 3600, backoff=True):
        """Adaptive loop.

        - First pass runs immediately (initial state).
        - Subsequent passes only run if the data signature OR the
          scientific state signature changed since the last pass.
        - Backoff schedule when idle: interval_s, 2x, 4x, 8x, capped at
          4 * interval_s. Resets to interval_s whenever a pass actually
          runs (i.e. when something changed).
        - When a pass produces no change either, interval doubles again.
        """
        last_data_sig = None
        last_state_sig = None
        current_interval = interval_s
        max_interval = interval_s * 4
        first_pass = True
        pass_count = 0
        skip_count = 0

        while True:
            data_sig = self._compute_data_signature()
            state_sig = self._compute_state_signature()

            needs_run = (
                first_pass
                or data_sig != last_data_sig
                or state_sig != last_state_sig
            )

            if needs_run:
                print(f"\n  [scheduler] running pass (data_sig={data_sig} state_sig={state_sig})")
                if not first_pass:
                    reason = []
                    if data_sig != last_data_sig: reason.append("data changed")
                    if state_sig != last_state_sig: reason.append("state changed")
                    print(f"  [scheduler] reason: {', '.join(reason)}")
                try:
                    self.run_once()
                    pass_count += 1
                except Exception as e:
                    print(f"  pass failed: {type(e).__name__}: {e}")
                last_data_sig = self._compute_data_signature()
                last_state_sig = self._compute_state_signature()
                first_pass = False
                current_interval = interval_s  # reset backoff
            else:
                skip_count += 1
                print(f"\n  [scheduler] skipping pass — nothing changed "
                      f"(data_sig={data_sig} state_sig={state_sig})")
                print(f"  [scheduler] runs={pass_count} skips={skip_count} "
                      f"next interval={current_interval}s")
                if backoff:
                    current_interval = min(current_interval * 2, max_interval)

            print(f"  [scheduler] sleeping {current_interval}s...")
            time.sleep(current_interval)

    def report(self):
        print(f"\n{'='*60}\n  SCIENTIST STATE REPORT\n{'='*60}")
        for dname, rec in self.state.items():
            if isinstance(rec, dict) and "verdict" in rec:
                winner = rec.get("winner") or {}
                winner_name = winner.get("method", "—")
                print(f"\n  {dname:20s}  verdict={rec['verdict']:15s}  "
                      f"winner={winner_name}")
                if "cv" in rec and rec["cv"].get("ok"):
                    print(f"    CV={rec['cv']['mean']:.3f} ± {rec['cv']['std']:.3f}")
                if "improvement_over_baseline" in rec:
                    print(f"    improvement={rec['improvement_over_baseline']:.2f}× over "
                          f"{rec.get('benchmark')}")
                if "final_finding" in rec:
                    print(f"    escalated to {rec['final_finding']['method']}: "
                          f"rmse={rec['final_finding']['rmse']:.3f}")
                if "llm_proposal" in rec:
                    lp = rec["llm_proposal"]
                    if "error" in lp:
                        print(f"    LLM: error ({lp['error'][:60]})")
                    else:
                        t = lp.get("test", {})
                        if t.get("adopted"):
                            print(f"    LLM: ADOPTED {t['name']}  "
                                  f"rmse={t['rmse']:.3f}  CV={t['cv_mean']:.3f}  "
                                  f"residual={t['residual_class']}")
                        else:
                            print(f"    LLM: rejected ({t.get('error', 'no improvement')})")
