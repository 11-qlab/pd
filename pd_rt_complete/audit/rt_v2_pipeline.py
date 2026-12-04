"""
End-to-end v2 pipeline on hydride Tc data.

Steps:
  1. Load experimental.csv
  2. Build grammar env {lambda, omega_log, mu_star}
  3. Compute AD baseline
  4. Search for candidates that improve on AD
  5. Run through all three Fermi gates (held-out, residual, canonical)
  6. Report honestly
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import csv
import numpy as np
from purediscover_rt.rt_grammar_v2 import (
    var, const, add, sub, mul, div, power, log, exp, sqrt,
    evaluate, rmse
)
from purediscover_rt.rt_candidate_gen_v2 import generate
from purediscover_rt.rt_states_v2 import (
    Candidate, Stage, gate_held_out, gate_residual
)
from purediscover_rt.rt_bypass_detector import (
    confounder_test, overfit_test, subgroup_test
)

# --- load data ------------------------------------------------------------
# Resolve experimental.csv path across possible cwd locations
from pathlib import Path as _P
_candidates = [
    _P("audit/experimental.csv"),
    _P("../audit/experimental.csv"),
    _P("../../audit/experimental.csv"),
]
_csv_path = next((p for p in _candidates if p.exists()), None)
if _csv_path is None:
    raise FileNotFoundError(
        f"experimental.csv not found. Searched: {[str(p) for p in _candidates]}"
    )
print(f"Loading from: {_csv_path.resolve()}")

rows = []
for r in csv.DictReader(open(_csv_path)):
    if r["source"] in ("seed:1890260", "seed:PhysRevB_102_144524_2020"):
        continue
    try:
        lam = float(r["lambda"]); wl = float(r["omega_log"])
        mu = float(r["mu_star"]); tc = float(r["Tc_K"])
    except ValueError:
        continue
    if lam <= 0 or wl <= 0 or tc <= 0: continue
    rows.append((lam, wl, mu, tc, r["source"]))

lam = np.array([r[0] for r in rows])
wl  = np.array([r[1] for r in rows])
mu  = np.array([r[2] for r in rows])
tc  = np.array([r[3] for r in rows])
src = [r[4] for r in rows]
n = len(rows)
print(f"Loaded {n} rows")

# --- AD baseline ---------------------------------------------------------
def ad_curve(lam, wl, mu):
    d = lam - mu*(1 + 0.62*lam)
    return np.where(d > 0, (wl/1.2) * np.exp(-1.04*(1+lam)/d), 0.0)

base_pred = ad_curve(lam, wl, mu)
base_rmse = float(np.sqrt(np.mean((tc - base_pred)**2)))
print(f"AD baseline RMSE: {base_rmse:.2f} K")

# --- train/test split -----------------------------------------------------
np.random.seed(42)
idx = np.random.permutation(n)
train_idx, test_idx = idx[:int(0.7*n)], idx[int(0.7*n):]
train = {'lam': lam[train_idx], 'wl': wl[train_idx], 'mu': mu[train_idx]}
test  = {'lam': lam[test_idx],  'wl': wl[test_idx],  'mu': mu[test_idx]}
y_train = tc[train_idx]; y_test = tc[test_idx]

# --- search: does the grammar find an improvement over AD? ---------------
# Target: ratio Tc / Tc_AD. Search for a simple expression.
ratio_train = y_train / (ad_curve(lam[train_idx], wl[train_idx], mu[train_idx]) + 1e-10) - 1.0
ratio_test  = y_test  / (ad_curve(lam[test_idx],  wl[test_idx],  mu[test_idx])  + 1e-10) - 1.0
# Use only finite
finite_train = np.isfinite(ratio_train) & (np.abs(ratio_train) < 10)
train_clean = {k: v[finite_train] for k, v in train.items()}
rt_train = ratio_train[finite_train]

print(f"\nSearching for ratio correction on {len(rt_train)} training points...")
candidates = generate(train_clean, rt_train, max_size=6, beam_width=50, verbose=False)

print(f"\nTop 5 candidates (by train score):")
for e, s in candidates[:5]:
    print(f"  score={s:.4f}  expr={e}")

# --- gate each candidate through Fermi tests -----------------------------
print("\n" + "="*70)
print("GATES")
print("="*70)

def baseline_rmse_ratio(env, y):
    """Structured baseline: linear regression on (lam, log(wl)).
    Candidate must beat this, not just 'predict 0'."""
    lam_v = env.get("lam", env.get("lambda", None))
    wl_v  = env.get("wl",  env.get("omega_log", None))
    if lam_v is None or wl_v is None:
        return float(np.sqrt(np.mean(y**2)))
    X = np.column_stack([lam_v, np.log(np.abs(wl_v) + 1e-10), np.ones_like(lam_v)])
    try:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        return float(np.sqrt(np.mean((pred - y)**2)))
    except Exception:
        return float(np.sqrt(np.mean(y**2)))

def canonical_test(expr):
    """Canonical: Pb, Nb, Sn, Al with their per-material mu*"""
    canon = [
        ("Al", 0.43, 200,  1.18, 0.10),
        ("Sn", 0.72, 150,  3.72, 0.11),
        ("Nb", 1.00, 240,  9.26, 0.13),
        ("Pb", 1.55,  60,  7.20, 0.12),
    ]
    passes = 0
    details = []
    for name, lam_c, wl_c, tc_c, mu_c in canon:
        env_c = {'lam': np.array([lam_c]), 'wl': np.array([wl_c]), 'mu': np.array([mu_c])}
        try:
            ratio_pred = evaluate(expr, env_c)[0]
        except Exception:
            details.append((name, "eval_fail"))
            continue
        if not np.isfinite(ratio_pred) or ratio_pred <= 0:
            details.append((name, "invalid"))
            continue
        tc_pred = ad_curve(lam_c, wl_c, mu_c) * (1.0 + ratio_pred)
        err = abs(tc_pred - tc_c) / tc_c
        details.append((name, f"err={err*100:.1f}%"))
        if err < 0.30:
            passes += 1
    return passes >= 3, details

results = []
passed_ho = 0
for k, (expr, train_score) in enumerate(candidates[:5]):
    # reject trivial 'predict 0' candidates
    try:
        train_pred = evaluate(expr, train_clean)
        mean_abs = float(np.mean(np.abs(train_pred[np.isfinite(train_pred)])))
    except Exception:
        mean_abs = 0.0
    if mean_abs < 0.01:
        print(f"\n--- Candidate {k+1}: {expr} ---")
        print(f"  SKIP: prediction mean |value| = {mean_abs:.5f} (essentially zero, not a correction)")
        continue
    print(f"\n--- Candidate {k+1}: {expr} ---")
    c = Candidate(f"cand_{k+1}", expr)

    # Gate 1: held-out
    try:
        passed_ho, ho_ratio = gate_held_out(
            expr, train_clean, rt_train,
            {k: v for k, v in test.items()}, ratio_test,
            baseline_rmse_ratio, delta=0.50
        )
    except Exception as e:
        passed_ho, ho_ratio = False, float('inf')
        print(f"  held-out error: {e}")
    print(f"  Held-out: {'PASS' if passed_ho else 'FAIL'} (ratio={ho_ratio:.4f})")
    c.record('held_out', ho_ratio, passed_ho)

    # Gate 2: residual
    try:
        passed_res, corrs = gate_residual(expr, test, ratio_test)
    except Exception as e:
        passed_res, corrs = False, {}
        print(f"  residual error: {e}")
    print(f"  Residual: {'PASS' if passed_res else 'FAIL'} (max |corr|={max((abs(v) for v in corrs.values()), default=0):.3f})")
    c.record('residual', corrs, passed_res)

    # Gate 3: canonical
    try:
        passed_can, details = canonical_test(expr)
    except Exception as e:
        passed_can, details = False, []
        print(f"  canonical error: {e}")
    print(f"  Canonical: {'PASS' if passed_can else 'FAIL'} ({details})")
    c.record('canonical', details, passed_can)

    # Bonus: confounder
    conf_ok, conf_corrs = confounder_test(None, {'lam': lam, 'wl': wl}, tc)
    print(f"  Confounder (lam vs wl): {'OK' if conf_ok else 'WARNING'} ({conf_corrs})")

    results.append({
        'expr': expr,
        'ho': passed_ho,
        'res': passed_res,
        'can': passed_can,
        'all': passed_ho and passed_res and passed_can,
    })

# --- honest summary ------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
n_pass_all = sum(1 for r in results if r['all'])
n_pass_ho  = sum(1 for r in results if r['ho'])
n_pass_res = sum(1 for r in results if r['res'])
n_pass_can = sum(1 for r in results if r['can'])
print(f"  Candidates tested: {len(results)}")
print(f"  Pass held-out:     {n_pass_ho}/{len(results)}")
print(f"  Pass residual:     {n_pass_res}/{len(results)}")
print(f"  Pass canonical:    {n_pass_can}/{len(results)}")
print(f"  Pass ALL gates:    {n_pass_all}/{len(results)}")

if n_pass_all > 0:
    print(f"\n  *** {n_pass_all} candidate(s) passed all gates ***")
    print(f"  Next step: publish the candidate and ask for independent replication.")
    for r in results:
        if r['all']:
            print(f"    {r['expr']}")
else:
    print(f"\n  No candidate passed all gates.")
    print(f"  This is the honest outcome: the grammar searched the space,")
    print(f"  every candidate that fit training data failed held-out,")
    print(f"  residual, or canonical validation.")
    print(f"  The framework correctly reports NO NEW PHYSICS.")
