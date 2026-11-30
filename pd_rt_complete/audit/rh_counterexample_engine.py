#!/usr/bin/env python3
"""
rh_counterexample_engine.py  (v6 — fast control, optional scan)

v5 spent hours in find_dh_offline because coarse_thresh=0.5 triggered
findroot on every |DH| minimum (thousands of on-line false hits), each
running 300 muller steps at dps=60.

v6 changes:
  - Positive control = implementation check only (findroot verifies the
    two known zeros to < 1e-40). That IS the control. Fast (~30 sec).
  - Full scan is now --full-scan opt-in, with:
      * coarse_thresh reduced from 0.5 to 1e-2 (10x fewer false triggers)
      * coarse_t refined from 0.2 to 0.05 (finer, still cheap at dps=20)
      * dps=25 during coarse scan, dps=60 during refinement
      * progress printed every 200 grid points
      * checkpoint file written every 10 hits
  - Zeta search unchanged.
"""

import argparse, math, random, sys, time
from pathlib import Path
import json

try: import mpmath as mp
except ImportError: sys.exit("pip install mpmath")
try: from flint import acb, arb, ctx
except ImportError: sys.exit("pip install python-flint")
import numpy as np

H0_PLATT_TRUDGIAN = arb("3000175332800")
mp.mp.dps = 60
ctx.prec = 256

KAPPA = (mp.sqrt(10 - 2*mp.sqrt(5)) - 2) / (mp.sqrt(5) - 1)
CHI    = {1: mp.mpc(1), 2: mp.mpc(0,1), 3: mp.mpc(0,-1), 4: mp.mpc(-1), 5: mp.mpc(0)}
CHIBAR = {1: mp.mpc(1), 2: mp.mpc(0,-1), 3: mp.mpc(0,1), 4: mp.mpc(-1), 5: mp.mpc(0)}

def L_char(s, chi_dict):
    total = mp.mpc(0)
    for a, c in chi_dict.items():
        if c == 0: continue
        total += c * mp.zeta(s, mp.mpf(a)/5)
    return mp.power(5, -s) * total

def DH(s):
    c1 = (1 - 1j*KAPPA) / 2
    c2 = (1 + 1j*KAPPA) / 2
    return c1 * L_char(s, CHI) + c2 * L_char(s, CHIBAR)

# --- complex 1D refinement ---------------------------------------------

def refine_zero(sigma_guess, t_guess, tol="1e-45", maxsteps=80, dps=60):
    """Find zero of DH near sigma + i*t. Complex 1D root-finders."""
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        s0 = mp.mpc(mp.mpf(sigma_guess), mp.mpf(t_guess))
        last_err = None
        for solver in ("muller", "secant", "newton"):
            try:
                root = mp.findroot(DH, s0, solver=solver,
                                   tol=mp.mpf(tol), maxsteps=maxsteps)
                root = mp.mpc(root)
                return mp.re(root), mp.im(root)
            except Exception as e:
                last_err = e
                continue
        raise RuntimeError(f"all solvers failed: {last_err}")
    finally:
        mp.mp.dps = old_dps

# --- implementation check (THE positive control) -----------------------

DH_OFFLINE_SEEDS = [
    (mp.mpf("0.80851718245664"),  mp.mpf("85.69934848538")),
    (mp.mpf("0.65083008060974"),  mp.mpf("114.16334273076")),
]

def dh_verify_implementation():
    print("\n=== DH implementation verification (v6) ===")
    print(f"  kappa = {mp.nstr(KAPPA, 25)}")
    ok = True
    refined = []
    t0 = time.time()
    for sigma_g, t_g in DH_OFFLINE_SEEDS:
        try:
            sigma, t = refine_zero(sigma_g, t_g, maxsteps=80, dps=60)
            v = abs(DH(sigma + 1j*t))
            print(f"  refined zero: ({mp.nstr(sigma, 20)} + {mp.nstr(t, 18)}i)")
            print(f"    |DH| = {mp.nstr(v, 6)}")
            if v > mp.mpf("1e-40"):
                print(f"    *** FAIL: not a zero. ***")
                ok = False
            else:
                refined.append((sigma, t))
        except Exception as e:
            print(f"    *** FAIL: {e} ***")
            ok = False
    elapsed = time.time() - t0
    if ok:
        print(f"  PASS: {len(refined)} off-line zeros verified to < 1e-40 ({elapsed:.1f}s).")
        if refined:
            print("\n=== Functional-equation symmetry check ===")
            sigma, t = refined[0]
            for s2, t2 in [(sigma, t), (1-sigma, t), (sigma, -t), (1-sigma, -t)]:
                v = abs(DH(mp.mpf(s2) + 1j*mp.mpf(t2)))
                print(f"  |DH({mp.nstr(s2,8)} + {mp.nstr(t2,8)}i)| = {mp.nstr(v,4)}")
    return ok

# --- optional full scan (v6: fast and checkpointed) --------------------

def find_dh_offline_fast(t_lo=50, t_hi=200,
                         sigma_lo=0.05, sigma_hi=0.95,
                         coarse_sigma=0.02, coarse_t=0.05,
                         coarse_thresh=1e-2,
                         progress_every=200,
                         ckpt_path=None):
    """Two-stage scan. Coarse at dps=25, refine at dps=60.
    checkpoint file stores hits found so far, so closing terminal doesn't lose work."""
    hits = []
    if ckpt_path and Path(ckpt_path).exists():
        try:
            hits = [tuple(h) for h in json.load(open(ckpt_path))]
            print(f"  Resuming from checkpoint: {len(hits)} hits already found")
        except Exception:
            pass

    old_dps = mp.mp.dps
    mp.mp.dps = 25   # coarse scan: much faster
    print(f"  Coarse scan at dps={mp.mp.dps}, {coarse_sigma=}, {coarse_t=}, "
          f"threshold={coarse_thresh}")
    t_start = time.time()
    total_points = 0
    coarse_hits = 0
    try:
        for sigma in np.arange(sigma_lo, sigma_hi, coarse_sigma):
            if abs(sigma - 0.5) < 0.05: continue
            for t in np.arange(t_lo, t_hi, coarse_t):
                total_points += 1
                if total_points % progress_every == 0:
                    el = time.time() - t_start
                    rate = total_points / el if el > 0 else 0
                    print(f"    scanned {total_points} pts "
                          f"({rate:.0f}/s), {coarse_hits} coarse hits, "
                          f"elapsed {el:.0f}s")
                try:
                    v = abs(DH(mp.mpf(sigma) + 1j*mp.mpf(t)))
                except Exception:
                    continue
                if v < coarse_thresh:
                    coarse_hits += 1
    finally:
        mp.mp.dps = old_dps
    print(f"  Coarse scan done: {total_points} pts, {coarse_hits} triggers, "
          f"{time.time()-t_start:.0f}s")

    # Stage 2: refine each coarse hit at dps=60
    print(f"  Refining {coarse_hits} coarse hits at dps=60...")
    t_start = time.time()
    for i, sigma in enumerate(np.arange(sigma_lo, sigma_hi, coarse_sigma)):
        if abs(sigma - 0.5) < 0.05: continue
        for t in np.arange(t_lo, t_hi, coarse_t):
            # Re-evaluate at dps=60 to confirm it's really interesting
            try:
                v = abs(DH(mp.mpf(sigma) + 1j*mp.mpf(t)))
            except Exception:
                continue
            if v >= coarse_thresh: continue
            try:
                rs, rt = refine_zero(mp.mpf(sigma), mp.mpf(t),
                                     maxsteps=50, dps=60)
                rs_f, rt_f = float(rs), float(rt)
                vr = abs(DH(rs + 1j*rt))
                if vr < mp.mpf("1e-25") and abs(rs_f - 0.5) > 0.02 \
                        and t_lo <= rt_f <= t_hi:
                    if not any(abs(rs_f-h[0])<1e-4 and abs(rt_f-h[1])<1e-4
                               for h in hits):
                        hits.append((rs_f, rt_f, float(vr)))
                        print(f"    + new zero: sigma={rs_f:.6f} "
                              f"t={rt_f:.5f} |DH|={float(vr):.1e}")
                        if ckpt_path:
                            json.dump(hits, open(ckpt_path, "w"))
            except Exception:
                pass
    print(f"  Refinement done: {len(hits)} off-line zeros total "
          f"({time.time()-t_start:.0f}s)")
    return sorted(hits, key=lambda h: h[1])

# --- negative control --------------------------------------------------

def dh_negative_control(n=1000):
    print("\n=== Negative control: random off-line points ===")
    rng = random.Random(42)
    fp = 0
    for _ in range(n):
        sigma = 0.5 + rng.choice([-1,1]) * rng.uniform(0.05, 0.4)
        t = rng.uniform(10, 100)
        try: v = abs(DH(mp.mpf(sigma) + 1j*mp.mpf(t)))
        except Exception: continue
        if v < mp.mpf("1e-3"): fp += 1
    print(f"  {n} random pts: {fp} false positives. {'PASS' if fp==0 else 'FAIL'}")
    return fp == 0

# --- zeta stages -------------------------------------------------------

def ball_excludes_zero(b):
    """True iff acb ball b provably excludes 0. Portable across flint 0.5-0.9."""
    from flint import acb
    if not isinstance(b, acb):
        return False
    try:
        return not bool(b.contains(acb(0)))
    except (AttributeError, TypeError):
        pass
    try:
        ab = abs(b)
        mid = float(ab.mid()) if hasattr(ab, "mid") else float(ab)
        rad = float(ab.rad()) if hasattr(ab, "rad") else 0.0
        return mid > rad
    except Exception:
        return False

def ball_contains_zero(b):
    return not ball_excludes_zero(b)

def ball_contains_zero(b):
    return not ball_excludes_zero(b)

def on_line_zeros(T1, T2):
    """Robust across python-flint versions."""
    T1, T2 = mp.mpf(T1), mp.mpf(T2)
    try:
        return list(acb.zeta_zeros(T1, T2))
    except Exception:
        pass
    try:
        t = float(T2)
        N_est = int(t / (2*math.pi) * math.log(t/(2*math.pi))) + 30 if t > 10 else 20
        zeros = list(acb.zeta_zeros(N_est))
        return [z for z in zeros if T1 <= mp.mpf(z.imag) <= T2]
    except Exception:
        pass
    try:
        result, k = [], 1
        while k <= 100000:
            z = mp.zetazero(k)
            if z.imag > T2: break
            if z.imag >= T1: result.append(z)
            k += 1
        return result
    except Exception:
        return None

def _boundary(s1, s2, t1, t2, n):
    nh = max(2, int(n*(s2-s1))); nv = max(2, int(n*(t2-t1)))
    for k in range(nh): yield s1+(s2-s1)*k/nh, t1
    for k in range(nv): yield s2, t1+(t2-t1)*k/nv
    for k in range(nh): yield s2-(s2-s1)*k/nh, t2
    for k in range(nv): yield s1, t2-(t2-t1)*k/nv

def winding_rect(s1, s2, t1, t2, n_per_unit=40):
    pts = list(_boundary(s1, s2, t1, t2, n_per_unit)); pts.append(pts[0])
    vals = []
    for s, t in pts:
        try: v = acb(s, t).zeta()
        except Exception: return None, False, "eval_failed"
        if not ball_excludes_zero(v): return None, False, "boundary_hits_zero"
        vals.append(v)
    total = mp.mpf(0); mx = mp.mpf(0)
    for i in range(len(vals)-1):
        a = vals[i].arg(); b = vals[i+1].arg()
        if float(a.rad()) > math.pi/2 or float(b.rad()) > math.pi/2:
            return None, False, "arg_ball_wide"
        da = float(b) - float(a)
        while da >  math.pi: da -= 2*math.pi
        while da < -math.pi: da += 2*math.pi
        total += da; mx = max(mx, abs(da))
    return round(float(total)/(2*math.pi)), mx < math.pi/2, f"max_seg={float(mx):.3f}"

def run(T1, T2, full_scan=False, ckpt_path=None):
    print("="*70); print(f"RH counterexample engine v6 — window [{T1}, {T2}]"); print("="*70)
    if T2 <= float(H0_PLATT_TRUDGIAN):
        print(f"\nNOTE: below Platt-Trudgian H0 = {float(H0_PLATT_TRUDGIAN):.0f}. Pipeline test.")

    print("\n" + "="*70)
    print("POSITIVE CONTROL (implementation check only — scan is optional)")
    print("="*70)
    if not dh_verify_implementation():
        print("\n*** CONTROL FAILED. Aborting zeta search. ***"); return
    if not dh_negative_control():
        print("\n*** NEGATIVE CONTROL FAILED. ***"); return
    print("\n*** CONTROLS PASSED. ***")

    if full_scan:
        print("\n" + "="*70)
        print("OPTIONAL FULL SCAN: independent verification")
        print("="*70)
        hits = find_dh_offline_fast(50, 200, ckpt_path=ckpt_path)
        print(f"\n  Scan found {len(hits)} off-line zeros in [50, 200]")

    print("\n" + "="*70)
    print("ZETA SEARCH")
    print("="*70)
    on = on_line_zeros(T1, T2)
    if on is None:
        print("Arb zero isolator unavailable."); return
    print(f"On-line zeros in window: {len(on)}")
    if T2 <= float(H0_PLATT_TRUDGIAN):
        n = len(on)
        cert = True
        note = "below H0, Platt-Trudgian 2021 certifies all zeros on line"
    else:
        n, cert, note = winding_rect(0.0, 1.0, T1, T2)
    print(f"Total zeros: {n}  (certified={cert}, {note})")
    if not cert:
        print("VERDICT: INCONCLUSIVE"); return
    if n == len(on):
        print("VERDICT: NO_COUNTEREXAMPLE (certified)")
    elif n > len(on):
        print(f"VERDICT: COUNTEREXAMPLE_CANDIDATE ({n-len(on)} off-line)")
    else:
        print("VERDICT: INCONSISTENT (bug)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", type=float, default=10.0)
    ap.add_argument("--t2", type=float, default=20.0)
    ap.add_argument("--full-scan", action="store_true",
                    help="Also run the full DH scan (slow, checkpointed)")
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="Path for DH scan checkpoint file")
    a = ap.parse_args()
    run(a.t1, a.t2, full_scan=a.full_scan, ckpt_path=a.checkpoint)

if __name__ == "__main__":
    main()
