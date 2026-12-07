#!/usr/bin/env python3
"""
numerology_audit.py - a reusable negative-control benchmark for claims that a
physical constant has a "special" closed-form representation.

Pipeline
  1. reference():   reconcile measurements, set a defensible tolerance
  2. continued_fraction(): rational ladder vs Dirichlet benchmark
  3. build():       meet-in-the-middle enumeration of an integer-coefficient
                    grammar over mathematical constants (exhaustive, not sampled)
  4. null_run():    same grammar, N random targets -> empirical null distribution
  5. percentile():  where does the real constant sit in that null?
  6. mdl():         two-part description length; compression or expansion?
  7. prediction():  does any surviving expression predict a second observable?

Subcommands
  bench                        time the search
  run CONFIG N SEED OUT.npz    null run over N random targets
  report FILES...              percentiles + MDL + verdict
Requires numpy, mpmath.
"""
import sys, json, time
import numpy as np, mpmath as mp

mp.mp.dps = 40

# ---------------------------------------------------------------- grammars
BASIS_SETS = {
 "A": ([1.0, np.pi, np.pi**2, np.pi**3, np.pi**4, np.e, np.e**2, np.sqrt(2),
        np.sqrt(3), np.sqrt(5), (1+5**0.5)/2, np.log(2), np.log(10), np.pi*np.e],
       ["1","pi","pi^2","pi^3","pi^4","e","e^2","sqrt2","sqrt3","sqrt5","phi","ln2","ln10","pi*e"]),
 "B": ([1.0, np.pi, np.pi**2, np.pi**3, np.e, np.e**2, np.sqrt(2), np.sqrt(7),
        np.sqrt(3), (1+5**0.5)/2, np.log(2), np.log(3), 1.2020569031595943, np.e**np.pi],
       ["1","pi","pi^2","pi^3","e","e^2","sqrt2","sqrt7","sqrt3","phi","ln2","ln3","zeta3","e^pi"]),
 "C": ([1.0, np.pi, np.pi**2, np.pi**3, np.e, np.sqrt(2), np.sqrt(3),
        (1+5**0.5)/2, np.log(2), np.pi*np.e],
       ["1","pi","pi^2","pi^3","e","sqrt2","sqrt3","phi","ln2","pi*e"]),
}
CONFIGS = {"A": ("A", 3, 14), "A_b2": ("A", 2, 14), "B": ("B", 3, 14), "C": ("C", 4, 10)}

def build(cfg):
    bs, cmax, nterms = cfg
    bases, nm = BASIS_SETS[bs]
    bases = bases[:nterms]; nm = nm[:nterms]
    m = 2*cmax+1; h = nterms//2
    def half(sub):
        idx = np.arange(m**len(sub), dtype=np.int64)
        v = np.zeros(m**len(sub))
        for j, b in enumerate(sub):
            v += ((idx // m**j) % m - cmax)*b
        return v, idx
    A, ia = half(bases[:h]); B, ib = half(bases[h:])
    order = np.argsort(B)
    return dict(A=A, Bs=B[order], order=order, ia=ia, ib=ib, m=m, h=h,
                nterms=nterms, cmax=cmax, bases=bases, names=nm, size=m**nterms)

def best_errors(targets, S):
    """min over all grammar expressions of |expr - t|, exactly (nearest neighbour)."""
    A, Bs = S["A"], S["Bs"]
    out = np.empty(len(targets))
    for i, t in enumerate(targets):
        pos = np.searchsorted(Bs, t - A)
        pos = np.clip(pos, 1, Bs.size-1)
        d = np.minimum(np.abs(A + Bs[pos] - t), np.abs(A + Bs[pos-1] - t))
        out[i] = d.min()
    return out

def best_expression(t, S):
    A, Bs = S["A"], S["Bs"]; m, h = S["m"], S["h"]
    pos = np.searchsorted(Bs, t - A); pos = np.clip(pos, 1, Bs.size-1)
    cand = np.stack([np.abs(A + Bs[pos] - t), np.abs(A + Bs[pos-1] - t)])
    which = np.unravel_index(np.argmin(cand), cand.shape)
    i = which[1]; b_idx = pos[i] if which[0] == 0 else pos[i]-1
    b_orig = S["order"][b_idx]
    def dec(index, off, n):
        return [((index // m**j) % m - S["cmax"], S["names"][off+j]) for j in range(n)]
    terms = dec(int(S["ia"][i]), 0, h) + dec(int(S["ib"][b_orig]), h, S["nterms"]-h)
    val = sum(c*b for (c, _), b in zip(terms, S["bases"]))
    return float(cand.min()), terms, val

# ---------------------------------------------------------------- 1 reference
REFS = [("CODATA 2022", '137.035999177', '0.000000021'),
        ("CODATA 2018", '137.035999084', '0.000000021'),
        ("Berkeley Rb 2020", '137.035999206', '0.000000011'),
        ("electron g-2 2023", '137.035999166', '0.000000015')]
ALPHA = mp.mpf('137.035999177')

def reference():
    vals = [(mp.mpf(v), mp.mpf(s)) for _, v, s in REFS]
    w = sum(v/s**2 for v, s in vals)/sum(1/s**2 for _, s in vals)
    chi2 = sum(((v-w)/s)**2 for v, s in vals)
    spread = max(v for v, _ in vals) - min(v for v, _ in vals)
    return dict(mean=float(w), chi2=float(chi2), dof=len(vals)-1,
                spread=float(spread), tol=float(spread))   # tolerance = full spread

# ---------------------------------------------------------------- 2 rationals
def continued_fraction(x, n=9):
    from fractions import Fraction
    fr = Fraction(x).limit_denominator(10**12)
    h1, h2, k1, k2 = 1, 0, 0, 1; v = fr; rows = []
    for _ in range(n):
        a = v.numerator // v.denominator
        h2, h1 = h1, a*h1 + h2; k2, k1 = k1, a*k1 + k2
        if k1 > 1:
            rows.append(dict(a=int(a), p=int(h1), q=int(k1), val=float(Fraction(h1, k1)),
                             err=abs(float(Fraction(h1, k1))-float(ALPHA)),
                             markov=k1*k1*abs(float(Fraction(h1, k1))-float(ALPHA))))
        v = 1/(v - a)
    return rows

# ---------------------------------------------------------------- 6 MDL
def mdl(cfg, tol):
    import math
    bs, cmax, nterms = cfg
    bases, nm = BASIS_SETS[bs]
    L_model = nterms*math.log2(2*cmax+1) + math.log2(math.comb(len(bases), nterms) or 1)
    L_target = np.log2(1000.0/tol)          # prior range 1/alpha in (1,1000)
    return dict(L_model=float(L_model), L_target=float(L_target),
                compression=float(L_target-L_model))

def data_path(name):
    """resolve a data file whether the package layout (data/) or flat layout is used"""
    import os
    for cand in (name, os.path.join('nulls', name), os.path.join('data', name)):
        if os.path.exists(cand):
            return cand
    return name

def grammar_range(S):
    """the interval the grammar can reach - the target MUST lie inside it"""
    c = S["cmax"]; pos = sum(c*b for b in S["bases"] if b > 0)
    neg = sum(c*b for b in S["bases"] if b < 0)
    return (neg, pos)

# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if cmd == "bench":
        S = build(CONFIGS["A"])
        t = np.random.default_rng(0).uniform(100, 200, 20)
        t0 = time.time(); best_errors(t, S); dt = (time.time()-t0)/len(t)
        print(f"space={S['size']:,}  per-target={dt*1000:.1f} ms  -> 10,000 targets = {dt*10000:.0f} s")
        e, terms, val = best_expression(float(ALPHA), S)
        print(f"alpha: err={e:.3e}  expr={' '.join(f'{c:+d}*{n}' for c,n in terms)}")
    elif cmd == "run":
        cfg_name, n, seed, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        S = build(CONFIGS[cfg_name])
        tg = np.random.default_rng(seed).uniform(100, 200, n)
        t0 = time.time(); err = best_errors(tg, S)
        a_err, terms, val = best_expression(float(ALPHA), S)
        np.savez(out, targets=tg, err=err, alpha_err=a_err, space=S["size"],
                 nterms=S["nterms"], cmax=S["cmax"], cfg=cfg_name,
                 terms=json.dumps([(c, n) for c, n in terms]))
        print(f"{cfg_name}: n={n} space={S['size']:,} alpha_err={a_err:.3e} "
              f"median_random={np.median(err):.3e} wall={time.time()-t0:.0f}s")
