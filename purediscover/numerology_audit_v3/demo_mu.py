"""Reuse the framework on a second constant: m_p/m_e = 1836.15267343.
Design lesson: the grammar's dynamic range must cover the target, so the
coefficient bound is scaled up (a naive +-3 grammar tops out near 511)."""
import numpy as np, mpmath as mp
from numerology_audit import build, best_errors, best_expression
mp.mp.dps = 30
MU = mp.mpf('1836.15267343')
print(f"target: m_p/m_e = {mp.nstr(MU,12)}")
print(f"classic claim: 6*pi^5 = {mp.nstr(6*mp.pi**5,10)} -> relative error {mp.nstr(abs(6*mp.pi**5-MU)/MU,3)}")
print("(1836 matches 6*pi^5 to 4 digits; the measurement needs 10)\n")

CFG = ("A", 40, 6)                     # scaled grammar: 6 terms, coeffs +-40, 2.8e11 space
S = build(CFG)
lo = sum(min(0, c)*b for c, b in [(CFG[1], x) for x in S['bases']])
hi = sum(max(0, c)*b for c, b in [(CFG[1], x) for x in S['bases']])
print(f"grammar range: [{lo:.0f}, {hi:.0f}]  space = {S['size']:,}")
e, terms, val = best_expression(float(MU), S)
print(f"best fit: err = {e:.3e} (relative {e/1836:.2e})")
print("   " + " ".join(f"{c:+d}*{n}" for c, n in terms))
tg = np.random.default_rng(303).uniform(1500, 2200, 600)
err = best_errors(tg, S)
print(f"\nnull run, 600 uniform targets in [1500,2200]: median err = {np.median(err):.3e}")
print(f"  fraction of randoms fitted BETTER than m_p/m_e : {np.mean(err < e):.1%}")
print(f"  fraction of randoms passing 1.9e-5 (the 6*pi^5 error): {np.mean(err < 1.9e-5):.1%}")
print("  => identical verdict: the grammar fits arbitrary numbers to the same depth.")
