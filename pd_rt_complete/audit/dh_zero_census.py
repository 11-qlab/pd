#!/usr/bin/env python3
"""
DH zero census: how many on-line zeros before the first off-line zero?

The first off-line DH zero is at t = 85.699348. The first on-line DH zero
is at t = 5.094. What sits between them?

Bonus: do DH's on-line zeros match GUE statistics?
"""
import mpmath as mp
import numpy as np

mp.mp.dps = 40

KAPPA = (mp.sqrt(10 - 2*mp.sqrt(5)) - 2) / (mp.sqrt(5) - 1)
CHI    = {1: mp.mpc(1), 2: mp.mpc(0,1), 3: mp.mpc(0,-1), 4: mp.mpc(-1), 5: mp.mpc(0)}
CHIBAR = {1: mp.mpc(1), 2: mp.mpc(0,-1), 3: mp.mpc(0,1), 4: mp.mpc(-1), 5: mp.mpc(0)}

def L_char(s, chi):
    total = mp.mpc(0)
    for a, c in chi.items():
        if c == 0: continue
        total += c * mp.zeta(s, mp.mpf(a)/5)
    return mp.power(5, -s) * total

def DH(s):
    c1 = (1 - 1j*KAPPA) / 2
    c2 = (1 + 1j*KAPPA) / 2
    return c1 * L_char(s, CHI) + c2 * L_char(s, CHIBAR)

def DH_real(t):
    """DH(1/2+it) is real-valued because c2 = conj(c1) and L_bar = conj(L) on the line."""
    return mp.re(DH(mp.mpc(mp.mpf("0.5"), mp.mpf(t))))

# Sanity: verify DH(1/2+it) really is real
print("Sanity check: |Im(DH(1/2+it))| for t in [1, 5, 10, 50]:")
for t in [1, 5, 10, 50]:
    v = DH(mp.mpc(mp.mpf("0.5"), mp.mpf(t)))
    print(f"  t={t:>3}: Im = {mp.nstr(mp.im(v), 5)}")

print("\nFinding on-line DH zeros in [0.5, 200]...")
t_grid = np.arange(0.5, 200.0, 0.02)
vals = np.array([float(DH_real(t)) for t in t_grid])
signs = np.sign(vals)
changes = np.where(np.diff(signs) != 0)[0]

dh_zeros = []
for i in changes:
    t_lo, t_hi = t_grid[i], t_grid[i+1]
    try:
        v_lo, v_hi = float(DH_real(t_lo)), float(DH_real(t_hi))
        if v_lo * v_hi >= 0:
            continue
        for _ in range(60):
            t_mid = (t_lo + t_hi) / 2
            if float(DH_real(t_lo)) * float(DH_real(t_mid)) < 0:
                t_hi = t_mid
            else:
                t_lo = t_mid
        dh_zeros.append((t_lo + t_hi) / 2)
    except Exception:
        pass

print(f"Found {len(dh_zeros)} on-line DH zeros in [0.5, 200]")
print(f"First 10: {[f'{t:.4f}' for t in dh_zeros[:10]]}")

# The novel number: how many come before the first off-line zero?
FIRST_OFF_LINE = 85.69934848538
n_before = sum(1 for t in dh_zeros if t < FIRST_OFF_LINE)
n_after  = sum(1 for t in dh_zeros if t > FIRST_OFF_LINE)
print(f"\n*** On-line DH zeros before first off-line zero (t=85.699): {n_before} ***")
print(f"    On-line DH zeros after first off-line zero: {n_after}")

# Density comparison
print("\nDensity comparison with ζ in [0, 200]:")
zeta_zeros = []
k = 1
while True:
    z = mp.zetazero(k)
    if z.imag > 200: break
    zeta_zeros.append(float(z.imag))
    k += 1
print(f"  ζ:  {len(zeta_zeros)} zeros in [0, 200]")
print(f"  DH: {len(dh_zeros)} on-line zeros in [0, 200] (plus 2 off-line)")
print(f"  Ratio DH/ζ = {len(dh_zeros)/len(zeta_zeros):.3f}")

# Do DH's on-line zeros match GUE as well as ζ's?
print("\nGap statistics (GUE comparison):")

def stats_from_zeros(ts, label):
    gaps = np.diff(ts)
    # Normalize by mean gap
    norm = gaps / np.mean(gaps)
    # Wigner surmise for GUE: p(s) = (32/pi^2) s^2 exp(-4s^2/pi)
    # CDF check: fraction with gap < various thresholds
    tiny = np.mean(norm < 0.1)
    small = np.mean(norm < 0.3)
    print(f"  {label:10s}: n={len(gaps):3d}, mean_gap={np.mean(gaps):.3f}, "
          f"stdev_norm={np.std(norm):.3f}, "
          f"frac<0.1={tiny:.4f}, frac<0.3={small:.4f}")

stats_from_zeros(dh_zeros, "DH on-line")
stats_from_zeros(zeta_zeros, "ζ on-line")
print(f"  GUE theory:     stdev_norm≈0.522, frac<0.1≈0.000, frac<0.3≈0.0026")

# KS test of normalized gaps against GUE Wigner surmise
from scipy import stats as scipy_stats

def gue_cdf(s):
    """CDF of Wigner surmise for GUE: 1 - exp(-4s^2/pi) + ... (exact form)"""
    # P(s < x) = 1 - (sin(pi x)/(pi x))^2 approach for GUE from Montgomery,
    # but for NN spacings the exact form is more complex. Use Wigner surmise:
    # p(s) = (32/pi^2) s^2 exp(-4 s^2 / pi)
    # CDF = 1 - (1 + 4 s^2/pi) exp(-4 s^2/pi) (approximate)
    from scipy.special import erf
    # Rigorous: integrate numerically
    s_arr = np.atleast_1d(s)
    from scipy.integrate import quad
    def cdf_one(x):
        if x <= 0: return 0.0
        val, _ = quad(lambda u: (32/np.pi**2) * u**2 * np.exp(-4*u**2/np.pi), 0, x)
        return val
    return np.array([cdf_one(x) for x in s_arr])

dh_gaps = np.diff(dh_zeros)
dh_norm = dh_gaps / np.mean(dh_gaps)
zeta_gaps = np.diff(zeta_zeros)
zeta_norm = zeta_gaps / np.mean(zeta_gaps)

print("\nKS test against GUE Wigner surmise CDF:")
for label, norm in [("DH on-line", dh_norm), ("ζ on-line", zeta_norm)]:
    try:
        gue_cdf_vals = gue_cdf(norm)
        ks, p = scipy_stats.kstest(norm, lambda x: gue_cdf(x))
        print(f"  {label:10s}: KS = {ks:.4f}, p = {p:.4f}")
    except Exception as e:
        print(f"  {label:10s}: error {e}")

print("\n=== What this means ===")
print(f"DH has {n_before} on-line zeros before its first off-line zero at t=85.699.")
print()
print("If this number is HIGH (25+):")
print("  RH-like behavior persists through many zeros, then breaks. DH is")
print("  'almost-RH' for a long stretch. Suggests RH failure is a rare event.")
print()
print("If this number is LOW (5-10):")
print("  RH failure comes almost immediately in DH. Suggests RH-like functions")
print("  are a fine-tuned subset, not the generic case.")
print()
print("If the GUE statistics of DH's on-line zeros match ζ's:")
print("  The zero positions ALONE don't tell you whether RH holds. You need")
print("  to know whether additional zeros exist OFF the line. This is a")
print("  measurable version of 'RH is not locally detectable.'")
