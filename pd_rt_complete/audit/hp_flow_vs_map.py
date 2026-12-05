#!/usr/bin/env python3
"""
Why a quantum MAP cannot be the Hilbert-Polya operator, and a FLOW can.

The quantum baker's map is the standard toy candidate: chaotic, so it
should pass condition 1 (GUE), and its periodic orbits carry arithmetic.

It does pass condition 1 — KS_GUE 0.029, better than the zeros' own 0.063.
And it fails condition 2, for a structural reason:

    its fluctuation spectrum peaks at INTEGER frequencies
        1.002, 2.004, 3.007, 5.011, 6.013   (the orbit periods)
    the zeros' peaks at LOG PRIMES
        0.693, 1.099, 1.609                 (ln 2, ln 3, ln 5)

THE REASON IS NOT RESOLUTION
    A map's eigenphases live on the circle theta in [0, 2pi). The Fourier
    conjugate of theta is the PERIOD, and on a circle the period is an
    integer. The trace formula for a map is

        sum_j e^{i n theta_j} = sum_{orbits of period n}

    so only integer frequencies n can appear. ln 2 = 0.693 is not an
    integer and never can be, at any matrix size.

    A FLOW has continuous time, so the trace formula sums over orbits of
    any real period, and a period of log p is allowed.

WHAT THE STRUCTURE HAS TO BE
    A flow whose periodic orbits have lengths log p. The known one is the
    scaling action of R_+ on the primes: x -> p x has 'period' log p under
    x = e^t. That is Connes' setting, and it is a flow, not a map.

    Berry-Keating's H = xp is the generator of exactly this scaling, which
    is why the construction keeps pointing at it — and why it needs an
    unusual quantisation to be self-adjoint.
"""
import numpy as np
from scipy.special import erf


def dft(n):
    j, k = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return np.exp(-2j * np.pi * j * k / n) / np.sqrt(n)


def baker(N, seed=None):
    F, Fh = dft(N), dft(N // 2)
    T = np.zeros((N, N), complex)
    T[:N // 2, :N // 2] = Fh
    T[N // 2:, N // 2:] = Fh
    B = F.conj().T @ T
    if seed is not None:
        rng = np.random.default_rng(seed)
        B = np.diag(np.exp(2j * np.pi * rng.random(N))) @ B
    return B


def gue_ks(ph):
    ph = np.sort(np.mod(ph, 2 * np.pi))
    s = np.diff(ph)
    s = np.append(s, 2 * np.pi - (ph[-1] - ph[0]))
    s = s[s > 0]
    s = s / s.mean()
    ss = np.sort(s)
    m = len(ss)
    ks = np.max(np.abs(np.array([erf(2 * v / np.sqrt(np.pi))
                                 - (4 * v / np.pi) * np.exp(-4 * v * v / np.pi)
                                 for v in ss]) - np.arange(1, m + 1) / m))
    return float(s.std()), float(ks)


def fluct_spec(ph, npad=4096):
    ph = np.sort(np.mod(ph, 2 * np.pi))
    n = np.arange(1, len(ph) + 1, dtype=float)
    S = n - len(ph) * ph / (2 * np.pi)
    tg = np.linspace(ph[0], ph[-1], npad)
    Sg = np.interp(tg, ph, S)
    Sg = (Sg - Sg.mean()) * np.hanning(npad)
    amp = np.abs(np.fft.rfft(Sg)) / npad * 4
    om = 2 * np.pi * np.fft.rfftfreq(npad, tg[1] - tg[0])
    return om, amp


if __name__ == "__main__":
    N = 512
    ph = np.angle(np.linalg.eigvals(baker(N, seed=7)))
    std, ks = gue_ks(ph)
    print(f"quantum baker's map, N={N}")
    print(f"  condition 1: std {std:.3f}  KS_GUE {ks:.3f}  "
          f"-> {'PASS' if ks < 0.12 else 'FAIL'}")

    om, amp = fluct_spec(ph)
    print("\n  condition 2: where the fluctuation power sits")
    idx = np.argsort(amp)[::-1][:5]
    for i in idx:
        print(f"    omega {om[i]:6.3f}   amp {amp[i]:.4f}   "
              f"(integer: {abs(om[i] - round(om[i])) < 0.02})")

    print("\n  zeta zeros for comparison (ln p, non-integer):")
    z = np.load("zeros100.npy")
    t = z.astype(float)
    n = np.arange(1, len(t) + 1, dtype=float)
    co = np.polyfit(t, n, 10)
    S = n - np.polyval(co, t)
    tg = np.linspace(t[0], t[-1], 8192)
    Sg = (np.interp(tg, t, S) - np.mean(S)) * np.hanning(8192)
    a = np.abs(np.fft.rfft(Sg)) / 8192 * 4
    o = 2 * np.pi * np.fft.rfftfreq(8192, tg[1] - tg[0])
    for p in (2, 3, 5):
        j = int(np.argmin(np.abs(o - np.log(p))))
        print(f"    ln {p} = {np.log(p):6.3f}   amp {a[j]:.4f}")

    print("\n  A map's frequencies are integers by construction.")
    print("  ln p is irrational, so no matrix size makes it an integer.")
    print("  The operator has to be a flow, not a map.")
