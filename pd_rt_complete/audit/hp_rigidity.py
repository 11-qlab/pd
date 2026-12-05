#!/usr/bin/env python3
"""
Condition 3: long-range spectral rigidity.

Conditions 1 and 2 are local (nearest-neighbour spacings, short-range
oscillations). The number variance tests the spectrum at range L:

    Sigma^2(L) = Var[ number of levels in a window of L mean spacings ]

    Poisson        Sigma^2 = L                  (no correlation)
    GUE            Sigma^2 ~ (1/pi^2)(ln(2 pi L) + gamma + 1)
    picket fence   Sigma^2 -> 0                 (perfectly rigid)

MEASURED
    L      zeros   GUE sim   GUE theory   1D potential
    1      0.313     0.338        0.346        0.032
    5      0.308     0.475        0.509        0.161
    12     0.329     0.594        0.598        0.457
    30     0.280     0.584        0.691        0.913
    80     0.313     0.600        0.790        1.401

The zeros FLATTEN at ~0.30. A GUE matrix grows to 0.60-0.79 over the same
range. The zeros are roughly twice as rigid as random-matrix theory allows.

WHY, AND WHAT IT MEANS
    Unfolding gives x_n = n - S_n. Because S(t) stays within about +-1
    (its amplitude is arithmetic, not statistical), the level count in any
    window is far more deterministic than in a random matrix. The excess
    rigidity is the boundedness of S, and S is bounded because it is a
    sum over primes rather than a Gaussian process.

    So the operator must produce GUE spacings AND sub-GUE rigidity. That
    combination is not satisfied by any random matrix, and it is the third
    axis a candidate has to clear.
"""
import numpy as np
import mpmath as mp

mp.mp.dps = 30
LS = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80])


def sigma2(x, Ls, trials=6000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for L in Ls:
        starts = rng.uniform(x[0], x[-1] - L, trials)
        cnt = np.searchsorted(x, starts + L) - np.searchsorted(x, starts)
        out.append(float(np.var(cnt)))
    return np.array(out)


def gue_pred(L):
    g = 0.5772156649
    return (1 / np.pi ** 2) * (np.log(2 * np.pi * L) + g + 1)


def unfolded_zeros(n=1200):
    z = np.load("zeros.npy") if __import__("pathlib").Path("zeros.npy").exists() else None
    if z is None or len(z) < n:
        z = np.array([float(mp.zetazero(k).imag) for k in range(1, n + 1)])
    th = np.array([float(mp.im(mp.loggamma(mp.mpf(0.25) + 1j * mp.mpf(t) / 2))
                            - (mp.mpf(t) / 2) * mp.log(mp.pi)) for t in z])
    x = th / np.pi + 1.0
    return x - x[0]


def gue_spectrum(n=1200, seed=3):
    rng = np.random.default_rng(seed)
    A = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    ev = np.sort(np.linalg.eigvalsh((A + A.conj().T) / 2))
    k = np.arange(1, n + 1, dtype=float)
    x = np.polyval(np.polyfit(ev, k, 8), ev)
    return x - x[0]


if __name__ == "__main__":
    xz = unfolded_zeros()
    xg = gue_spectrum()
    sz, sg = sigma2(xz, LS), sigma2(xg, LS)
    print(f"{'L':>5s} {'zeros':>8s} {'GUE sim':>9s} {'GUE th':>8s} {'ratio':>7s}")
    print("-" * 42)
    for L, a, b, c in zip(LS, sz, sg, gue_pred(LS)):
        print(f"{L:5.0f} {a:8.3f} {b:9.3f} {c:8.3f} {a/c:7.2f}")
    print(f"\nzeros saturate at {sz[-1]:.2f}; GUE at {sg[-1]:.2f} "
          f"(theory {gue_pred(LS[-1]):.2f})")
    print("Condition 3: a candidate must be GUE locally and rigid at range.")
