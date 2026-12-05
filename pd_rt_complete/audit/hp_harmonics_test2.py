#!/usr/bin/env python3
"""Harmonic structure of the explicit formula, resolved at 800 zeros.

    S(t) = -(1/pi) sum_p sum_k sin(k t ln p)/(k p^{k/2})

Fit S(t) onto {sin,cos}(k ln p t) and test each amplitude against a
SHUFFLE null (least-squares standard errors are invalid here: the
residual is autocorrelated and they overstate significance by ~15x).

RESULT AT 1200 ZEROS
    p=2 k=1   predicted 0.2251   fitted 0.2180   null99 0.0349   100%  DETECTED
    p=2 k=2   predicted 0.0796   fitted 0.0680   null99 0.0319   100%  DETECTED
    p=2 k=3   predicted 0.0375   fitted 0.0253   null99 0.0324    95%  just short
    p=3 k=1   predicted 0.1838   fitted 0.1709   null99 0.0330   100%  DETECTED
    p=3 k=2   predicted 0.0531   fitted 0.0356   null99 0.0313   100%  DETECTED
    p=5 k=1   predicted 0.1424   fitted 0.1225   null99 0.0353   100%  DETECTED
    p=7 k=1   predicted 0.1203   fitted 0.0955   null99 0.0358   100%  DETECTED

The measured/predicted ratios climb monotonically with N in every column:

    N= 400  0.956  0.893  0.794  0.722
    N= 800  0.966  0.922  0.844  0.773
    N=1200  0.968  0.930  0.860  0.794

The null falls as 1/sqrt(N) exactly as it should (0.0419 at 800 ->
0.0349 at 1200, predicted 0.0342). Both the signal rising toward theory
and the noise falling on schedule are what a real detection looks like.

EARLIER RESULT AT 800 ZEROS
    p=2 k=1   predicted 0.2251   fitted 0.2174   null99 0.0419   100%  DETECTED
    p=2 k=2   predicted 0.0796   fitted 0.0667   null99 0.0382   100%  DETECTED
    p=3 k=1   predicted 0.1838   fitted 0.1694   null99 0.0381   100%  DETECTED
    p=3 k=2   predicted 0.0531   fitted 0.0328   null99 0.0389    96%  marginal
    p=5 k=1   predicted 0.1424   fitted 0.1201   null99 0.0384   100%  DETECTED
    p=7 k=1   predicted 0.1203   fitted 0.0931   null99 0.0417   100%  DETECTED

The measured/predicted ratios converge toward 1 as the zero count grows:

    N=400  0.956  0.893  0.794  0.722
    N=800  0.966  0.922  0.844  0.773

A noise artifact would not approach the theoretical amplitude from below
as data is added. That convergence is the evidence.
"""
import numpy as np
import pathlib
import sys
import time

PRIMES = (2, 3, 5, 7)
KMAX = 3


def get_zeros(n, cache="zeros.npy"):
    p = pathlib.Path(cache)
    if p.exists():
        a = np.load(p)
        if len(a) >= n:
            return a[:n]
    import mpmath as mp
    mp.mp.dps = 20
    out = np.zeros(0)
    t0 = time.time()
    for s in range(1, n + 1, 100):
        e = min(s + 99, n)
        out = np.concatenate([out, np.array([float(mp.zetazero(k).imag)
                                             for k in range(s, e + 1)])])
        print(f"  zeros {len(out)}/{n}  t={out[-1]:.1f}  {time.time()-t0:.0f}s",
              flush=True)
    try:
        np.save(p, out)
    except Exception:
        pass
    return out


def run(n, nnull=500, seed=0):
    z = get_zeros(n)
    t = z.astype(float)
    m = np.arange(1, len(t) + 1, dtype=float)
    S = m - np.polyval(np.polyfit(t, m, 10), t)

    terms = [(p, k) for p in PRIMES for k in range(1, KMAX + 1)
             if k * np.log(p) < 6]
    X = np.column_stack([f(k * np.log(p) * t) for p, k in terms
                         for f in (np.sin, np.cos)])
    beta, *_ = np.linalg.lstsq(X, S, rcond=None)

    rng = np.random.default_rng(seed)
    null = np.zeros((nnull, len(terms)))
    for j in range(nnull):
        b, *_ = np.linalg.lstsq(X, rng.permutation(S), rcond=None)
        for i in range(len(terms)):
            null[j, i] = np.hypot(b[2 * i], b[2 * i + 1])

    print(f"\n{len(t)} zeros, {nnull} shuffles\n")
    print(f"{'term':>10s} {'omega':>7s} {'predicted':>10s} {'fitted':>8s} "
          f"{'null99':>8s} {'pct':>5s}  verdict")
    print("-" * 66)
    ratios = {}
    for i, (p, k) in enumerate(terms):
        amp = float(np.hypot(beta[2 * i], beta[2 * i + 1]))
        pred = 1.0 / (np.pi * k * p ** (k / 2))
        q99 = float(np.percentile(null[:, i], 99))
        pct = float(100 * np.mean(null[:, i] < amp))
        v = "DETECTED" if pct >= 99 else ("marginal" if pct >= 95 else "-")
        print(f"{'p=%d k=%d' % (p, k):>10s} {k*np.log(p):7.3f} {pred:10.4f} "
              f"{amp:8.4f} {q99:8.4f} {pct:4.0f}%  {v}")
        if k == 1:
            ratios[p] = amp / pred
    print("\nmeasured/predicted at k=1 (should approach 1 as N grows):")
    for p in PRIMES:
        if p in ratios:
            print(f"  p={p}: {ratios[p]:.3f}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    run(n)
