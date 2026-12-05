#!/usr/bin/env python3
"""Extend the basis up the spectrum: does positive-definiteness survive?

Test functions modulated at w = 20 ... 1000 probe the zeros near those
heights. The Weil form restricted to them must stay PSD. The question is
whether the smallest eigenvalue stays positive (with margin) or collapses
toward zero as the basis covers more of the spectrum.
"""
import numpy as np, mpmath as mp
from scipy.integrate import simpson
mp.mp.dps = 20

WS = [20., 22., 24., 26., 28., 30., 32., 34., 36., 38., 40.]
TMAX = 2*max(WS) + 40
TG = np.concatenate([np.linspace(0, 4, 200), np.linspace(4.02, TMAX, 3000)])
GR = np.array([float(mp.re(-mp.log(mp.pi)/2 + mp.digamma(mp.mpf(1)/4+1j*mp.mpf(t)/2)/2))
               for t in TG])
gr = lambda t: np.interp(np.abs(t), TG, GR)

def ghat_tri(z, a):
    z = np.asarray(z, complex); out = np.full(z.shape, float(a), dtype=complex); m = z != 0
    u = a*z[m]/2; out[m] = a*(np.sin(u)/u)**2
    return out
def gh(z, a, w): return 0.5*(ghat_tri(z-w, a) + ghat_tri(z+w, a))

def conv(x, a, wj, wk, n=8000):
    y = np.linspace(-a, a, n)
    return float(simpson(np.maximum(0, 1-np.abs(y)/a)*np.cos(wj*y)
                         * np.maximum(0, 1-np.abs(x-y)/a)*np.cos(wk*(x-y)), y))

def primes_upto(N):
    s = np.ones(N+1, bool); s[:2] = False
    for i in range(2, int(N**0.5)+1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s)

def W(a, wj, wk, tmax):
    poles = 2*float(np.real(gh(0.5j, a, wj)*gh(0.5j, a, wk)))
    t = np.linspace(0, tmax, 20000)
    arch = 2*simpson(np.real(gh(t, a, wj)*gh(t, a, wk))*(gr(t)+gr(-t)), t)/(2*np.pi)
    prime = 0.0; Nmax = int(np.exp(2*a))
    for p in primes_upto(max(Nmax, 10)):
        q = p
        while q <= Nmax:
            prime += np.log(p)/np.sqrt(q)*(conv(np.log(q), a, wj, wk) + conv(-np.log(q), a, wj, wk))
            q *= p
    return poles + arch - prime

a = 2.0
n = len(WS)
M = np.zeros((n, n))
for i in range(n):
    for j in range(i, n):
        M[i, j] = M[j, i] = W(a, WS[i], WS[j], TMAX)
        print(f"  W({WS[i]:.0f},{WS[j]:.0f}) = {M[i,j]: .6f}", flush=True)

ev = np.linalg.eigvalsh(M)
z = np.load("zeros.npy")
lo, hi = min(WS) - np.pi, max(WS) + np.pi
nz = int(np.sum((z >= lo) & (z <= hi)))
rank = int((ev > 1e-3).sum())
print(f"\nbasis w = {[int(w) for w in WS]},  a = {a},  t_max = {TMAX:.0f}")
print(f"spectral window [{lo:.1f}, {hi:.1f}]  contains {nz} zeros")
print("eigenvalues:", " ".join(f"{v:.5f}" for v in ev))
print(f"negative: {int((ev<0).sum())} of {n}")
print(f"numerical rank (ev>1e-3): {rank}")
print(f"zeros in window:          {nz}")
print(f"rank == min(n, nz):       {rank == min(n, nz)}")
print(f"smallest / largest = {ev[0]/ev[-1]:.2e}")

z = np.load("zeros.npy")
G = np.array([[gh(np.array([g]), a, w)[0] for w in WS] for g in z])
Ms = 2*G.T @ G
print(f"\nspectral cross-check: max|arith-spec| = {np.max(np.abs(M-Ms)):.3e}")
print(f"zeros used: {len(z)} up to t = {z[-1]:.0f}")
