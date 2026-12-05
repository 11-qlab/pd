#!/usr/bin/env python3
"""Does the rank relation saturate when the basis spans the whole spectrum?

The audit showed rank = (zeros the basis resolves) for a localised basis
(w=20..40 -> rank 6, 6 zeros). The prediction for a basis spanning the
full range is that rank becomes min(n, total zeros) = n: full rank, and
the smallest eigenvalue should stop collapsing.

If that holds, the Weil form on a complete basis is well conditioned --
which is the statement you need before any numerical positivity claim
means anything.
"""
import numpy as np, mpmath as mp
from scipy.integrate import simpson
mp.mp.dps = 20

WS = [20., 60., 120., 200., 300., 400., 500., 600.,
      700., 800., 900., 1000., 1100., 1200.]
A_W = 2.0
TMAX = 2*max(WS) + 60

TG = np.concatenate([np.linspace(0, 4, 200), np.linspace(4.02, TMAX, 4000)])
GR = np.array([float(mp.re(-mp.log(mp.pi)/2 + mp.digamma(mp.mpf(1)/4+1j*mp.mpf(t)/2)/2))
               for t in TG])
gr = lambda t: np.interp(np.abs(t), TG, GR)

def ghat_tri(z, a):
    z = np.asarray(z, complex); o = np.full(z.shape, float(a), dtype=complex); m = z != 0
    u = a*z[m]/2; o[m] = a*(np.sin(u)/u)**2; return o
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

def Wf(a, wj, wk, tmax):
    poles = 2*float(np.real(gh(0.5j, a, wj)*gh(0.5j, a, wk)))
    t = np.linspace(0, tmax, 24000)
    arch = 2*simpson(np.real(gh(t, a, wj)*gh(t, a, wk))*(gr(t)+gr(-t)), t)/(2*np.pi)
    prime = 0.0; Nmax = int(np.exp(2*a))
    for p in primes_upto(max(Nmax, 10)):
        q = p
        while q <= Nmax:
            prime += np.log(p)/np.sqrt(q)*(conv(np.log(q), a, wj, wk) + conv(-np.log(q), a, wj, wk))
            q *= p
    return poles + arch - prime

n = len(WS)
M = np.zeros((n, n))
for i in range(n):
    for j in range(i, n):
        M[i, j] = M[j, i] = Wf(A_W, WS[i], WS[j], TMAX)
    print(f"  row {i+1}/{n} done", flush=True)

z = np.load("zeros.npy")
G = np.array([[gh(np.array([g]), A_W, w)[0] for w in WS] for g in z])
Ms = 2*G.T @ G
ev = np.linalg.eigvalsh(M)
lo, hi = min(WS)-np.pi, max(WS)+np.pi
nz = int(np.sum((z >= lo) & (z <= hi)))
rank = int((ev > 1e-3).sum())

print(f"\nbasis w = {[int(w) for w in WS]}")
print(f"spectral window [{lo:.1f}, {hi:.1f}] contains {nz} zeros")
print(f"eigenvalues: min {ev[0]:.4f}  max {ev[-1]:.4f}  ratio {ev[0]/ev[-1]:.2e}")
print(f"numerical rank (ev>1e-3): {rank} of {n}")
print(f"rank == min(n, nz): {rank == min(n, nz)}")
print(f"negative eigenvalues: {int((ev<0).sum())}")
print(f"max |arith - spectral| = {np.max(np.abs(M-Ms)):.3e}")
