#!/usr/bin/env python3
"""Weil form on MODULATED triangles, so it actually sees the zeros.

    g_j(x) = tri(x/a) cos(w_j x)     ->   gh_j(t) = [tri_hat(t-w_j)+tri_hat(t+w_j)]/2

With w_j near the zero heights, gh_j(gamma) is O(1) at the zeros instead of
O(1/gamma^2), so the form is non-degenerate.

Validation: M_jk from the arithmetic side must equal the spectral side
    sum_rho gh_j(gamma) gh_k(gamma)
which is positive semidefinite by construction.
"""
import numpy as np, mpmath as mp
from scipy.integrate import simpson
mp.mp.dps = 20

TG = np.concatenate([np.linspace(0, 4, 200), np.linspace(4.02, 400, 1600)])
GR = np.array([float(mp.re(-mp.log(mp.pi)/2 + mp.digamma(mp.mpf(1)/4+1j*mp.mpf(t)/2)/2))
               for t in TG])
gr = lambda t: np.interp(np.abs(t), TG, GR)

def ghat_tri(z, a):
    """FT of the triangle, valid for COMPLEX z."""
    z = np.asarray(z, complex)
    out = np.full(z.shape, float(a), dtype=complex)
    m = z != 0
    u = a*z[m]/2
    out[m] = a*(np.sin(u)/u)**2
    return out

def gh(z, a, w):
    """FT of tri(x/a)cos(wx): half the shifted triangles."""
    return 0.5*(ghat_tri(z-w, a) + ghat_tri(z+w, a))

def conv(x, a, wj, wk, n=6000):
    y = np.linspace(-a, a, n)
    return float(simpson(np.maximum(0, 1-np.abs(y)/a)*np.cos(wj*y)
                         * np.maximum(0, 1-np.abs(x-y)/a)*np.cos(wk*(x-y)), y))

def primes_upto(N):
    s = np.ones(N+1, bool); s[:2] = False
    for i in range(2, int(N**0.5)+1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s)

def W(a, wj, wk):
    poles = 2*float(np.real(gh(0.5j, a, wj)*gh(0.5j, a, wk)))
    t = np.linspace(0, 400, 8000)
    arch = 2*simpson(np.real(gh(t, a, wj)*gh(t, a, wk))*(gr(t)+gr(-t)), t)/(2*np.pi)
    prime = 0.0
    Nmax = int(np.exp(2*a))
    for p in primes_upto(max(Nmax, 10)):
        q = p
        while q <= Nmax:
            prime += np.log(p)/np.sqrt(q)*(conv(np.log(q), a, wj, wk) + conv(-np.log(q), a, wj, wk))
            q *= p
    return poles + arch - prime

a = 2.0
ws = [14.0, 20.0, 26.0, 32.0]
n = len(ws)
M = np.zeros((n, n))
for i in range(n):
    for j in range(i, n):
        M[i, j] = M[j, i] = W(a, ws[i], ws[j])
        print(f"  W(w={ws[i]:.0f}, w={ws[j]:.0f}) = {M[i,j]: .6f}", flush=True)

print("\nWeil form (modulated triangles, a=2):")
for row in M: print("  " + " ".join(f"{v:9.5f}" for v in row))
ev = np.linalg.eigvalsh(M)
print("\neigenvalues:", " ".join(f"{v:9.5f}" for v in ev))
print(f"negative: {int((ev<0).sum())} of {n}")

# spectral cross-check
z = np.load("zeros.npy")[:1200]
G = np.array([[gh(np.array([g]), a, w)[0] for w in ws] for g in z])
Msp = 2*G.T @ G
print("\nspectral cross-check (sum_rho gh_j gh_k, x2 for conjugates):")
for row in Msp: print("  " + " ".join(f"{v:9.5f}" for v in row))
print("max |arithmetic - spectral| =", float(np.max(np.abs(M-Msp))))
