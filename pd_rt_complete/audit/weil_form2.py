#!/usr/bin/env python3
"""Weil quadratic form from arithmetic only, computed fast.

Same object as weil_form.py but with the quadrature done in numpy and the
digamma precomputed on a grid. The convolution of two triangles is exact
piecewise-quadratic; we evaluate it by Simpson on a fine grid.
"""
import numpy as np, mpmath as mp
from scipy.integrate import simpson
mp.mp.dps = 20

# ---- archimedean factor Re Gamma_R'/Gamma_R(1/2+it) on a grid ----------
TG = np.concatenate([np.linspace(0, 4, 200), np.linspace(4.02, 200, 800)])
GR = np.array([float(mp.re(-mp.log(mp.pi)/2 + mp.digamma(mp.mpf(1)/4+1j*mp.mpf(t)/2)/2))
               for t in TG])
def gr(t):
    return np.interp(np.abs(t), TG, GR)

def tri(x, a):  return np.maximum(0.0, 1.0 - np.abs(x)/a)
def tri_hat(t, a):
    """FT of the triangle. Real t: a(sin u/u)^2. Imaginary t=iy: a(sinh v/v)^2."""
    t = np.asarray(t, complex)
    out = np.full(t.shape, float(a), dtype=complex)
    m = t != 0
    u = a*t[m]/2
    out[m] = a*(np.sin(u)/u)**2          # numpy handles complex sin correctly
    return out

def tri_hat_i(y, a):
    """Value at t = i y, real and positive."""
    v = a*y/2
    return float(a*(np.sinh(v)/v)**2) if v != 0 else float(a)

def conv(x, a, b, n=4000):
    y = np.linspace(-a, a, n)
    return float(simpson(tri(y, a)*tri(np.asarray(x)-y, b), y))

def primes_upto(N):
    s = np.ones(N+1, bool); s[:2] = False
    for i in range(2, int(N**0.5)+1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s)

def W(a, b):
    poles = 2*tri_hat_i(0.5, a)*tri_hat_i(0.5, b)
    t = np.linspace(0, 120, 4000)
    integ = np.real(tri_hat(t, a)*tri_hat(t, b))*(gr(t)+gr(-t))
    arch = 2*simpson(integ, t)/(2*np.pi)
    prime = 0.0
    Nmax = int(np.exp(a+b))
    for p in primes_upto(max(Nmax, 10)):
        q = p
        while q <= Nmax:
            prime += np.log(p)/np.sqrt(q)*(conv(np.log(q), a, b) + conv(-np.log(q), a, b))
            q *= p
    return poles + arch - prime

basis = [1.0, 1.6, 2.2, 2.8, 3.4]
n = len(basis)
M = np.zeros((n, n))
for i in range(n):
    for j in range(i, n):
        M[i, j] = M[j, i] = W(basis[i], basis[j])
        print(f"  W({basis[i]},{basis[j]}) = {M[i,j]:.6f}", flush=True)

print("\nWeil form M (arithmetic side only):")
for row in M: print("  " + "  ".join(f"{v:9.5f}" for v in row))
ev = np.linalg.eigvalsh(M)
print("\neigenvalues:", " ".join(f"{v:9.5f}" for v in ev))
print(f"negative: {int((ev<0).sum())} of {n}")
print("\nWeil: RH <=> W(g*g~) >= 0 for all g.")
