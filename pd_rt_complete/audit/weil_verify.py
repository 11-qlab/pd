#!/usr/bin/env python3
"""Guinand-Weil explicit formula, verified numerically.

    sum_rho h(gamma_rho)  =  h(i/2) + h(-i/2)
        + (1/2pi) int h(t)[GR(1/2+it) + GR(1/2-it)] dt
        - sum_{p^m} (log p)/sqrt(p^m) [g(m log p) + g(-m log p)]

with GR(s) = Gamma_R'/Gamma_R(s) = -log(pi)/2 + psi(s/2)/2, and g = FT of h.

The zero sum on the left uses only the 1200 computed zeros; everything on
the right is arithmetic and knows nothing about them.
"""
import numpy as np, mpmath as mp
mp.mp.dps = 25
z = np.load("zeros.npy")[:1200]

def h(t, a):
    t = mp.mpmathify(t)
    if t == 0: return mp.mpf(a)
    u = a*t/2
    return a*(mp.sin(u)/u)**2

def g(x, a):
    x = abs(mp.mpmathify(x))
    return max(mp.mpf(0), 1 - x/a)

def primes_upto(N):
    s = np.ones(N+1, bool); s[:2] = False
    for i in range(2, int(N**0.5)+1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s)

def GR(r):
    return -mp.log(mp.pi)/2 + mp.digamma(mp.mpf(1)/4 + 1j*mp.mpf(r)/2)/2

def check(a):
    lhs = mp.mpf(0)
    for t in z: lhs += 2*h(t, a)      # rho = 1/2 +- i*gamma: both conjugates

    poles = mp.re(h(0.5j, a) + h(-0.5j, a))
    arch = mp.quad(lambda r: mp.re(h(r, a)*(GR(r)+GR(-r))),
                   [-mp.inf, 0, mp.inf])/(2*mp.pi)
    prime = mp.mpf(0)
    Nmax = int(mp.e**a)
    for p in primes_upto(max(Nmax, 10)):
        q = p
        while q <= Nmax:
            prime += mp.log(p)/mp.sqrt(q)*(g(mp.log(q), a) + g(-mp.log(q), a))
            q *= p
    rhs = poles + arch - prime
    return float(lhs), float(rhs), float(lhs - rhs)

print(f"{'a':>5s} {'zeros (LHS)':>13s} {'arithmetic (RHS)':>17s} {'difference':>12s}")
print("-"*52)
for a in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
    l, r, d = check(a)
    print(f"{a:5.1f} {l:13.6f} {r:17.6f} {d:12.2e}")
