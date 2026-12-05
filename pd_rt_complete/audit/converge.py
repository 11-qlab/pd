#!/usr/bin/env python3
"""Is the 1.8e-5 agreement truncation, or a floor?

The arithmetic side is fixed (it knows no zeros). The spectral side uses
only N computed zeros. If the mismatch is truncation, it must shrink as N
grows -- the tail zeros contribute to sum_rho gh_j gh_k.

Also varies the support a, which controls how many primes enter.
"""
import numpy as np, mpmath as mp
from scipy.integrate import simpson
mp.mp.dps = 20
TG = np.concatenate([np.linspace(0,4,200), np.linspace(4.02,400,1600)])
GR = np.array([float(mp.re(-mp.log(mp.pi)/2+mp.digamma(mp.mpf(1)/4+1j*mp.mpf(t)/2)/2)) for t in TG])
gr = lambda t: np.interp(np.abs(t), TG, GR)

def ghat_tri(z,a):
    z=np.asarray(z,complex); out=np.full(z.shape,float(a),dtype=complex); m=z!=0
    u=a*z[m]/2; out[m]=a*(np.sin(u)/u)**2; return out
def gh(z,a,w): return 0.5*(ghat_tri(z-w,a)+ghat_tri(z+w,a))
def conv(x,a,wj,wk,n=6000):
    y=np.linspace(-a,a,n)
    return float(simpson(np.maximum(0,1-np.abs(y)/a)*np.cos(wj*y)
                         *np.maximum(0,1-np.abs(x-y)/a)*np.cos(wk*(x-y)),y))
def primes_upto(N):
    s=np.ones(N+1,bool); s[:2]=False
    for i in range(2,int(N**0.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
def W(a,wj,wk):
    poles=2*float(np.real(gh(0.5j,a,wj)*gh(0.5j,a,wk)))
    t=np.linspace(0,400,8000)
    arch=2*simpson(np.real(gh(t,a,wj)*gh(t,a,wk))*(gr(t)+gr(-t)),t)/(2*np.pi)
    prime=0.0; Nmax=int(np.exp(2*a))
    for p in primes_upto(max(Nmax,10)):
        q=p
        while q<=Nmax:
            prime+=np.log(p)/np.sqrt(q)*(conv(np.log(q),a,wj,wk)+conv(-np.log(q),a,wj,wk)); q*=p
    return poles+arch-prime

z=np.load("zeros.npy")
ws=[14.,20.,26.,32.]
print(f"{'N zeros':>8s} {'a':>4s} {'max|arith-spec|':>17s}")
for a in (1.5, 2.0):
    M=np.array([[W(a,wi,wj) for wj in ws] for wi in ws])
    for N in (100,300,600,1200):
        G=np.array([[gh(np.array([g]),a,w)[0] for w in ws] for g in z[:N]])
        Ms=2*G.T@G
        print(f"{N:8d} {a:4.1f} {np.max(np.abs(M-Ms)):17.3e}")
    print()
