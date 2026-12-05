#!/usr/bin/env python3
"""All three conditions, all candidates, one table."""
import numpy as np, mpmath as mp
from scipy.special import erf
mp.mp.dps = 30
LS=np.array([1,2,3,5,8,12,20,30,50,80])

def sigma2(x,Ls,trials=6000,seed=0):
    rng=np.random.default_rng(seed); out=[]
    for L in Ls:
        starts=rng.uniform(x[0],x[-1]-L,trials)
        cnt=np.searchsorted(x,starts+L)-np.searchsorted(x,starts)
        out.append(float(np.var(cnt)))
    return np.array(out)

def ks_gue(x):
    s=np.diff(x); s=s[s>0]; s=s/s.mean(); ss=np.sort(s); m=len(ss)
    ks=np.max(np.abs(np.array([erf(2*v/np.sqrt(np.pi))-(4*v/np.pi)*np.exp(-4*v*v/np.pi)
                               for v in ss])-np.arange(1,m+1)/m))
    return float(s.std()), float(ks)

def unfold_poly(e,deg=8):
    e=np.sort(np.asarray(e,float)); k=np.arange(1,len(e)+1,dtype=float)
    x=np.polyval(np.polyfit(e,k,deg),e); return x-x[0]

z=np.load("zeros.npy"); N=len(z)
th=np.array([float(mp.im(mp.loggamma(mp.mpf(0.25)+1j*mp.mpf(t)/2))-(mp.mpf(t)/2)*mp.log(mp.pi)) for t in z])
xz=th/np.pi+1.0; xz-=xz[0]

rng=np.random.default_rng(3); M=1200
A=(rng.normal(size=(M,M))+1j*rng.normal(size=(M,M)))/np.sqrt(2)
xg=unfold_poly(np.linalg.eigvalsh((A+A.conj().T)/2))

def dft(n):
    j,k=np.meshgrid(np.arange(n),np.arange(n),indexing="ij")
    return np.exp(-2j*np.pi*j*k/n)/np.sqrt(n)
def baker(n,seed=7):
    F,Fh=dft(n),dft(n//2); T=np.zeros((n,n),complex)
    T[:n//2,:n//2]=Fh; T[n//2:,n//2:]=Fh; B=F.conj().T@T
    r=np.random.default_rng(seed)
    return np.diag(np.exp(2j*np.pi*r.random(n)))@B
ph=np.sort(np.mod(np.angle(np.linalg.eigvals(baker(512))),2*np.pi))
xb=ph*len(ph)/(2*np.pi)   # phases are uniform on [0,2pi): scale to mean spacing 1

def sieve(n):
    s=np.ones(n+1,bool); s[:2]=False
    for i in range(2,int(n**0.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
ps=sieve(400); lp=np.log(ps).astype(float); w=lp/np.sqrt(ps.astype(float))
m=np.arange(1,121); H=np.zeros((120,120))
for l,wv in zip(lp,w): H+=wv*np.cos(np.outer(m,m)*l)
xp=unfold_poly(np.linalg.eigvalsh(H))

print(f"{'spectrum':22s} {'std':>6s} {'KS_GUE':>7s} {'S2(1)':>7s} {'S2(80)':>7s} {'C1':>5s} {'C3':>5s}")
print("-"*66)
for name,x in [("zeta zeros",xz),("GUE matrix",xg),("baker's map",xb),("prime matrix",xp)]:
    std,ks=ks_gue(x); s2=sigma2(x,LS)
    c1 = "PASS" if ks<0.12 else "FAIL"
    c3 = "PASS" if s2[-1]<0.45 else "FAIL"
    print(f"{name:22s} {std:6.3f} {ks:7.3f} {s2[0]:7.3f} {s2[-1]:7.3f} {c1:>5s} {c3:>5s}")
print("\nC1: GUE spacings (KS<0.12)   C3: rigid at range (S2(80)<0.45)")
