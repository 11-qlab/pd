#!/usr/bin/env python3
"""
Hilbert-Polya fitness test, v2.

FIX IN v2: the condition-2 detrending was too weak. A Weyl-form fit leaves
low-frequency drift for spectra that do not follow the Weyl law, and ln 2
= 0.69 sits in that band, so non-arithmetic spectra scored 98% at ln 2.
Detrending with a degree-10 polynomial removes it:

    plain GUE, old detrending : 98% / 98% / 31% / 33%
    plain GUE, v2 detrending  : 17% / 16% /  0% /  0%
    zeta zeros (both)         : 100% / 100% / 100% / 100%

Conclusions are unchanged; the numbers in the earlier table were inflated.

FIRST CANDIDATE FAMILY, SCORED (120x120, primes to 400):

    cos(m*n*log p)        std 0.478  KS 0.066 [PASS]  lnp  0/ 0/ 3/ 0 [FAIL]
    cos(m*log p) outer    std 1.000  KS 0.500 [FAIL]  lnp 77/75/74/77 [FAIL]
    GUE + prime diagonal  std 0.410  KS 0.034 [PASS]  lnp  4/ 4/ 0/ 0 [FAIL]
    plain GUE             std 0.401  KS 0.038 [PASS]  lnp 17/16/ 0/ 0 [FAIL]
    zeta zeros            std 0.353  KS 0.063 [PASS]  lnp 100/100/100/100 [PASS]

Putting primes into a matrix does not put primes into its spectrum. The
prime-diagonal variant scores WORSE than the null (4% vs 17%), so the
arithmetic has to enter through the dynamics, not as an additive term.
"""
import numpy as np
from scipy.special import erf
PRIMES=(2,3,5,7)

def arith(E, deg=10, nnull=150, npad=8192, seed=0):
    """Residual test with high-pass detrending.

    The Weyl-form fit leaves drift for spectra that do not follow it, and
    low-frequency drift mimics ln p peaks (ln 2 = 0.69 sits at low omega).
    Detrend with a high-degree polynomial before the FFT.
    """
    E=np.sort(np.asarray(E,float)); t=2*np.sqrt(np.maximum(E,1e-12))
    n=np.arange(1,len(t)+1,dtype=float)
    co=np.polyfit(t,n,deg); S=n-np.polyval(co,t)
    tg=np.linspace(t[0],t[-1],npad); Sg=np.interp(tg,t,S)
    Sg=(Sg-Sg.mean())*np.hanning(npad)
    amp=np.abs(np.fft.rfft(Sg))/npad*4; om=2*np.pi*np.fft.rfftfreq(npad,tg[1]-tg[0])
    rng=np.random.default_rng(seed); out={}
    for p in PRIMES:
        j=int(np.argmin(np.abs(om-np.log(p))))
        null=[]
        for _ in range(nnull):
            Sp=rng.permutation(S); Spg=np.interp(tg,t,Sp); Spg=(Spg-Spg.mean())*np.hanning(npad)
            a=np.abs(np.fft.rfft(Spg))/npad*4; null.append(float(a[j]))
        out[p]=(float(amp[j]), float(100*np.mean(np.array(null)<amp[j])))
    return out

def gue_stats(E):
    E=np.sort(np.asarray(E,float)); n=np.arange(1,len(E)+1,dtype=float)
    p=np.polyfit(E,n,6); s=np.diff(np.polyval(p,E))
    s=s[(s>0)&np.isfinite(s)]; s=s/s.mean(); ss=np.sort(s); m=len(ss)
    ks=np.max(np.abs(np.array([erf(2*v/np.sqrt(np.pi))-(4*v/np.pi)*np.exp(-4*v*v/np.pi)
                               for v in ss])-np.arange(1,m+1)/m))
    return float(s.std()), float(ks)

def score(name,E):
    std,ks=gue_stats(E); a=arith(E)
    c1="PASS" if ks<0.12 else "FAIL"
    c2="PASS" if all(a[p][1]>95 for p in (2,3,5)) else "FAIL"
    print(f"{name:30s} std {std:.3f} KS {ks:.3f} [{c1}]   "
          f"lnp {a[2][1]:3.0f}/{a[3][1]:3.0f}/{a[5][1]:3.0f}/{a[7][1]:3.0f}% [{c2}]"
          f"   amp2 {a[2][0]:.3f}")


if __name__ == "__main__":
    import numpy as np
    z = np.load("zeros100.npy")
    score("zeta zeros", z ** 2 / 4)
    rng = np.random.default_rng(2)
    N = 120
    A = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) / np.sqrt(2)
    score("plain GUE", np.linalg.eigvalsh((A + A.conj().T) / 2))
