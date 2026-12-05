#!/usr/bin/env python3
"""
One command, full audit. This is the artifact that carries the work.

    python3 audit/run_audit.py            # 1200 zeros, cached
    python3 audit/run_audit.py 2000       # more zeros

Runs the three conditions on the zeros and three controls, the matched
filter on the arithmetic, and the Weil form with its rank check, then
writes audit_report.md.

Nothing here is new mathematics. It is a reproducible instrument: every
number the audit claims comes out of this run, and any future candidate
spectrum can be dropped in to be scored on the same three axes.
"""
import sys, json, time, pathlib
import numpy as np
from scipy.special import erf
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import simpson
import mpmath as mp

mp.mp.dps = 20
NZ = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
OUT = pathlib.Path("audit_report.md")
T0 = time.time()

def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

# ---------------------------------------------------------------- zeros
def get_zeros(n):
    p = pathlib.Path("zeros.npy")
    have = np.load(p) if p.exists() else np.zeros(0)
    if len(have) >= n:
        log(f"zeros: {n} from cache"); return have[:n]
    log(f"zeros: computing {len(have)} -> {n}")
    out = have
    while len(out) < n:
        s = len(out)+1; e = min(len(out)+100, n)
        out = np.concatenate([out, np.array([float(mp.zetazero(k).imag)
                                             for k in range(s, e+1)])])
        try: np.save(p, out)
        except Exception: pass
    return out

z = get_zeros(NZ)
th = np.array([float(mp.im(mp.loggamma(mp.mpf(0.25)+1j*mp.mpf(t)/2))
                     - (mp.mpf(t)/2)*mp.log(mp.pi)) for t in z])
x_zero = th/np.pi + 1.0; x_zero -= x_zero[0]
S = np.arange(1, len(z)+1, dtype=float) - (th/np.pi + 1.0)

# --------------------------------------------------- condition 1 and 3
def c1(x):
    s = np.diff(x); s = s[s > 0]; s = s/s.mean(); ss = np.sort(s); m = len(ss)
    ks = np.max(np.abs(np.array([erf(2*v/np.sqrt(np.pi))
                                 - (4*v/np.pi)*np.exp(-4*v*v/np.pi)
                                 for v in ss]) - np.arange(1, m+1)/m))
    return float(s.std()), float(ks)

def c3(x, Ls=(1, 5, 12, 30, 80), trials=4000, seed=0):
    rng = np.random.default_rng(seed); out = {}
    for L in Ls:
        st = rng.uniform(x[0], x[-1]-L, trials)
        out[L] = float(np.var(np.searchsorted(x, st+L) - np.searchsorted(x, st)))
    return out

def unfold_poly(e, deg=8):
    e = np.sort(np.asarray(e, float)); k = np.arange(1, len(e)+1, dtype=float)
    xx = np.polyval(np.polyfit(e, k, deg), e); return xx - xx[0]

rng = np.random.default_rng(3); M = min(NZ, 1200)
A = (rng.normal(size=(M, M)) + 1j*rng.normal(size=(M, M)))/np.sqrt(2)
x_gue = unfold_poly(np.linalg.eigvalsh((A + A.conj().T)/2))

L, NX = 5.0, 6000
X = np.linspace(0, L, NX); DX = X[1]-X[0]
V = np.exp(np.clip(np.log(50)+2*X, -40, 40))
evp = np.sort(eigh_tridiagonal(2/DX**2+V, -1/DX**2*np.ones(NX-1),
              select="i", select_range=(0, M-1), eigvals_only=True))
x_pot = unfold_poly(evp)

spectra = [("zeta zeros", x_zero), ("GUE matrix", x_gue), ("1D potential", x_pot)]
log("conditions 1 and 3")
rows = []
for name, xx in spectra:
    std, ks = c1(xx); s2 = c3(xx)
    rows.append(dict(name=name, std=std, ks=ks, s2_1=s2[1], s2_80=s2[80],
                     c1="PASS" if ks < 0.12 else "FAIL",
                     c3="PASS" if s2[80] < 0.45 else "FAIL"))

# --------------------------------------------------- condition 2
log("condition 2: matched filter")
PR = (2, 3, 5, 7)
t = z.astype(float); m = np.arange(1, len(t)+1, dtype=float)
Sd = m - np.polyval(np.polyfit(t, m, 10), t)
terms = [(p, k) for p in PR for k in (1, 2) if k*np.log(p) < 6]
Xb = np.column_stack([f(k*np.log(p)*t) for p, k in terms for f in (np.sin, np.cos)])
beta, *_ = np.linalg.lstsq(Xb, Sd, rcond=None)
rg = np.random.default_rng(0); NL = 300
null = np.zeros((NL, len(terms)))
for j in range(NL):
    b, *_ = np.linalg.lstsq(Xb, rg.permutation(Sd), rcond=None)
    for i in range(len(terms)):
        null[j, i] = np.hypot(b[2*i], b[2*i+1])
arith = []
for i, (p, k) in enumerate(terms):
    amp = float(np.hypot(beta[2*i], beta[2*i+1]))
    pred = 1.0/(np.pi*k*p**(k/2))
    pct = float(100*np.mean(null[:, i] < amp))
    arith.append(dict(term=f"p={p} k={k}", omega=round(k*np.log(p), 4),
                      predicted=round(pred, 4), fitted=round(amp, 4),
                      pct=round(pct, 1), detected=pct >= 99))

# --------------------------------------------------- Weil form
log("Weil form")
TMAX = 120
TG = np.concatenate([np.linspace(0, 4, 200), np.linspace(4.02, TMAX+40, 800)])
GR = np.array([float(mp.re(-mp.log(mp.pi)/2 + mp.digamma(mp.mpf(1)/4+1j*mp.mpf(tt)/2)/2))
               for tt in TG])
gr = lambda tt: np.interp(np.abs(tt), TG, GR)

def ghat_tri(zz, a):
    zz = np.asarray(zz, complex); o = np.full(zz.shape, float(a), dtype=complex); mm = zz != 0
    u = a*zz[mm]/2; o[mm] = a*(np.sin(u)/u)**2; return o
def gh(zz, a, w): return 0.5*(ghat_tri(zz-w, a) + ghat_tri(zz+w, a))
def conv(x, a, wj, wk, n=6000):
    y = np.linspace(-a, a, n)
    return float(simpson(np.maximum(0, 1-np.abs(y)/a)*np.cos(wj*y)
                         * np.maximum(0, 1-np.abs(x-y)/a)*np.cos(wk*(x-y)), y))
def primes_upto(N):
    s = np.ones(N+1, bool); s[:2] = False
    for i in range(2, int(N**0.5)+1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s)
def Wf(a, wj, wk):
    poles = 2*float(np.real(gh(0.5j, a, wj)*gh(0.5j, a, wk)))
    tt = np.linspace(0, TMAX, 8000)
    arch = 2*simpson(np.real(gh(tt, a, wj)*gh(tt, a, wk))*(gr(tt)+gr(-tt)), tt)/(2*np.pi)
    prime = 0.0; Nmax = int(np.exp(2*a))
    for p in primes_upto(max(Nmax, 10)):
        q = p
        while q <= Nmax:
            prime += np.log(p)/np.sqrt(q)*(conv(np.log(q), a, wj, wk) + conv(-np.log(q), a, wj, wk))
            q *= p
    return poles + arch - prime

a, WS = 2.0, [20., 22., 24., 26., 28., 30., 32., 34., 36., 38., 40.]
n = len(WS); Mw = np.array([[Wf(a, wi, wj) for wj in WS] for wi in WS])
ev = np.linalg.eigvalsh(Mw)
Gm = np.array([[gh(np.array([g]), a, w)[0] for w in WS] for g in z])
Msp = 2*Gm.T @ Gm
lo, hi = min(WS)-np.pi, max(WS)+np.pi
nz = int(np.sum((z >= lo) & (z <= hi)))
rank = int((ev > 1e-3).sum())
neg = ev[ev < 0]
weil = dict(max_diff=float(np.max(np.abs(Mw-Msp))), ev=ev.tolist(),
            rank=rank, zeros_in_window=nz,
            rank_ok=bool(rank == min(n, nz)),
            negatives=int(neg.size),
            neg_max=float(np.abs(neg).max()) if neg.size else 0.0)

# --------------------------------------------------- report
log("writing report")
with open(OUT, "w") as f:
    f.write("# Audit report\n\n")
    f.write(f"Generated by `run_audit.py` on {NZ} zeros, "
            f"{time.time()-T0:.0f}s.\n\n")
    f.write(f"Fluctuation constant: mean S(t) = {S.mean():+.4f} "
            f"+/- {S.std()/np.sqrt(len(S)):.4f}\n\n")
    f.write("## Conditions 1 and 3\n\n")
    f.write("| spectrum | std | KS_GUE | C1 | S2(1) | S2(80) | C3 |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['name']} | {r['std']:.3f} | {r['ks']:.3f} | {r['c1']} | "
                f"{r['s2_1']:.3f} | {r['s2_80']:.3f} | {r['c3']} |\n")
    f.write("\n## Condition 2\n\n| term | omega | predicted | fitted | pct |\n")
    f.write("|---|---|---|---|---|\n")
    for r in arith:
        f.write(f"| {r['term']} | {r['omega']} | {r['predicted']} | "
                f"{r['fitted']} | {r['pct']}% |\n")
    f.write(f"\n## Weil form\n\n")
    f.write(f"- max |arithmetic - spectral|: {weil['max_diff']:.2e}\n")
    f.write(f"- negative eigenvalues: {weil['negatives']} of {n}")
    if weil['negatives']:
        f.write(f", largest magnitude {weil['neg_max']:.2e}")
    f.write("\n")
    f.write("- NOTE: with rank "
            f"{weil['rank']} of {n}, the {n-weil['rank']} smallest eigenvalues are\n"
            "  numerical zeros. Their sign flips with quadrature settings and is\n"
            "  not a statement about positive-definiteness.\n")
    f.write(f"- numerical rank: {weil['rank']}, zeros in window: "
            f"{weil['zeros_in_window']}, relation holds: {weil['rank_ok']}\n")

json.dump(dict(rows=rows, arith=arith, weil=weil), open("audit_report.json", "w"), indent=1)
print(open(OUT).read())
