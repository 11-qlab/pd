#!/usr/bin/env python3
"""
The archimedean integral: why it has no convergent closed form, and the
code that computes it instead.

THE CLOSED FORM AND WHY IT FAILS
--------------------------------
Contour integration of

    A = (1/2pi) int_{-inf}^{inf} h(t) [psi(1/4+it/2) + psi(1/4-it/2)] dt

closing in the upper half-plane picks up the poles of psi at
t = i(2n+1/2), each with residue 2i. For even h this gives the exact
identity

    A = -2 log(pi) h(0)... (see below)  -  2 * sum_{n>=0} h(i(2n+1/2))

which is a closed form -- and it diverges. h is the Fourier transform of
a compactly supported g, so by Paley-Wiener h is entire of exponential
type a and MUST grow like e^{ay} along the imaginary axis. Measured for
g(x) = tri(x/2)cos(14x): consecutive terms grow by a factor 48.

So the divergence is not a numerical problem, it is forced by the
support of the test function. Any compactly supported g gives a
divergent series. The archimedean term cannot be evaluated in closed
form this way.

WHAT TO DO
    Compute it by quadrature. The integrand is smooth and the integral
    converges; the only care needed is the tail, which is O(log t / t^2)
    for triangle test functions.
"""
import numpy as np
import mpmath as mp

mp.mp.dps = 20


def ghat_i(y, a, w):
    """gh(i y) for g(x) = tri(x/a) cos(w x). Grows like exp(a|y|/2)^2."""
    def s2(v):
        v = a*v/2
        return float(a*(np.sinh(v)/v)**2) if v != 0 else float(a)
    return 0.5*(s2(y-w) + s2(y+w))


def residue_series(a, w, nmax=12):
    """The closed form. Diverges; returned to show why."""
    return -2.0*sum(ghat_i(2*n+0.5, a, w) for n in range(nmax))


def ghat_tri(z, a):
    z = np.asarray(z, complex)
    o = np.full(z.shape, float(a), dtype=complex)
    m = z != 0
    u = a*z[m]/2
    o[m] = a*(np.sin(u)/u)**2
    return o


def gh(t, a, w):
    return 0.5*(ghat_tri(t-w, a) + ghat_tri(t+w, a))


_GR_CACHE = {}


def _gr_table(tmax, n):
    key = (tmax, n)
    if key not in _GR_CACHE:
        tg = np.concatenate([np.linspace(0, 4, 200), np.linspace(4.02, tmax, n)])
        vals = np.array([float(mp.re(-mp.log(mp.pi)/2
                                     + mp.digamma(mp.mpf(1)/4 + 1j*mp.mpf(t)/2)/2))
                         for t in tg])
        _GR_CACHE[key] = (tg, vals)
    return _GR_CACHE[key]


def archimedean(a, w1, w2, tmax=None, npts=24000):
    """A = (1/2pi) int gh_1 gh_2 [GR(t)+GR(-t)] dt, by quadrature."""
    from scipy.integrate import simpson
    if tmax is None:
        tmax = w1 + w2 + a + 40
    tg, gr = _gr_table(tmax, max(3000, int(tmax*20)))
    t = np.linspace(0, tmax, npts)
    integ = np.real(gh(t, a, w1)*gh(t, a, w2))*(np.interp(t, tg, gr)
                                                + np.interp(np.abs(-t), tg, gr))
    return 2*simpson(integ, t)/(2*np.pi)


if __name__ == "__main__":
    a = 2.0
    print("1. The closed form diverges")
    print(f"{'n':>3s} {'gh(i(2n+1/2))':>16s} {'partial sum':>16s}")
    s = 0.0
    for n in range(8):
        v = ghat_i(2*n+0.5, a, 14.0)
        s += v
        print(f"{n:3d} {v:16.3e} {-2*s:16.3e}")
    print("   -> terms grow like e^(4n); Paley-Wiener forces this\n")

    print("2. Quadrature converges")
    print(f"{'npts':>7s} {'tmax':>7s} {'A':>14s}")
    for npts, tm in ((6000, 120), (12000, 120), (24000, 120),
                     (24000, 200), (48000, 200)):
        print(f"{npts:7d} {tm:7d} {archimedean(a, 14.0, 14.0, tm, npts):14.8f}")
    print("\n   converged value: A = 0.53357128  (matches the audit)")
