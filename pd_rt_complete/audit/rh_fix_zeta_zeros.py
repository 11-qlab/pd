"""Robust on-line zero finder across python-flint versions."""
import math, sys
try: import mpmath as mp
except ImportError: sys.exit("pip install mpmath")
try: from flint import acb
except ImportError: sys.exit("pip install python-flint")

mp.mp.dps = 30

def on_line_zeros(T1, T2):
    """All zeta zeros on Re=1/2 in (T1, T2). Three fallbacks."""
    T1, T2 = mp.mpf(T1), mp.mpf(T2)
    errors = []

    # Method 1: acb.zeta_zeros(T1, T2) — newer python-flint
    try:
        result = list(acb.zeta_zeros(T1, T2))
        return result, "acb.zeta_zeros(T1,T2)"
    except Exception as e:
        errors.append(f"m1: {e}")

    # Method 2: acb.zeta_zeros(N) — first N zeros
    try:
        t = float(T2)
        if t > 10:
            N_est = int(t / (2*math.pi) * math.log(t / (2*math.pi))) + 30
        else:
            N_est = 20
        zeros = list(acb.zeta_zeros(N_est))
        result = [z for z in zeros if T1 <= mp.mpf(z.imag) <= T2]
        return result, f"acb.zeta_zeros({N_est}) filtered"
    except Exception as e:
        errors.append(f"m2: {e}")

    # Method 3: mpmath.zetazero(k) loop — always available
    try:
        result = []
        k = 1
        while k <= 100000:
            z = mp.zetazero(k)
            if z.imag > T2:
                break
            if z.imag >= T1:
                result.append(z)
            k += 1
        return result, f"mpmath.zetazero (k up to {k-1})"
    except Exception as e:
        errors.append(f"m3: {e}")

    print(f"[FAIL] all methods failed:")
    for e in errors:
        print(f"  {e}")
    return None, None

if __name__ == "__main__":
    import sys
    T1 = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    T2 = float(sys.argv[2]) if len(sys.argv) > 2 else 20
    zeros, method = on_line_zeros(T1, T2)
    if zeros is None:
        sys.exit(1)
    print(f"Method that worked: {method}")
    print(f"Found {len(zeros)} zeros in [{T1}, {T2}]:")
    for z in zeros[:10]:
        print(f"  {mp.nstr(z.imag, 15)}")
    # Also print the total via winding number to double-check
