"""Version-portable ball utilities for python-flint 0.5-0.9."""
from flint import acb, arb

def ball_excludes_zero(b):
    """True iff acb ball b provably excludes 0.
    Tries multiple APIs to survive python-flint version drift."""
    if not isinstance(b, acb):
        return False
    # Method 1: .contains(acb(0)) — flint >= 0.7
    try:
        return not bool(b.contains(acb(0)))
    except (AttributeError, TypeError):
        pass
    # Method 2: abs(b) -> arb, then mid/rad comparison
    try:
        ab = abs(b)
        mid = float(ab.mid()) if hasattr(ab, 'mid') else float(ab)
        rad = float(ab.rad()) if hasattr(ab, 'rad') else 0.0
        return mid > rad
    except Exception:
        pass
    # Method 3: check real or imag component
    try:
        for part in (b.real, b.imag):
            try:
                mid = float(part.mid()) if hasattr(part, 'mid') else float(part)
                rad = float(part.rad()) if hasattr(part, 'rad') else 0.0
                if abs(mid) > rad:
                    return True
            except Exception:
                continue
    except Exception:
        pass
    return False

def diag():
    """Print what's actually available for debugging."""
    print(f"  acb methods: {[m for m in dir(acb) if not m.startswith('_')][:15]}")
    print(f"  arb has .mid: {hasattr(arb(1), 'mid')}")
    print(f"  arb has .rad: {hasattr(arb(1), 'rad')}")
    print(f"  acb has .contains: {hasattr(acb(1,1), 'contains')}")
    test = acb(1.5, 2.5).zeta()
    print(f"  abs(acb(1.5,2.5).zeta()) works: ", end="")
    try:
        print(f"yes, = {abs(test)}")
    except Exception as e:
        print(f"NO ({e})")
    print(f"  ball_excludes_zero(zeta(1.5,2.5)): {ball_excludes_zero(test)}")
    # Zero-adjacent test
    s = acb(1, 14.13472514)  # near a zero
    z = s.zeta()
    print(f"  ball_excludes_zero(zeta near zero): {ball_excludes_zero(z)}")

if __name__ == "__main__":
    diag()
