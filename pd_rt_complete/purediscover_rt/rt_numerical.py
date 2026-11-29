from dataclasses import dataclass
from .rt_types import Zero

@dataclass
class NumericalResult:
    name: str
    passed: bool
    detail: str
    precision_digits: int | None = None
    values: dict | None = None

def evaluate_zeta(s,dps=50):
    try: import mpmath as mp
    except ImportError as exc: raise RuntimeError("Install: pip install .[numeric]") from exc
    with mp.workdps(dps): return complex(mp.zeta(mp.mpc(s.real,s.imag)))

def evaluate_xi(s,dps=50):
    try: import mpmath as mp
    except ImportError as exc: raise RuntimeError("Install: pip install .[numeric]") from exc
    with mp.workdps(dps):
        z=mp.mpc(s.real,s.imag)
        return complex(mp.mpf("0.5")*z*(z-1)*mp.power(mp.pi,-z/2)*mp.gamma(z/2)*mp.zeta(z))

def check_xi_functional_equation(samples,dps=40,tolerance=1e-25):
    try: import mpmath as mp
    except ImportError as exc: raise RuntimeError("Install: pip install .[numeric]") from exc
    worst=0.0
    with mp.workdps(dps):
        def xi(z):
            return mp.mpf("0.5")*z*(z-1)*mp.power(mp.pi,-z/2)*mp.gamma(z/2)*mp.zeta(z)
        for item in samples:
            z=mp.mpc(item.real,item.imag); worst=max(worst,float(abs(xi(z)-xi(1-z))))
    return NumericalResult("xi_functional_equation",worst<tolerance,
      f"Maximum sampled residual: {worst:.3e}",dps,{"max_abs_residual":worst,"tolerance":tolerance})

def check_zero_locations(zeros,tolerance=1e-12):
    items=list(zeros)
    off=[z for z in items if abs(z.critical_line_displacement)>tolerance]
    return NumericalResult("finite_zero_table_check",not off,
      f"{len(items)-len(off)}/{len(items)} supplied zeros within tolerance. Finite data cannot prove RH.",
      values={"count":len(items),"off_line_count":len(off),"tolerance":tolerance})

def xi_on_critical_line(t,dps=50): return evaluate_xi(complex(0.5,t),dps)
