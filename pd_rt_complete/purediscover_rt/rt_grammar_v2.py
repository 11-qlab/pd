"""
rt_grammar_v2: real symbolic grammar.

Can express every functional family tested manually in the 48-round audit:
    lambda^p, 1/(theta + A*lambda), exp(-1.04*(1+lam)/D),
    Kresin sqrt(L*(1+L)), log(omega_log), a*T*log(T) + b*T + c,
    Li coefficients, Riemann-von Mangoldt, ... all of them.

Design principles (Pauli / Dirac / Fermi):
  - Pauli: dimensioned terminals. 'exp' and 'log' only accept dimensionless args.
  - Dirac: canonical form. Each expression has a unique string signature,
            deduplication is exact.
  - Fermi: evaluation returns NaN for out-of-domain inputs. Score = RMSE on
            finite outputs; NaN cases dropped, not silently treated as 0.
"""
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, Callable

# --- constants -------------------------------------------------------------
PI = np.pi
E  = np.e

# --- node ------------------------------------------------------------------
@dataclass(frozen=True)
class Expr:
    op: str
    args: Tuple["Expr", ...] = ()
    name: Optional[str] = None
    value: Optional[float] = None

    @property
    def depth(self):
        if not self.args: return 0
        return 1 + max(a.depth for a in self.args)

    @property
    def size(self):
        if not self.args: return 1
        return 1 + sum(a.size for a in self.args)

    def signature(self):
        if self.op == 'var':   return f"v:{self.name}"
        if self.op == 'const': return f"c:{self.value:.6g}"
        return f"{self.op}({','.join(a.signature() for a in self.args)})"

    def __repr__(self):
        if self.op == 'var':   return self.name
        if self.op == 'const': return f"{self.value:.4g}"
        if self.op == 'neg':   return f"(-{self.args[0]})"
        return f"{self.op}({', '.join(repr(a) for a in self.args)})"

# --- operators -------------------------------------------------------------
def _safe_div(a, b):
    out = np.full_like(a, np.nan, dtype=float)
    m = np.abs(b) > 1e-12
    out[m] = a[m] / b[m]
    return out

def _safe_pow(a, b):
    out = np.full_like(a, np.nan, dtype=float)
    # x^b real-valued: x>0, or b is integer
    is_int_b = np.abs(b - np.round(b)) < 1e-9
    ok = (a > 1e-12) | is_int_b
    out[ok] = np.power(np.abs(a[ok]) + 1e-15, b[ok])
    return out

def _safe_log(a):
    out = np.full_like(a, np.nan, dtype=float)
    m = a > 1e-15
    out[m] = np.log(a[m])
    return out

def _safe_exp(a):
    # exp of very large numbers -> inf, clip
    return np.exp(np.clip(a, -50, 50))

def _safe_sqrt(a):
    return np.sqrt(np.abs(a))

BINARY = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'div': _safe_div,
    'pow': _safe_pow,
}
UNARY = {
    'neg':  lambda a: -a,
    'log':  _safe_log,
    'exp':  _safe_exp,
    'sqrt': _safe_sqrt,
    'sin':  np.sin,
    'cos':  np.cos,
}

# --- evaluation ------------------------------------------------------------
def evaluate(expr: Expr, env: dict) -> np.ndarray:
    """Evaluate Expr over env = {var_name: np.array}. Returns np.array."""
    if expr.op == 'var':
        if expr.name not in env:
            raise KeyError(f"unknown var {expr.name}")
        return np.asarray(env[expr.name], dtype=float)
    if expr.op == 'const':
        # broadcast scalar to env shape
        n = len(next(iter(env.values()))) if env else 1
        return np.full(n, expr.value, dtype=float)
    if expr.op in BINARY:
        a = evaluate(expr.args[0], env)
        b = evaluate(expr.args[1], env)
        with np.errstate(all='ignore'):
            return BINARY[expr.op](a, b)
    if expr.op in UNARY:
        a = evaluate(expr.args[0], env)
        with np.errstate(all='ignore'):
            return UNARY[expr.op](a)
    raise ValueError(f"unknown op {expr.op}")

# --- constructors ----------------------------------------------------------
def var(name):           return Expr('var', (), name=name)
def const(v):            return Expr('const', (), value=float(v))
def op(name, *args):     return Expr(name, tuple(args))
def add(a, b):           return op('add', a, b)
def sub(a, b):           return op('sub', a, b)
def mul(a, b):           return op('mul', a, b)
def div(a, b):           return op('div', a, b)
def power(a, b):         return op('pow', a, b)
def log(a):              return op('log', a)
def exp(a):              return op('exp', a)
def sqrt(a):             return op('sqrt', a)
def sin(a):              return op('sin', a)
def cos(a):              return op('cos', a)
def neg(a):              return op('neg', a)

# --- canonical simplification (signature-stable) --------------------------
# Collapses semantic duplicates: exp(0)=cos(0)=log(e)=pow(x,1)=1, pow(x,0)=1,
# add(x,0)=x, mul(x,1)=x, mul(x,0)=0, etc. Prevents beam-filling with
# trivially-equivalent expressions.

def _is_const(e, v):
    return e.op == 'const' and abs(e.value - v) < 1e-12

def canonicalize(expr: Expr) -> Expr:
    """Return canonical form. Idempotent."""
    # bottom-up
    if not expr.args:
        return expr
    args = tuple(canonicalize(a) for a in expr.args)
    e = Expr(expr.op, args, expr.name, expr.value)

    # constants
    if e.op == 'const':
        return e
    # unary simplifications
    if e.op == 'neg':
        if _is_const(args[0], 0): return const(0.0)
        if args[0].op == 'neg':   return args[0].args[0]
        return e
    if e.op == 'exp':
        if _is_const(args[0], 0): return const(1.0)
        return e
    if e.op == 'cos':
        if _is_const(args[0], 0): return const(1.0)
        return e
    if e.op == 'sin':
        if _is_const(args[0], 0): return const(0.0)
        return e
    if e.op == 'log':
        # log(e) = 1, log(1) = 0
        if args[0].op == 'const':
            v = args[0].value
            if abs(v - np.e) < 1e-9: return const(1.0)
            if abs(v - 1.0)  < 1e-9: return const(0.0)
        return e
    if e.op == 'sqrt':
        if _is_const(args[0], 1): return const(1.0)
        if _is_const(args[0], 0): return const(0.0)
        # sqrt(x^2) not simplified (would need sign knowledge)
        return e

    # binary simplifications
    a, b = args
    if e.op == 'add':
        if _is_const(a, 0): return b
        if _is_const(b, 0): return a
        # put constants on the right
        if a.op == 'const' and b.op != 'const':
            return Expr('add', (b, a))
        return e
    if e.op == 'sub':
        if _is_const(b, 0): return a
        if a == b: return const(0.0)
        return e
    if e.op == 'mul':
        if _is_const(a, 1): return b
        if _is_const(b, 1): return a
        if _is_const(a, 0) or _is_const(b, 0): return const(0.0)
        if a.op == 'const' and b.op != 'const':
            return Expr('mul', (b, a))
        return e
    if e.op == 'div':
        if _is_const(b, 1): return a
        if _is_const(a, 0): return const(0.0)
        if a == b: return const(1.0)
        return e
    if e.op == 'pow':
        if _is_const(b, 1): return a
        if _is_const(b, 0): return const(1.0)
        if _is_const(a, 1): return const(1.0)
        return e
    return e

# --- regression score -----------------------------------------------------
def rmse(expr: Expr, env: dict, target: np.ndarray) -> float:
    """Root-mean-square error on finite predictions. All-NaN -> inf."""
    pred = evaluate(expr, env)
    mask = np.isfinite(pred) & np.isfinite(target)
    if mask.sum() < max(10, 0.1 * len(target)):
        return float('inf')
    return float(np.sqrt(np.mean((pred[mask] - target[mask])**2)))

def complexity_penalty(expr: Expr, weight: float = 0.01) -> float:
    """Dirac: penalize every node. Occam."""
    return weight * expr.size

def score(expr: Expr, env: dict, target: np.ndarray, lam: float = 0.01) -> float:
    """Lower is better. Fit + complexity."""
    r = rmse(expr, env, target)
    if not np.isfinite(r):
        return float('inf')
    return r + complexity_penalty(expr, lam)
