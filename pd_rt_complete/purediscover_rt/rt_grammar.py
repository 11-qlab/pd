from dataclasses import dataclass
from typing import Any

class GrammarError(ValueError): pass

TERMINALS = {
    "s":"Complex", "t":"Real", "rho":"Complex", "beta":"Real",
    "gamma":"Real", "n":"Integer", "p":"Prime", "x":"Real",
    "zeta":"Function", "xi":"Function", "pi":"Real", "one_half":"Real"
}
OPERATORS = {
    "real":("Real",("Complex",)), "imag":("Real",("Complex",)),
    "conjugate":("Complex",("Complex",)), "abs":("Real",("Complex",)),
    "zeta_at":("Complex",("Complex",)), "xi_at":("Complex",("Complex",)),
    "completed_zeta":("Function",()), "critical_line":("Proposition",("Complex",)),
    "nontrivial_zero":("Proposition",("Complex",)),
    "functional_equation":("Proposition",()), "even":("Proposition",("Function",)),
    "self_adjoint":("Proposition",("Operator",)), "spectrum":("Set",("Operator",)),
    "prime_count":("Integer",("Integer",)), "chebyshev_psi":("Real",("Real",)),
    "equal":("Proposition",("Unknown","Unknown")),
    "less_than":("Proposition",("Real","Real")),
    "implies":("Proposition",("Proposition","Proposition")),
    "and":("Proposition",("Proposition","Proposition"))
}

@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple[Any,...] = ()
    value: Any = None
    def to_dict(self):
        return {"op":self.op,"value":self.value,
                "args":[a.to_dict() if isinstance(a,Expr) else a for a in self.args]}

def symbol(name):
    if name not in TERMINALS: raise GrammarError(f"Unknown terminal: {name}")
    return Expr("symbol",value=name)

def number(value): return Expr("number",value=value)

def infer_type(expr):
    if expr.op=="symbol": return TERMINALS[expr.value]
    if expr.op=="number": return "Real" if isinstance(expr.value,float) else "Integer"
    if expr.op=="call": return OPERATORS[expr.value][0]
    raise GrammarError(f"Cannot infer type: {expr.op}")

def call(name,*args):
    if name not in OPERATORS: raise GrammarError(f"Unknown operator: {name}")
    result, expected = OPERATORS[name]
    if len(args)!=len(expected): raise GrammarError(f"{name} expects {len(expected)} args")
    for i,(arg,want) in enumerate(zip(args,expected)):
        got=infer_type(arg)
        if want!="Unknown" and got!=want:
            raise GrammarError(f"{name} arg {i}: expected {want}, got {got}")
    return Expr("call",tuple(args),name)

def validate_rh_statement():
    r=symbol("rho")
    return Expr("forall",(call("implies",call("nontrivial_zero",r),
                              call("equal",call("real",r),number(0.5))),),
                "rho:Complex")

def pretty(expr):
    if expr.op in ("symbol","number"): return str(expr.value)
    if expr.op=="call": return expr.value+"("+", ".join(pretty(a) for a in expr.args)+")"
    if expr.op=="forall": return f"forall {expr.value}, {pretty(expr.args[0])}"
    return expr.op+"("+", ".join(pretty(a) for a in expr.args)+")"
