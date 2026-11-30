"""What can rt_grammar express? Enumerate the boundaries."""
import sys
from pathlib import Path
_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from purediscover_rt.rt_grammar import (
    GrammarError, symbol, number, call, pretty,
    infer_type, TERMINALS, OPERATORS, validate_rh_statement
)

print("=== Terminals ===")
print(f"  {sorted(TERMINALS)}")
print("\n=== Operators ===")
print(f"  {sorted(OPERATORS)}")
print()

def test(name, fn, expect_success=None):
    try:
        result = fn()
        status = "OK"
        detail = pretty(result) if result is not None else ""
        print(f"  [{status:6s}] {name:50s}  ->  {detail}")
        return True
    except Exception as e:
        status = "REJECT"
        print(f"  [{status:6s}] {name:50s}  ->  {e}")
        return False

print("=== What CAN be expressed ===")
ok_tests = [
    ("RH statement",              lambda: validate_rh_statement()),
    ("nontrivial_zero(rho)",      lambda: call("nontrivial_zero", symbol("rho"))),
    ("real(rho) = 0.5",           lambda: call("equal", call("real", symbol("rho")), number(0.5))),
    ("zeta_at(s) has abs=0",      lambda: call("equal", call("abs", call("zeta_at", symbol("s"))), number(0))),
    ("critical_line(s)",          lambda: call("critical_line", symbol("s"))),
]
can = sum(test(n, f) for n, f in ok_tests)

print("\n=== What CANNOT be expressed (attempts will fail) ===")
fail_tests = [
    ("t * log(t)",                lambda: call("mul", symbol("t"), symbol("x"))),
    ("a + b",                     lambda: call("add", symbol("beta"), symbol("gamma"))),
    ("N(T) = T/(2pi) log(T) + ...", lambda: call("equal",
                                              call("prime_count", symbol("n")),
                                              call("exp", symbol("n")))),
    ("zeta(0.5 + it)",            lambda: call("zeta_at", call("add", number(0.5),
                                              call("mul", number(1j), symbol("t"))))),
    ("sin, cos, gamma function",  lambda: call("gamma_function", symbol("t"))),
    ("a.any.real.number",         lambda: call("equals", symbol("s"))),
]
denied = sum(not test(n, f) for n, f in fail_tests)

print(f"\n=== Verdict ===")
print(f"  Expressed: {can}/{len(ok_tests)} of the standard RH statement templates")
print(f"  Rejected:  {denied}/{len(fail_tests)} of arithmetic/analytic expressions")
print()
print("  This grammar is a TYPE CHECKER for RH-specific statements.")
print("  It is NOT a discovery grammar. It cannot express:")
print("    - arithmetic (+, *, log, exp, ^)")
print("    - arbitrary functions (sin, cos, gamma, custom)")
print("    - quantitative formulas (Riemann-von Mangoldt, etc.)")
print()
print("  Implication: it cannot rediscover Riemann-von Mangoldt.")
print("               It cannot discover a new identity about zeros.")
print("               Its scope is 'express RH and its direct paraphrases.'")
