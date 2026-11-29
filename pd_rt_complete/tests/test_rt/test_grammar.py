import pytest
from purediscover_rt.rt_grammar import GrammarError,call,infer_type,pretty,symbol,validate_rh_statement

def test_rh_ast():
    ast=validate_rh_statement()
    assert ast.op=="forall" and "nontrivial_zero" in pretty(ast)
    assert infer_type(ast.args[0])=="Proposition"

def test_type_error():
    with pytest.raises(GrammarError): call("real",symbol("t"))

def test_unknown_symbol():
    with pytest.raises(GrammarError): symbol("unknown")
