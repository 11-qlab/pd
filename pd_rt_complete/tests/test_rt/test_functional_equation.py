from purediscover_rt.rt_symbolic import baseline_symbolic_checks

def test_baseline_has_critical_line_check():
    assert any(x.name=="critical_line_parameterization" and x.passed
               for x in baseline_symbolic_checks())
