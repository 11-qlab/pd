from dataclasses import dataclass

@dataclass
class FalsificationResult:
    tested: int
    counterexamples: list
    conclusion: str
    @property
    def passed(self): return not self.counterexamples

def search_zero_table_counterexamples(zeros,tolerance=1e-12):
    found=[]; tested=0
    for z in zeros:
        if not z.is_in_critical_strip: continue
        tested+=1
        if abs(z.critical_line_displacement)>tolerance:
            found.append({"real":z.real_part,"imag":z.imaginary_part,
                          "displacement":z.critical_line_displacement})
    conclusion=("No counterexample in finite supplied table; this is not a proof of RH."
      if not found else "A supplied entry violates the tested condition; verify data and precision.")
    return FalsificationResult(tested,found,conclusion)

def test_candidate_expression(samples,predicate):
    failures=[]; count=0
    for x,y in samples:
        count+=1
        if not predicate(x,y): failures.append({"x":x,"y":y})
    return FalsificationResult(count,failures,
      "Finite falsification only; cannot establish a universal theorem.")
