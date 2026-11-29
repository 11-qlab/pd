import argparse,csv,json
from pathlib import Path
from .rt_candidates import canonical_candidates
from .rt_discovery import RTProblem,discover_rt
from .rt_grammar import validate_rh_statement,pretty
from .rt_lean import check_lean_file
from .rt_numerical import check_zero_locations
from .rt_report import write_report
from .rt_symbolic import baseline_symbolic_checks
from .rt_types import Zero

def load_zeros(path):
    with Path(path).open(newline="",encoding="utf-8") as f:
        return [Zero(float(r["real_part"]),float(r["imaginary_part"])) for r in csv.DictReader(f)]

def main(argv=None):
    p=argparse.ArgumentParser(prog="pd-rt"); sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("baseline")
    d=sub.add_parser("discover"); d.add_argument("--domain",default="analytic")
    d.add_argument("--output",default="experiments/riemann")
    v=sub.add_parser("validate"); v.add_argument("candidate_id")
    v.add_argument("--zeros",default="datasets/riemann/known_zeros.csv")
    l=sub.add_parser("lean-check"); l.add_argument("--file",required=True)
    a=p.parse_args(argv)
    if a.command=="baseline":
        print("RH proposition:",pretty(validate_rh_statement()))
        for r in baseline_symbolic_checks(): print(f"[{'PASS' if r.passed else 'FAIL'}] {r.name}: {r.detail}")
        print("Finite and symbolic checks do not prove RH.")
    elif a.command=="discover":
        result=discover_rt(RTProblem(domain=a.domain))
        if not result["ok"]: p.error(result["reason"])
        jp,mp=write_report(result,a.output)
        print(json.dumps({"json":str(jp),"markdown":str(mp)},indent=2))
    elif a.command=="validate":
        if a.candidate_id not in {c.candidate_id for c in canonical_candidates()}: p.error("Unknown candidate")
        r=check_zero_locations(load_zeros(a.zeros))
        print(json.dumps({"candidate":a.candidate_id,"finite_check":r.__dict__,
                          "conclusion":"Finite data cannot prove RH."},indent=2))
    elif a.command=="lean-check":
        r=check_lean_file(a.file); print(json.dumps(r.__dict__,indent=2))
        raise SystemExit(0 if r.checked else 2)

if __name__=="__main__": main()
