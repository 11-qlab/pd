import csv
from pathlib import Path
from purediscover_rt.rt_types import Zero
from purediscover_rt.rt_numerical import check_zero_locations
from purediscover_rt.rt_counterexamples import search_zero_table_counterexamples

ROOT=Path(__file__).resolve().parents[2]
def zeros():
    with (ROOT/"datasets/riemann/known_zeros.csv").open() as f:
        return [Zero(float(r["real_part"]),float(r["imaginary_part"])) for r in csv.DictReader(f)]
def test_reference_zero_table():
    assert check_zero_locations(zeros()).passed
def test_finite_data_warning():
    result=search_zero_table_counterexamples(zeros())
    assert result.passed and "not a proof" in result.conclusion
