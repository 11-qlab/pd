import csv
from pathlib import Path

def test_prime_count_table():
    p=Path(__file__).resolve().parents[2]/"datasets/riemann/prime_counts.csv"
    with p.open() as f: rows=list(csv.DictReader(f))
    xs=[int(r["x"]) for r in rows]; counts=[int(r["pi_x"]) for r in rows]
    assert xs==sorted(xs) and counts==sorted(counts)
    assert all(0<=v<=x for x,v in zip(xs,counts))
