"""Rebuild experimental.csv from on-disk sources. No pipeline dependencies."""
import csv
from pathlib import Path

ELIAS = Path("data/quantum/eliashberg")
SEEDS = ELIAS / "seeds"
OUT = Path("audit/experimental.csv")

# Sources and their unit conventions (omega_log in meV = True, K = False)
SOURCES = [
    ("data_hydrides.csv",           True,  "eliashberg_hydrides"),
    ("data_literature.csv",         True,  "eliashberg_literature"),
    ("data_calculated.csv",         True,  "eliashberg_calculated"),
    ("data_AD29.csv",               True,  "eliashberg_AD29"),
]

def read_csv_cols(path, lam_names, wlog_names, mu_names, tc_names, formula_names):
    rows = []
    with open(path, newline="") as f:
        rdr = csv.DictReader(f)
        header = rdr.fieldnames or []
        def find(names):
            for n in names:
                for h in header:
                    if h.strip().lower() == n.lower():
                        return h
            return None
        lam_c = find(lam_names)
        wl_c = find(wlog_names)
        mu_c = find(mu_names)
        tc_c = find(tc_names)
        f_c = find(formula_names)
        for r in rdr:
            try:
                lam = float(r[lam_c]); wl = float(r[wl_c])
                tc = float(r[tc_c])
                mu = float(r[mu_c]) if mu_c and r.get(mu_c) else 0.12
                if lam > 0 and wl > 0 and tc > 0:
                    rows.append({
                        "formula": r[f_c] if f_c else "",
                        "lambda": lam, "omega_log_raw": wl, "mu_star": mu,
                        "Tc_K": tc,
                    })
            except (KeyError, ValueError, TypeError):
                continue
    return rows

all_rows = []

# 1) eliashberg sources (omega_log in meV)
for fname, is_meV, source in SOURCES:
    p = ELIAS / fname
    if not p.exists():
        print(f"MISSING: {p}")
        continue
    rows = read_csv_cols(
        p,
        lam_names=["lambda"],
        wlog_names=["omega_log", "ω_log", "wlog", "omlog"],
        mu_names=["mu*", "mu_star", "mustar"],
        tc_names=["T_Eliash", "Tc", "TC"],
        formula_names=["formula", "idx", "Name"],
    )
    for r in rows:
        if is_meV:
            r["omega_log"] = r["omega_log_raw"] * 11.6045
        else:
            r["omega_log"] = r["omega_log_raw"]
        r["source"] = source
        r["source_type"] = "experiment"
        all_rows.append(r)
    print(f"{fname}: {len(rows)} rows")

# 2) seeds (omega_log already in K)
for p in sorted(SEEDS.glob("*.csv")):
    if p.name.startswith("auto_"):
        continue  # skip pdf_extract artifacts
    rows = read_csv_cols(
        p,
        lam_names=["lambda"],
        wlog_names=["omega_log"],
        mu_names=["mu_star"],
        tc_names=["Tc_K"],
        formula_names=["formula"],
    )
    for r in rows:
        r["omega_log"] = r["omega_log_raw"]  # already K
        r["source"] = f"seed:{p.stem}"
        r["source_type"] = "experiment"
        all_rows.append(r)
    print(f"{p.name}: {len(rows)} rows")

# 3) Dedupe by (formula, round(pressure, 1)) — but seeds have no pressure here.
#    Actually dedupe by (formula, lambda, round(omega_log/10))
seen = set()
deduped = []
for r in all_rows:
    key = (r["formula"], round(r["lambda"], 2), round(r["omega_log"] / 10))
    if key in seen:
        continue
    seen.add(key)
    deduped.append(r)

# 4) Write
OUT.parent.mkdir(exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[
        "formula", "lambda", "omega_log", "mu_star", "Tc_K",
        "source", "source_type",
    ])
    w.writeheader()
    for r in deduped:
        w.writerow({k: r.get(k) for k in w.fieldnames})

print(f"\nwrote {OUT}  ({len(deduped)} rows)")
print(f"lambda range: [{min(r['lambda'] for r in deduped):.2f}, "
      f"{max(r['lambda'] for r in deduped):.2f}]")
print(f"Tc range:     [{min(r['Tc_K'] for r in deduped):.1f}, "
      f"{max(r['Tc_K'] for r in deduped):.1f}] K")
