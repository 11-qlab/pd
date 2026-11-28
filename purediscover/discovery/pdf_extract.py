"""PDF table extractor for hydride superconductor papers.

Two extraction modes:
  1. Structured tables (pdfplumber.extract_tables) — used when the PDF has
     real table objects with column headers.
  2. Regex over text — used when the table is rendered as inline text like
     "lambda = 2.25, omega_log = 1444.7 K, Tc = 243 K".

Both modes return the same schema:
    {"formula": str, "pressure_GPa": float|None,
     "lambda": float, "omega_log": float, "Tc_K": float,
     "source": str, "doi": str|None, "source_type": str}

The extractor tries pdfplumber first, then falls back to a manual-seed file
if the PDF is machine-unreadable. Manual seeds live in
data/quantum/eliashberg/seeds/{paper_slug}.csv and have the exact schema.

CLI:
    python3 -m purediscover.discovery.pdf_extract --pdf paper.pdf --doi 10.xxx
"""
import argparse
import json
import re
from pathlib import Path

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False


SEED_DIR = Path("data/quantum/eliashberg/seeds")
SEED_DIR.mkdir(parents=True, exist_ok=True)


# ---------- structured table extraction ----------

def _norm_header(cell):
    if cell is None:
        return ""
    return str(cell).lower().replace(" ", "").replace("_", "").replace("-", "")


LAMBDA_ALIASES = {"lambda", "λ", "lmbda", "epc", "epcstrength"}
WLOG_ALIASES = {"ωlog", "omegalog", "wlog", "ωlogk", "wlog(k)"}
TC_ALIASES = {"tc", "tck", "tck", "tck", "tcrit", "criticaltemperature"}
FORMULA_ALIASES = {"formula", "compound", "material", "name"}
PRESSURE_ALIASES = {"pressure", "pressuregpa", "p", "pgpa"}


def _find_column(header, aliases):
    for i, h in enumerate(header):
        if _norm_header(h) in aliases:
            return i
    return None


def extract_tables(pdf_path, doi=None, source_type="unknown"):
    """Extract all rows from pdfplumber-detected tables."""
    if not HAS_PDFPLUMBER:
        raise RuntimeError("pdfplumber not installed: pip install pdfplumber")

    rows = []
    pdf_path = Path(pdf_path)
    with pdfplumber.open(pdf_path) as pdf:
        for page_i, page in enumerate(pdf.pages, 1):
            tables = page.extract_tables() or []
            for t_i, table in enumerate(tables):
                if not table or len(table) < 2:
                    continue
                header = table[0]
                i_lam = _find_column(header, LAMBDA_ALIASES)
                i_wlog = _find_column(header, WLOG_ALIASES)
                i_tc = _find_column(header, TC_ALIASES)
                i_formula = _find_column(header, FORMULA_ALIASES)
                i_pressure = _find_column(header, PRESSURE_ALIASES)
                # Table must have at least λ, ω_log, Tc columns
                if not (i_lam is not None and i_wlog is not None and i_tc is not None):
                    continue
                for row_i, row in enumerate(table[1:], 1):
                    try:
                        lam = float(row[i_lam])
                        wlog = float(row[i_wlog])
                        tc = float(row[i_tc])
                        if lam <= 0 or wlog <= 0 or tc <= 0:
                            continue
                        formula = row[i_formula] if i_formula is not None else ""
                        pressure = None
                        if i_pressure is not None:
                            try:
                                pressure = float(
                                    str(row[i_pressure]).replace("GPa", "").strip()
                                )
                            except (ValueError, TypeError):
                                pressure = None
                        rows.append({
                            "formula": str(formula).strip(),
                            "pressure_GPa": pressure,
                            "lambda": lam,
                            "omega_log": wlog,
                            "Tc_K": tc,
                            "source": f"{pdf_path.name}:p{page_i}t{t_i}r{row_i}",
                            "doi": doi,
                            "source_type": source_type,
                        })
                    except (ValueError, TypeError, IndexError):
                        continue
    return rows


# ---------- inline-text extraction (fallback) ----------

# Matches blocks like: "LaH10 (250 GPa): λ = 2.25, ω_log = 1444.7 K"
INLINE_PATTERNS = [
    # formula (P GPa): λ = X, ω_log = Y, Tc = Z
    re.compile(
        r"(?P<formula>[A-Z][A-Za-z0-9]*H\d+)\s*"
        r"\((?P<pressure>[\d.]+)\s*GPa\)\s*[:;]?\s*"
        r"[λ\\]?lambda\s*[=:]\s*(?P<lambda>[\d.]+)"
        r".{0,80}?"
        r"(?:ω_?log|w_?log|omega[_\s]?log)\s*[=:]\s*(?P<wlog>[\d.]+)"
        r"(?:.{0,80}?Tc\s*[=:]\s*(?P<tc>[\d.]+))?"
    ),
    # Table row style: "LaH10 250 2.25 1444.7 243"
    re.compile(
        r"(?P<formula>[A-Z][A-Za-z0-9]*H\d+)\s+(?P<pressure>[\d.]+)\s+"
        r"(?P<lambda>[\d.]+)\s+(?P<wlog>[\d.]+)\s+(?P<tc>[\d.]+)"
    ),
]


def extract_inline(pdf_path, doi=None, source_type="unknown"):
    """Fallback extractor for PDFs where tables are rendered as text."""
    if not HAS_PDFPLUMBER:
        raise RuntimeError("pdfplumber not installed")
    rows = []
    pdf_path = Path(pdf_path)
    with pdfplumber.open(pdf_path) as pdf:
        for page_i, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            for pattern_i, pattern in enumerate(INLINE_PATTERNS):
                for m in pattern.finditer(text):
                    try:
                        lam = float(m.group("lambda"))
                        wlog = float(m.group("wlog"))
                        tc_str = m.groupdict().get("tc")
                        tc = float(tc_str) if tc_str else None
                        if lam <= 0 or wlog <= 0:
                            continue
                        rows.append({
                            "formula": m.group("formula").strip(),
                            "pressure_GPa": float(m.group("pressure"))
                                             if m.group("pressure") else None,
                            "lambda": lam,
                            "omega_log": wlog,
                            "Tc_K": tc,
                            "source": f"{pdf_path.name}:p{page_i}:inline{pattern_i}",
                            "doi": doi,
                            "source_type": source_type,
                        })
                    except (ValueError, TypeError):
                        continue
    return rows


def load_manual_seed(slug):
    """Load a manual seed CSV if the PDF cannot be parsed."""
    path = SEED_DIR / f"{slug}.csv"
    if not path.exists():
        return []
    import csv
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                lam = float(r["lambda"])
                wlog = float(r["omega_log"])
                tc = float(r["Tc_K"]) if r.get("Tc_K", "").strip() else None
                rows.append({
                    "formula": r["formula"],
                    "pressure_GPa": float(r["pressure_GPa"])
                                    if r.get("pressure_GPa", "").strip() else None,
                    "lambda": lam, "omega_log": wlog, "Tc_K": tc,
                    "source": r.get("source", f"seed:{slug}"),
                    "doi": r.get("doi"),
                    "source_type": r.get("source_type", "seed"),
                })
            except (KeyError, ValueError):
                continue
    return rows


def extract(pdf_path, doi=None, source_type="unknown", slug=None):
    """Try table extraction, then inline, then manual seed. Returns (rows, mode)."""
    for extractor, mode in [
        (extract_tables, "tables"),
        (extract_inline, "inline"),
    ]:
        try:
            rows = extractor(pdf_path, doi=doi, source_type=source_type)
            if rows:
                return rows, mode
        except Exception as e:
            print(f"  {mode} extraction failed: {e}")
    slug = slug or Path(pdf_path).stem
    rows = load_manual_seed(slug)
    return rows, "seed" if rows else "empty"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--doi", default=None)
    ap.add_argument("--source-type", default="DFT")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows, mode = extract(args.pdf, doi=args.doi,
                         source_type=args.source_type,
                         slug=Path(args.pdf).stem)
    print(f"[extract] {args.pdf}  mode={mode}  rows={len(rows)}")
    for r in rows[:5]:
        print(f"  {r['formula']:12s}  P={r['pressure_GPa']}  "
              f"λ={r['lambda']}  ω_log={r['omega_log']}  Tc={r['Tc_K']}")

    if args.out:
        import csv
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            if rows:
                w.writeheader()
                w.writerows(rows)
        print(f"[extract] wrote {args.out}")


if __name__ == "__main__":
    main()
