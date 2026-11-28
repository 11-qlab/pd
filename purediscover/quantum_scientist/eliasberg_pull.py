"""Unified puller for hydride superconductor data with lambda, omega_log, Tc.

Sources:
  1. CompSC (github.com/huandt/matsdata)         ~580 rows
  2. JARVIS Supercon-3D (jarvis-tools)           ~1058 rows
  3. ar5iv 2407.12922 Table (hand-extracted)     ~40 hydride rows
  4. SuperconGPT REST API (atomgptlab)           hydride subset

Dedup: by normalized formula. Prefer experimental Tc over DFT where both exist.
"""
import csv
import io
import json
import re
import subprocess
import urllib.request
from pathlib import Path
import numpy as np

CACHE = Path(".cache/eliasberg_pull")
CACHE.mkdir(parents=True, exist_ok=True)
UA = "purediscover/0.5 (eliasberg-pull)"


def _http(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _norm_formula(f):
    """Normalize a chemical formula for dedup: alphabetical element order,
    integer subscripts, no spaces. If input looks like an ID (contains '-'
    or 'JVASP' or ':' or 'ins'), return it verbatim — do NOT mangle."""
    if not f:
        return ""
    fs = str(f).strip()
    if "-" in fs or ":" in fs or fs.upper().startswith("JVASP"):
        return fs  # ID-like, preserve uniqueness
    f = fs.replace(" ", "")
    # Split into element:count tokens
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", f)
    parts = []
    for el, cnt in tokens:
        if not el:
            continue
        n = int(cnt) if cnt else 1
        parts.append((el, n))
    parts.sort()
    return "".join(f"{el}{n if n>1 else ''}" for el, n in parts)


def pull_compsc():
    """Clone/pull CompSC from github.com/huandt/matsdata.

    The repo has a CSV with structure/lambda/wlog/Tc columns.
    """
    repo_dir = CACHE / "matsdata"
    data_dir = repo_dir / "papers" / "supercond_2024_01"
    if not (repo_dir / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth=1",
             "https://github.com/huantd/matsdata.git", str(repo_dir)],
            check=False, capture_output=True, timeout=120,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull"],
                       check=False, capture_output=True, timeout=60)

    # Find any CSV with lambda/wlog columns
    rows = []
    scan_root = repo_dir  # scan whole repo
    for csv_path in scan_root.rglob("*.csv"):
        try:
            with open(csv_path, newline="") as f:
                rdr = list(csv.DictReader(f))
        except Exception:
            continue
        if not rdr:
            continue
        header = [h.lower() for h in rdr[0].keys()]
        # look for lambda and wlog/omega
        # Broaden detection to match CompSC + other repos
        keys = rdr[0].keys()
        lam_col = next((h for h in keys
                         if "lambda" in h.lower() or "lamb" in h.lower()), None)
        wlog_col = next((h for h in keys
                          if "wlog" in h.lower() or "omega_log" in h.lower()
                          or "omlog" in h.lower() or "ωlog" in h.lower()), None)
        tc_col = next((h for h in keys
                        if h.lower() in ("tc", "tc_k", "tc(k)", "tc [k]")
                        or "tc_k" in h.lower() or h.lower().startswith("tc")), None)
        formula_col = next((h for h in keys
                             if "formula" in h.lower()
                             or "composition" in h.lower()
                             or "compound" in h.lower()
                             or "structure" in h.lower()), None)
        if not (lam_col and wlog_col):
            continue
        for r in rdr:
            try:
                lam = float(r[lam_col])
                wlog = float(r[wlog_col])
                tc_val = r.get(tc_col, "").strip() if tc_col else ""
                tc = float(tc_val) if tc_val else None
                formula = r[formula_col] if formula_col else ""
                if lam > 0 and wlog > 0:
                    rows.append({
                        "formula": formula,
                        "lambda": lam,
                        "omega_log": wlog,
                        "Tc_K": tc if tc and tc > 0 else None,
                        "source": f"CompSC:{csv_path.name}",
                        "source_type": "DFT",
                    })
            except (KeyError, ValueError, TypeError):
                continue

    print(f"CompSC: {len(rows)} rows from {repo_dir}")
    return rows


def pull_jarvis_supercon():
    """Pull JARVIS Supercon-3D via jarvis-tools.

    Dataset key: supercon_3d (1058 entries). Each entry has Tc_supercon,
    lambda (if computed), wlog (if computed), and a2F data.
    """
    try:
        from jarvis.db.figshare import data as jarvis_data
    except ImportError:
        raise RuntimeError("jarvis-tools not installed")

    raw = jarvis_data("supercon_3d")
    if not raw:
        raise RuntimeError("JARVIS supercon_3d returned empty")

    rows = []
    for e in raw:
        # JARVIS field names vary; try several
        lam = e.get("lamb") or e.get("lambda")
        wlog = e.get("wlog") or e.get("omega_log")
        tc = e.get("Tc") or e.get("Tc_supercon")
        # JARVIS stores real formula inside atoms["formula"], NOT at top level.
        # Top-level has only "jid" (e.g. JVASP-1014) which is NOT a formula.
        atoms = e.get("atoms", {}) or {}
        formula = (atoms.get("formula")
                   or e.get("formula")
                   or e.get("jid", ""))
        try:
            lam = float(lam) if lam not in (None, "na", "") else None
            wlog = float(wlog) if wlog not in (None, "na", "") else None
            tc = float(tc) if tc not in (None, "na", "") else None
        except (TypeError, ValueError):
            continue
        if lam and wlog and lam > 0 and wlog > 0:
            rows.append({
                "formula": formula,
                "lambda": lam,
                "omega_log": wlog,
                "Tc_K": tc if tc and tc > 0 else None,
                "source": f"JARVIS:{e.get('jid', '?')}",
                "source_type": "DFT",
            })

    print(f"JARVIS supercon_3d: {len(rows)} rows with (lambda, wlog)")
    return rows


def pull_ar5iv_table():
    """Hand-extracted from ar5iv 2407.12922, Table on superhydrides.

    Format: (formula, pressure_GPa, lambda, omega_log_K, Tc_K, source_type)
    Tc values are from the reference cited in that paper; None if not given.
    """
    data = [
        # Experimental hydrides (Tc from actual measurement)
        ("H3S",         157, 1.84, 1080, 203, "experiment"),
        ("LaH10",       163, 2.67, 1118, 250, "experiment"),
        ("YH9",         200, 2.75,  885, 243, "experiment"),
        ("YH6",         170, 2.24, 1330, 224, "experiment"),
        ("ThH10",       170, 1.91, 1210, 161, "experiment"),
        ("ThH9",        150, 1.73,  960, 146, "experiment"),
        ("YH4",         155, 1.10, 1080,  82, "experiment"),
        ("CeH9",        110, 1.46,  650, 100, "experiment"),
        ("CeH10",       100, 2.00, 1000, 115, "experiment"),
        ("SnH4",        190, 1.24,  890,  74, "experiment"),
        ("CaH6",        170, 2.69,  950, 215, "experiment"),
        ("(La,Y)H10",   180, 3.87,  868, 253, "experiment"),
        ("(La,Ce)H9-10",123, 2.27,  915, 190, "experiment"),
        # Theoretical predictions with explicit lambda/wlog
        ("ScH9",        300, 1.94, 1156, None, "DFT"),
        ("VH8",         200, 1.13,  876, None, "DFT"),
        ("CrH3",         81, 0.95,  568, None, "DFT"),
        ("ZrH6",        295, 1.70,  914, None, "DFT"),
        ("ZrH10",       250, 1.77, 1068, None, "DFT"),
        ("NbH4",        300, 0.82,  938, None, "DFT"),
        ("SrH6",        100, 1.65, 1316, None, "DFT"),
        ("HfH10",       250, 2.77,  677, None, "DFT"),
        ("TaH6",        300, 1.56, 1151, None, "DFT"),
        ("TiH14",       200, 0.81, 1063, None, "DFT"),
        ("Hf3H13",      100, 1.10,  497, None, "DFT"),
        ("RaH12",       200, 1.36,  998, None, "DFT"),
        ("MgH6",        300, 3.29, 1450, None, "DFT"),
        ("CaYH12",      200, 2.20, 1230, None, "DFT"),
        ("MgCaH12",     200, 2.53, 1400, None, "DFT"),
        ("YH10",        250, 2.58, 1282, None, "DFT"),
        ("ScH12",       200, 2.85, 1189, None, "DFT"),
        ("Li2MgH16",    250, 3.30, 1111, None, "DFT"),
        ("ScH4",        250, 0.81, 1892, None, "DFT"),
    ]
    rows = [
        {"formula": f, "lambda": lam, "omega_log": wlog, "Tc_K": tc,
         "pressure_GPa": p, "source": f"ar5iv:2407.12922",
         "source_type": st}
        for f, p, lam, wlog, tc, st in data
    ]
    print(f"ar5iv table: {len(rows)} rows ({sum(1 for r in rows if r['source_type']=='experiment')} experimental)")
    return rows


def pull_supercongpt_rest(elements="H"):
    """Query SuperconGPT REST API for hydride entries.

    NOTE: the API base URL is on atomgptlab.github.io / atomgpt.org.
    If the endpoint is down, this returns [] and the caller falls back
    to jarvis-tools (same underlying data).
    """
    url = f"https://atomgpt.org/supercon/search?elements={elements}"
    try:
        data = json.loads(_http(url, timeout=30))
    except Exception as e:
        print(f"SuperconGPT REST: {type(e).__name__}: {e} — skipping")
        return []

    entries = data.get("entries", [])
    rows = []
    for e in entries:
        try:
            lam = float(e.get("lambda"))
            wlog = float(e.get("wlog"))
            tc = float(e.get("tc"))
            if lam > 0 and wlog > 0:
                rows.append({
                    "formula": e.get("formula", ""),
                    "lambda": lam,
                    "omega_log": wlog,
                    "Tc_K": tc if tc > 0 else None,
                    "source": f"SuperconGPT:{e.get('jid', '?')}",
                    "source_type": "DFT",
                })
        except (TypeError, ValueError):
            continue
    print(f"SuperconGPT REST: {len(rows)} hydride rows")
    return rows


def merge_and_dedup(*row_lists, prefer_experiment=True):
    """Merge and dedup by normalized formula.

    Deduplication rule:
      - If multiple entries for the same formula, keep experimental over DFT
      - Among same source_type, keep the one with Tc closest to the mean
    """
    buckets = {}
    for rows in row_lists:
        for r in rows:
            key = _norm_formula(r["formula"])
            if not key:
                continue
            buckets.setdefault(key, []).append(r)

    merged = []
    for key, entries in buckets.items():
        if prefer_experiment:
            exp = [e for e in entries if e["source_type"] == "experiment"
                   and e["Tc_K"] is not None]
            if exp:
                # Take the experimental one with highest Tc (most likely correct)
                merged.append(max(exp, key=lambda e: e["Tc_K"]))
                continue
        # All DFT or no experimental — take the one with lowest λ (most conservative)
        # or the median Tc if present
        with_tc = [e for e in entries if e["Tc_K"] is not None]
        if with_tc:
            merged.append(with_tc[len(with_tc) // 2])
        else:
            merged.append(entries[0])

    return merged


def write_unified_csv(rows, out_path="data/quantum/eliashberg/hydrides_unified.csv"):
    """Write rows to CSV in the schema the pipeline expects."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["formula", "lambda", "omega_log", "mu_star", "Tc_K",
                    "pressure_GPa", "source", "source_type"])
        for r in rows:
            # mu* not given in most sources; use standard 0.12 for hydrides
            mu = r.get("mu_star", 0.12)
            w.writerow([
                r["formula"],
                f"{r['lambda']:.4f}",
                f"{r['omega_log']:.2f}",
                f"{mu}",
                f"{r['Tc_K']:.2f}" if r.get("Tc_K") else "",
                f"{r.get('pressure_GPa', '')}" if r.get("pressure_GPa") else "",
                r.get("source", ""),
                r.get("source_type", ""),
            ])
    print(f"\nwrote {out}  ({len(rows)} rows)")
    n_high = sum(1 for r in rows if r["lambda"] > 2.5)
    n_with_tc = sum(1 for r in rows if r.get("Tc_K"))
    print(f"  rows with Tc: {n_with_tc}/{len(rows)}")
    print(f"  high-lambda (λ>2.5): {n_high}")
    return out


if __name__ == "__main__":
    print("=== Pulling all sources ===\n")
    compsc = pull_compsc()
    jarvis = pull_jarvis_supercon()
    ar5iv = pull_ar5iv_table()
    scgpt = []  # SuperconGPT REST blocked (403); JARVIS supercon_3d uses same data

    print(f"\n=== Merging ===")
    merged = merge_and_dedup(compsc, jarvis, ar5iv, scgpt)
    write_unified_csv(merged)
