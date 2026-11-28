"""Programmatic data pull from Figshare, Zenodo, NIST JARVIS.

HEPData is excluded — it is a particle-physics repository, not condensed-matter.
The hydride Tc data lives in Figshare, Zenodo, and NIST JARVIS.
"""
import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

CACHE_DIR = Path(".cache") / "data_pull"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Plain descriptive UA — Figshare WAF hard-blocks browser-spoofed UAs
UA = "purediscover/0.4 (data-pull; +https://github.com/11-qlab/pd)"


def _fetch(url, timeout=120, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(url)
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {e.code}: {url}")
        except urllib.error.URLError as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"network: {e}")


def _cached(url, ext=".bin"):
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    p = CACHE_DIR / f"{key}{ext}"
    if p.exists() and p.stat().st_size > 0:
        return p.read_bytes()
    data = _fetch(url)
    p.write_bytes(data)
    return data


def _parse_csv(data, min_cols=2, target_col=None, exclude_cols=()):
    text = data.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.reader(io.StringIO("\n".join(lines)))
    rows = list(reader)
    if len(rows) < 2:
        raise ValueError(f"too few rows: {len(rows)}")
    header = [h.strip() for h in rows[0]]
    body = [r for r in rows[1:] if r and not all(c.strip() == "" for c in r)]

    numeric = []
    for j in range(len(header)):
        ok = bad = 0
        for r in body:
            if j >= len(r) or r[j].strip() == "":
                continue
            try:
                float(r[j]); ok += 1
            except Exception:
                bad += 1
        if bad == 0 and ok >= 5:
            numeric.append(j)
    if len(numeric) < min_cols:
        raise ValueError(f"only {len(numeric)} numeric cols; header={header[:8]}")

    keep = []
    for r in body:
        try:
            vals = [float(r[j]) for j in numeric if j < len(r) and r[j].strip()]
            if len(vals) == len(numeric):
                keep.append(vals)
        except Exception:
            continue
    if len(keep) < 5:
        raise ValueError(f"only {len(keep)} clean rows")

    arr = np.asarray(keep)
    col_names = [header[j] for j in numeric]

    # Explicit target column
    if target_col is not None:
        if target_col not in col_names:
            raise ValueError(
                f"target_col '{target_col}' not found; "
                f"available numeric columns: {col_names}"
            )
        target_idx = col_names.index(target_col)
        feature_idx = [i for i in range(len(col_names))
                        if i != target_idx and col_names[i] not in exclude_cols]
    else:
        # Default: last numeric column is target
        target_idx = len(col_names) - 1
        feature_idx = [i for i in range(len(col_names) - 1)
                        if col_names[i] not in exclude_cols]

    return {
        "X": arr[:, feature_idx],
        "y": arr[:, target_idx],
        "columns": [col_names[i] for i in feature_idx],
        "target": col_names[target_idx],
        "n": arr.shape[0],
    }


# ============================================================
# Figshare — the actual superconducting hydride table
# ============================================================

def pull_figshare(article_id, file_id=None, dataset_name=None):
    """Pull a Figshare dataset. Uses pyfigshare (handles WAF) or plain-UA urllib.

    WAF behaviour: browser-spoofed UAs are hard-blocked; plain descriptive UAs
    pass. pyfigshare library is the officially supported path.
    """
    # Try pyfigshare first
    try:
        from pyfigshare import Figshare
        fs = Figshare()  # anonymous OK for public articles
        meta = fs.get_article_details(int(article_id))
        files = meta.get("files", [])
        if not files:
            raise ValueError(f"no files in article {article_id}")

        target = None
        if file_id:
            for f in files:
                if int(f.get("id", 0)) == int(file_id):
                    target = f; break
            if not target:
                raise FileNotFoundError(f"file {file_id} not in {article_id}")
        else:
            for f in files:
                if f["name"].lower().endswith(".csv"):
                    target = f; break
            if not target:
                target = files[0]

        data = fs.download_file(target["id"])
        if isinstance(data, (bytes, bytearray)):
            raw = bytes(data)
        else:
            with open(data, "rb") as fh:
                raw = fh.read()

        parsed = _parse_csv(raw)
        name = dataset_name or f"figshare_{article_id}_{target['name']}"
        return {
            "name": name,
            "X": parsed["X"], "y": parsed["y"],
            "columns": parsed["columns"], "target": parsed["target"],
            "source": f"figshare:{article_id}:{target['id']}",
            "n": parsed["n"],
            "provenance": {
                "dataset": name, "figshare_article": str(article_id),
                "file_id": str(target["id"]), "file_name": target["name"],
                "backend": "pyfigshare",
            },
        }
    except ImportError:
        pass  # fall through to urllib
    except Exception as e:
        # pyfigshare failed too — try plain-UA urllib before giving up
        print(f"  pyfigshare failed ({type(e).__name__}: {e}); trying urllib")

    # Fallback: urllib with plain descriptive UA
    meta_url = f"https://api.figshare.com/v2/articles/{article_id}"
    meta = json.loads(_cached(meta_url, ext=".json"))
    files = meta.get("files", [])
    if not files:
        raise ValueError(f"no files in article {article_id}")

    target = None
    if file_id:
        for f in files:
            if int(f.get("id", 0)) == int(file_id):
                target = f; break
        if not target:
            raise FileNotFoundError(f"file {file_id} not in {article_id}")
    else:
        for f in files:
            if f["name"].lower().endswith(".csv"):
                target = f; break
        if not target:
            target = files[0]

    download_url = target.get("download_url")
    if not download_url:
        raise ValueError(f"no download_url for {target['name']}")

    data = _cached(download_url, ext=".csv")
    parsed = _parse_csv(data)
    name = dataset_name or f"figshare_{article_id}_{target['name']}"
    return {
        "name": name,
        "X": parsed["X"], "y": parsed["y"],
        "columns": parsed["columns"], "target": parsed["target"],
        "source": download_url, "n": parsed["n"],
        "provenance": {
            "dataset": name, "figshare_article": str(article_id),
            "file_id": str(target["id"]), "file_name": target["name"],
            "backend": "urllib_plain_ua",
        },
    }


def pull_figshare_hydrides(article_id=28856786, file_id=56557823,
                            dataset_name=None):
    """Figshare superconducting hydride table with correct schema.

    Features: NET, Molecularityindex, HDOSrat, Hfraction, Pressure
    Target:   Tc(K), filtered to Tc > 0
    Excluded: Id (row index, not a feature)
    """
    meta_url = f"https://api.figshare.com/v2/articles/{article_id}"
    meta = json.loads(_cached(meta_url, ext=".json"))
    files = meta.get("files", [])
    target = None
    for f in files:
        if int(f.get("id", 0)) == int(file_id):
            target = f
            break
    if not target:
        target = files[0]

    download_url = target.get("download_url")
    if not download_url:
        raise ValueError(f"no download_url for file {file_id}")

    data = _cached(download_url, ext=".csv")

    parsed = _parse_csv(
        data,
        target_col="Tc(K)",
        exclude_cols=("Id",),
    )

    # FILTER: keep only Tc > 0 (real superconductors)
    mask = parsed["y"] > 0
    X_filtered = parsed["X"][mask]
    y_filtered = parsed["y"][mask]
    n_filtered = int(mask.sum())

    if n_filtered < 5:
        raise ValueError(
            f"after Tc>0 filter only {n_filtered} rows remain"
        )

    name = dataset_name or "hydrides_figshare"
    return {
        "name": name,
        "X": X_filtered,
        "y": y_filtered,
        "columns": parsed["columns"],
        "target": parsed["target"],
        "source": download_url,
        "n": n_filtered,
        "provenance": {
            "dataset": name,
            "figshare_article": str(article_id),
            "file_id": str(file_id),
            "file_name": target["name"],
            "n_before_filter": int(parsed["n"]),
            "n_after_filter": n_filtered,
            "filter": "Tc > 0",
        },
    }



def pull_zenodo(record_id, filename=None, dataset_name=None, max_mb=200):
    """Pull a CSV from Zenodo with size guard and streaming."""
    meta_url = f"https://zenodo.org/api/records/{record_id}"
    meta = json.loads(_cached(meta_url, ext=".json"))

    files = meta.get("files", [])
    if not files:
        raise ValueError(f"Zenodo {record_id} has no files")

    target = None
    if filename:
        for f in files:
            if f.get("key") == filename:
                target = f
                break
        if not target:
            raise FileNotFoundError(f"file {filename} not in {record_id}; "
                                    f"available: {[f['key'] for f in files]}")
    else:
        for f in files:
            if f.get("key", "").lower().endswith(".csv"):
                target = f
                break
        if not target:
            target = files[0]

    filesize = target.get("size", 0)
    if filesize and filesize > max_mb * 1_000_000:
        raise ValueError(f"file {target['key']} is {filesize/1e6:.0f} MB > {max_mb} MB limit")

    file_url = target["links"]["self"]
    data = _cached(file_url, ext=Path(target["key"]).suffix or ".bin")

    if not target["key"].lower().endswith(".csv"):
        raise ValueError(f"Zenodo file {target['key']} is not CSV — write custom parser")

    parsed = _parse_csv(data)
    name = dataset_name or f"zenodo_{record_id}_{target['key']}"
    return {
        "name": name,
        "X": parsed["X"], "y": parsed["y"],
        "columns": parsed["columns"], "target": parsed["target"],
        "source": file_url, "n": parsed["n"],
        "provenance": {
            "dataset": name, "zenodo_record": str(record_id),
            "filename": target["key"], "url": file_url,
        },
    }


# ============================================================
# NIST JARVIS — DFT hydride Tc
# ============================================================


def _is_hydride(formula):
    """Detect hydride formulas. 'H' must NOT be followed by a lowercase
    letter (which would make it Hf, Hg, Ho, Hs, He, etc.)."""
    import re
    return bool(re.search(r"H(?![a-z])", formula))


def pull_nist_jarvis_hydride(dataset_name=None, hydride_only=True):
    """Pull JARVIS-DFT 3D data with superconducting Tc via jarvis-tools.

    Uses the official package (pip install jarvis-tools). Downloads dft_3d
    (~76K materials), filters rows with non-null Tc_supercon, optionally
    restricts to hydride formulas (containing 'H').

    Features returned: (formula_energy, optb88vdw_bandgap, mbj_bandgap,
    density, nat) — numeric descriptors available in dft_3d. Target: Tc.
    """
    try:
        from jarvis.db.figshare import data as jarvis_data
    except ImportError:
        raise RuntimeError("jarvis-tools not installed: pip install jarvis-tools")

    raw = jarvis_data("dft_3d")
    if not raw:
        raise RuntimeError("jarvis-tools returned empty dft_3d")

    feature_keys = [
        "formula_energy", "optb88vdw_bandgap", "mbj_bandgap",
        "density", "nat", "volume",
    ]

    X, y, formulas = [], [], []
    for entry in raw:
        tc = entry.get("Tc_supercon")
        if tc is None or tc == "na":
            continue
        try:
            tc_val = float(tc)
        except (TypeError, ValueError):
            continue
        if tc_val <= 0:
            continue

        formula = entry.get("formula", "") or ""
        if hydride_only and not _is_hydride(formula):
            continue

        feat = []
        ok = True
        for k in feature_keys:
            v = entry.get(k)
            if v is None or v == "na":
                feat.append(0.0)
            else:
                try:
                    feat.append(float(v))
                except (TypeError, ValueError):
                    feat.append(0.0)
        if ok:
            X.append(feat)
            y.append(tc_val)
            formulas.append(formula)

    if len(y) < 5:
        raise ValueError(
            f"only {len(y)} valid rows after filtering "
            f"(hydride_only={hydride_only})"
        )

    arr = np.asarray(X, dtype=float)
    name = dataset_name or ("nist_jarvis_hydride_tc" if hydride_only else "nist_jarvis_supercon_tc")
    return {
        "name": name,
        "X": arr,
        "y": np.asarray(y, dtype=float),
        "columns": feature_keys,
        "target": "Tc_supercon",
        "formulas": formulas,
        "source": "jarvis-tools:dft_3d",
        "n": len(y),
        "provenance": {
            "dataset": name, "source": "NIST JARVIS dft_3d via jarvis-tools",
            "n_total_materials": len(raw),
            "n_superconducting": len(y),
            "hydride_only": hydride_only,
        },
    }


def load_high_lambda_hydrides(path="data/quantum/eliashberg/data_high_lambda.csv"):
    """Load the manually curated high-lambda (lambda > 2.5) hydride table.

    Fills the gap that the agenda has flagged on every pass:
    hydrides_real has only 4 rows at lambda > 2.5, so any interaction
    term in the McMillan family is identified by those 4 rows.
    """
    import csv as _csv
    from pathlib import Path as _Path
    import numpy as _np

    p = _Path(path)
    if not p.exists():
        # try relative to project root
        alt = _Path.cwd() / path
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(
                f"{path} not found. Run the CSV writer first."
            )

    X, y, formulas, sources = [], [], [], []
    with open(p) as f:
        for r in _csv.DictReader(f):
            try:
                lam = float(r["lambda"])
                if lam <= 2.5:
                    continue
                X.append([
                    lam,
                    float(r["omega_log"]),
                    float(r["mu_star"]),
                ])
                y.append(float(r["Tc_K"]))
                formulas.append(r.get("formula", ""))
                sources.append(r.get("source", ""))
            except (KeyError, ValueError):
                continue

    if len(y) < 3:
        raise ValueError(
            f"only {len(y)} rows in {path}; need at least 3 for CV"
        )

    return {
        "X": _np.asarray(X),
        "y": _np.asarray(y),
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": "Tc_K",
        "formulas": formulas,
        "n": len(y),
        "source": str(p),
        "provenance": {
            "dataset": "high_lambda_hydrides",
            "path": str(p),
            "sources": list(set(s for s in sources if s)),
            "n_rows": len(y),
            "lambda_min": float(min(r[0] for r in X)),
            "lambda_max": float(max(r[0] for r in X)),
        },
    }


def load_wrona_composition(path="data/quantum/eliashberg/wrona_composition.csv"):
    """Wrona et al. 2024 binary-hydride composition dataset.

    592 hydride entries with electron-phonon coupling (EPC = lambda),
    hydrogen fraction, composition ratio, and Tc(K).

    Does NOT have omega_log or mu_star, so McMillan-family methods will
    be skipped by the feature check. Only power_3var, power_5var, and
    LLM-proposed forms run on this dataset.
    """
    import csv as _csv
    from pathlib import Path as _Path
    import numpy as _np

    p = _Path(path)
    if not p.exists():
        alt = _Path.cwd() / path
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(f"{path} not found")

    X, y, formulas = [], [], []
    with open(p) as f:
        for r in _csv.DictReader(f):
            try:
                lam = float(r["lambda"])
                hfrac = float(r["H_fraction"])
                xfrac = float(r["X_fraction"])
                tc = float(r["Tc_K"])
                if lam > 0 and tc > 0:
                    X.append([lam, hfrac, xfrac])
                    y.append(tc)
                    formulas.append(r.get("formula", ""))
            except (KeyError, ValueError):
                continue

    if len(y) < 5:
        raise ValueError(f"only {len(y)} valid rows")

    return {
        "X": _np.asarray(X),
        "y": _np.asarray(y),
        "columns": ["lambda", "H_fraction", "X_fraction"],
        "target": "Tc_K",
        "formulas": formulas,
        "n": len(y),
        "source": str(p),
        "provenance": {
            "dataset": "wrona_composition",
            "path": str(p),
            "citation": "Wrona, Niegodajew, Durajski, Mater. Today Phys. 2024",
            "doi": "10.1016/j.mtphys.2024.101499",
            "n_rows": len(y),
        },
    }


def load_hydrides_unified(path="data/quantum/eliashberg/hydrides_unified.csv"):
    """Unified hydride table (ar5iv + JARVIS + CompSC where available).
    Only returns rows that have both (lambda, omega_log, Tc)."""
    import csv as _csv
    from pathlib import Path as _Path
    import numpy as _np

    p = _Path(path)
    if not p.exists():
        alt = _Path.cwd() / path
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(path)

    X, y, formulas = [], [], []
    with open(p) as f:
        for r in _csv.DictReader(f):
            try:
                lam = float(r["lambda"])
                wlog = float(r["omega_log"])
                tc_str = r.get("Tc_K", "").strip()
                if not tc_str:
                    continue
                tc = float(tc_str)
                if lam > 0 and wlog > 0 and tc > 0:
                    mu = float(r.get("mu_star", 0.12) or 0.12)
                    X.append([lam, wlog, mu])
                    y.append(tc)
                    formulas.append(r.get("formula", ""))
            except (KeyError, ValueError):
                continue

    if len(y) < 3:
        raise ValueError(f"only {len(y)} rows with Tc")

    return {
        "X": _np.asarray(X),
        "y": _np.asarray(y),
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": "Tc_K",
        "formulas": formulas,
        "n": len(y),
        "source": str(p),
        "provenance": {"dataset": "hydrides_unified", "path": str(p),
                        "n_rows": len(y)},
    }


def load_hydrides_segregated(kind="experimental",
                             base="data/quantum/eliashberg"):
    """Load either experimental-only or DFT-only hydride subset."""
    import csv as _csv
    from pathlib import Path as _Path
    import numpy as _np

    fname = "hydrides_experimental_only.csv" if kind == "experimental" else "hydrides_dft_only.csv"
    p = _Path(base) / fname
    if not p.exists():
        alt = _Path.cwd() / base / fname
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(p)

    X, y, formulas = [], [], []
    with open(p) as f:
        for r in _csv.DictReader(f):
            try:
                lam = float(r["lambda"])
                wlog = float(r["omega_log"])
                tc_str = r.get("Tc_K", "").strip()
                if not tc_str:
                    continue
                tc = float(tc_str)
                if lam > 0 and wlog > 0 and tc > 0:
                    mu = float(r.get("mu_star", 0.12) or 0.12)
                    X.append([lam, wlog, mu])
                    y.append(tc)
                    formulas.append(r.get("formula", ""))
            except (KeyError, ValueError):
                continue

    if len(y) < 3:
        raise ValueError(f"only {len(y)} rows with Tc in {kind}")

    return {
        "X": _np.asarray(X), "y": _np.asarray(y),
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": "Tc_K", "formulas": formulas, "n": len(y),
        "source": str(p),
        "provenance": {"dataset": f"hydrides_{kind}", "path": str(p)},
    }


def load_hydrides_experimental_verified(
    path="data/quantum/eliashberg/hydrides_experimental_verified.csv",
):
    """Verified experimental hydride dataset extracted from Semenok 2025
    Table S1-S4 (Adv. Mater. 2025), which aggregates λ, ω_log, and
    experimental Tc from the primary papers.

    All rows have:
      - source_type = "experiment"  (Tc is measured)
      - λ and ω_log from DFT calculations at the reported pressure
    """
    import csv as _csv
    from pathlib import Path as _Path
    import numpy as _np

    p = _Path(path)
    if not p.exists():
        alt = _Path.cwd() / path
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(path)

    X, y, formulas = [], [], []
    with open(p) as f:
        for r in _csv.DictReader(f):
            try:
                lam = float(r["lambda"])
                wlog = float(r["omega_log"])
                tc = float(r["Tc_K"])
                if lam > 0 and wlog > 0 and tc > 0:
                    X.append([lam, wlog, 0.12])
                    y.append(tc)
                    formulas.append(r["formula"])
            except (KeyError, ValueError):
                continue

    if len(y) < 5:
        raise ValueError(f"only {len(y)} valid rows")

    return {
        "X": _np.asarray(X),
        "y": _np.asarray(y),
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": "Tc_K",
        "formulas": formulas,
        "n": len(y),
        "source": str(p),
        "provenance": {
            "dataset": "hydrides_experimental_verified",
            "path": str(p),
            "n_rows": len(y),
            "source_paper": "Semenok et al. 2025 Adv. Mater. (Table S3-S4)",
        },
    }


def load_generic_hydride_csv(path):
    """Load a 5-column hydride CSV (formula, pressure, lambda, omega_log, Tc)."""
    import csv as _csv
    from pathlib import Path as _Path
    import numpy as _np
    p = _Path(path)
    if not p.exists():
        alt = _Path.cwd() / path
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(path)
    X, y, formulas = [], [], []
    with open(p) as f:
        for r in _csv.DictReader(f):
            try:
                lam = float(r["lambda"])
                wlog = float(r["omega_log"])
                tc = float(r["Tc_K"])
                if lam > 0 and wlog > 0 and tc > 0:
                    X.append([lam, wlog, 0.12])
                    y.append(tc)
                    formulas.append(r["formula"])
            except (KeyError, ValueError):
                continue
    return {
        "X": _np.asarray(X), "y": _np.asarray(y),
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": "Tc_K", "formulas": formulas, "n": len(y),
        "source": str(p),
        "provenance": {"dataset": "generic", "path": str(p)},
    }
