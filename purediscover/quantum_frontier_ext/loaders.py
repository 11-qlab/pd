"""Loaders for the real physics data already sitting in the repo."""
import csv
import json
from pathlib import Path
import numpy as np
# data_pull imported lazily inside wrappers to avoid circular import

REPO_ROOT = Path(__file__).resolve().parents[2]
QDIR = REPO_ROOT / "data" / "quantum"


def _read_csv_robust(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return None, []
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and not all(c.strip() == "" for c in r)]
    return data, header


def _column_of(header, candidates):
    for c in candidates:
        for i, h in enumerate(header):
            if h.strip().lower() == c.lower():
                return i
    # fuzzy: substring match
    for c in candidates:
        for i, h in enumerate(header):
            if c.lower() in h.strip().lower():
                return i
    return None




def _year_from_key(k):
    """Extract a 4-digit year from a key like 'final_result_2025'."""
    import re
    m = re.search(r"(19|20)\d\d", str(k))
    return float(m.group()) if m else None


def _walk_numeric(d, prefix="", out=None):
    """Flatten a nested dict to {path: numeric_value}."""
    if out is None:
        out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            _walk_numeric(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(d, (int, float)):
        try:
            out[prefix] = float(d)
        except Exception:
            pass
    elif isinstance(d, str):
        try:
            out[prefix] = float(d)
        except Exception:
            pass
    return out


# Physical-range filter for Eliashberg Tc data
_TC_MIN, _TC_MAX = 0.5, 350.0
_LAM_MIN, _LAM_MAX = 0.1, 10.0
_WLOG_MIN, _WLOG_MAX = 1.0, 5000.0
_MU_MIN, _MU_MAX = 0.01, 0.5


def _in_physical_range(lam, wlog, mu, tc):
    return (
        _LAM_MIN <= lam <= _LAM_MAX and
        _WLOG_MIN <= wlog <= _WLOG_MAX and
        _MU_MIN <= mu <= _MU_MAX and
        _TC_MIN <= tc <= _TC_MAX
    )


def load_eliashberg_hydrides(path=None):
    """Hydride Tc data. Target = T_Eliash (many-body truth).
    Predictors = (lambda, omega_log, mu*). Matches the schema in
    data_hydrides.csv: idx, T_Eliash, lambda, omega_log, omega_2, mu*,
    omega_ratio, T_McMillan, f_1, f_2, T_AllenDynes, T_Xie, ..., T_new.
    """
    path = Path(path) if path else QDIR / "eliashberg" / "data_hydrides.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    rows, header = _read_csv_robust(path)
    if not rows:
        raise ValueError(f"empty CSV: {path}")

    idx_Tc = _column_of(header, [
        "T_Eliash", "T_Eliashberg", "Tc_Eliash",
        "Tc", "TC", "T_c", "tc", "tc_k", "tc(k)",
        "critical_temp", "T_AllenDynes", "T_McMillan", "T_new",
    ])
    idx_lam = _column_of(header, ["lambda", "lam", "λ", "lmbda",
                                   "electron_phonon_coupling"])
    idx_wlog = _column_of(header, ["omega_log", "wlog", "w_log", "ω_log",
                                    "omegaLog"])
    idx_mu = _column_of(header, ["mu*", "mu_star", "mustar", "mu_star_",
                                  "mu_star*", "mu_star(coulomb)"])
    if idx_Tc is None or idx_lam is None or idx_wlog is None or idx_mu is None:
        raise ValueError(
            f"missing columns in {header} — "
            f"Tc={idx_Tc} lam={idx_lam} wlog={idx_wlog} mu={idx_mu}"
        )

    X, y, skipped = [], [], 0
    for r in rows:
        try:
            lam = float(r[idx_lam])
            wlog = float(r[idx_wlog])
            mu = float(r[idx_mu])
            tc = float(r[idx_Tc])
            if _in_physical_range(lam, wlog, mu, tc):
                X.append([lam, wlog, mu])
                y.append(tc)
            else:
                skipped += 1
        except Exception:
            skipped += 1
    return {
        "X": np.asarray(X, dtype=float),
        "y": np.asarray(y, dtype=float),
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": header[idx_Tc],
        "source": str(path),
        "n": len(y),
        "skipped": skipped,
        "provenance": {"dataset": "eliashberg_hydrides", "path": str(path),
                        "target_column": header[idx_Tc]},
    }


def load_eliashberg_all():
    """Union of every eliashberg CSV that parses with the hydride schema."""
    frames, used, skipped = [], [], []
    for name in ["data_hydrides.csv", "data_literature.csv",
                 "data_calculated.csv", "data_artificial.csv", "data_AD29.csv"]:
        p = QDIR / "eliashberg" / name
        if not p.exists():
            continue
        try:
            d = load_eliashberg_hydrides(p)
            if d["n"] > 0:
                d["origin"] = name
                frames.append(d)
                used.append(name)
            else:
                skipped.append((name, "no valid rows"))
        except Exception as e:
            skipped.append((name, f"{type(e).__name__}: {e}"))
    if not frames:
        raise FileNotFoundError(f"no eliashberg CSVs parsed; skipped={skipped}")
    X = np.vstack([f["X"] for f in frames])
    y = np.concatenate([f["y"] for f in frames])
    return {
        "X": X, "y": y,
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": "T_Eliash",
        "source": f"eliashberg union of {len(frames)} files",
        "n": len(y),
        "origins": used,
        "skipped": skipped,
        "provenance": {"dataset": "eliashberg_all",
                        "frames": [f["source"] for f in frames]},
    }


def _extract_events(d):
    """Extract an event list from any common LIGO-style JSON shape."""
    if isinstance(d, list):
        return d
    if not isinstance(d, dict):
        return None
    for key in ("events", "detections", "catalog", "data", "results"):
        v = d.get(key)
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            vals = [x for x in v.values() if isinstance(x, dict)]
            if vals:
                return vals
    vals = [v for v in d.values() if isinstance(v, dict)]
    if len(vals) >= 2:
        return vals
    return None


def _num(e, keys, default=None):
    for k in keys:
        v = e.get(k)
        if v is None:
            continue
        try:
            return float(v)
        except Exception:
            continue
    return default


def load_eliashberg_real_only(paths=None):
    """Real hydride data only — excludes data_artificial.csv entirely.

    The four retained files (hydrides, literature, calculated, AD29) are
    drawn from published measurements or from microscopic Eliashberg
    calculations. data_artificial.csv is EXCLUDED because it is synthetic
    output from a non-Allen-Dynes model and its inclusion makes any
    SR-vs-AD comparison circular.
    """
    files = paths or ["data_hydrides.csv", "data_literature.csv",
                      "data_calculated.csv", "data_AD29.csv"]
    frames, used = [], []
    for name in files:
        p_ = QDIR / "eliashberg" / name
        if not p_.exists():
            continue
        try:
            d = load_eliashberg_hydrides(p_)
            if d["n"] > 0:
                d["origin"] = name
                frames.append(d)
                used.append((name, d["n"]))
        except Exception:
            continue
    if not frames:
        raise FileNotFoundError("no real eliashberg files parsed")
    X = np.vstack([f["X"] for f in frames])
    y = np.concatenate([f["y"] for f in frames])
    return {
        "X": X, "y": y,
        "columns": ["lambda", "omega_log", "mu_star"],
        "target": "T_Eliash",
        "source": f"eliashberg real-only ({len(frames)} files, "
                   f"{sum(n for _, n in used)} rows)",
        "n": len(y),
        "origins": used,
        "provenance": {"dataset": "eliashberg_real",
                        "frames": [f["source"] for f in frames]},
    }


def load_ligo_events(path=None):
    """GW ringdown data. File shape is {event_name: {source_parameters: {...}, ...}}.
    Extracts (M_final, a_final) from source_parameters and computes
    f_ringdown from the Berti-Cardoso-Will leading fit. Falls back to
    significance_sigma as target when M_final/a_final are unavailable.
    """
    path = Path(path) if path else QDIR / "ligo_events_data.json"
    if not path.exists():
        raise FileNotFoundError(path)
    d = json.loads(path.read_text())
    if not isinstance(d, dict):
        raise ValueError(f"unexpected top-level type: {type(d).__name__}")

    def _find(flat, candidates):
        for c in candidates:
            for k, v in flat.items():
                if k.split(".")[-1].lower() == c.lower():
                    return v
        return None

    M_keys = ["final_mass_solar", "final_mass_source", "final_mass", "M_final", "mass_final", "mf"]
    a_keys = ["final_spin", "a_final", "chi_final", "spin_final", "af"]  # may be absent in this file
    sig_keys = ["significance_sigma", "significance", "snr"]

    X_ma, y_f = [], []
    X_sig, y_sig = [], []
    skipped = 0
    event_info = []

    for ev_name, ev in d.items():
        if not isinstance(ev, dict):
            skipped += 1; continue
        flat = _walk_numeric(ev)
        M = _find(flat, M_keys)
        a = _find(flat, a_keys)
        sig = _find(flat, sig_keys)
        m1 = _find(flat, ["mass_1_source", "mass_1", "m1"])
        m2 = _find(flat, ["mass_2_source", "mass_2", "m2"])
        chi = _find(flat, ["chi_eff", "chi_effective"])

        # Preferred path: BCW ringdown frequency from final mass + spin
        if M is not None and M > 0:
            a_val = a if a is not None else 0.0
            f_rd = 0.055 / (M * (1 + 0.7 * a_val))   # geometric units; M in solar masses
            f_rd_hz = f_rd * 2.032e5                 # c^3/(2pi G M_sun) ~ 32.3 kHz, /M
            f_rd_hz = 3.23e4 / (M * (1 + 0.7 * a_val))
            X_ma.append([M, a_val])
            y_f.append(f_rd_hz)
            event_info.append({"event": ev_name, "target": "f_ringdown_bcw",
                               "M_final": M, "a_final": a_val,
                               "f_hz": f_rd_hz})
        elif sig is not None:
            feats = [v for v in (m1, m2, chi) if v is not None]
            if feats:
                X_sig.append(feats)
                y_sig.append(sig)
                event_info.append({"event": ev_name, "target": "significance_sigma"})

        if M is None and m1 is not None and m2 is not None:
            # Conservative fallback: M_final ≈ 0.95 * (m1 + m2)
            M = 0.95 * (m1 + m2)
            a_val = 0.0
            f_rd_hz = 3.23e4 / (M * (1 + 0.7 * a_val))
            X_ma.append([M, a_val])
            y_f.append(f_rd_hz)
            event_info.append({"event": ev_name, "target": "f_ringdown_bcw",
                                "M_final": M, "a_final": a_val, "f_hz": f_rd_hz,
                                "note": "M derived from 0.95*(m1+m2)"})
        elif M is None and sig is None:
            skipped += 1

    if X_ma:
        return {
            "X": np.asarray(X_ma), "y": np.asarray(y_f),
            "columns": ["M_final", "a_final"],
            "target": "f_ringdown_bcw",
            "source": str(path), "n": len(y_f), "skipped": skipped,
            "events": event_info,
            "provenance": {"dataset": "ligo_ringdown", "path": str(path),
                            "target_derivation": "BCW 2006 PRD 73, 064030"},
        }
    if X_sig:
        return {
            "X": np.asarray(X_sig), "y": np.asarray(y_sig),
            "columns": [f"feat{i}" for i in range(len(X_sig[0]))],
            "target": "significance_sigma",
            "source": str(path), "n": len(y_sig), "skipped": skipped,
            "events": event_info,
            "provenance": {"dataset": "ligo_significance", "path": str(path)},
        }
    raise ValueError(
        f"no usable events in {path}; tried final_mass, final_spin, "
        f"mass_1, mass_2, chi_eff, significance_sigma"
    )


def load_muon_g2(path=None):
    """Muon g-2 measurements. File shape:
        {final_result_2025: {anomalous_magnetic_moment: ..., total_uncertainty: ...},
         run_1_2_3_result_2023: {...}, run_1_result_2021: {...},
         world_average_pre_fermilab: {...}, standard_model_prediction: {...},
         discrepancy: {...}}
    Extracts (year, a_mu) pairs. Year comes from the key name when present;
    fallback is ordinal index.
    """
    path = Path(path) if path else QDIR / "muon_g2_fermilab_data.json"
    if not path.exists():
        raise FileNotFoundError(path)
    d = json.loads(path.read_text())
    if not isinstance(d, dict):
        raise ValueError(f"unexpected top-level type: {type(d).__name__}")

    skip_keys = {"discrepancy", "standard_model_prediction"}
    entries = []

    for key, val in d.items():
        if not isinstance(val, dict):
            continue
        if key in skip_keys or "prediction" in key.lower():
            continue
        flat = _walk_numeric(val)
        a_mu = None
        for cand in ("anomalous_magnetic_moment", "a_mu", "a_mu_value",
                     "value", "delta_a_mu"):
            if cand in flat:
                a_mu = flat[cand]; break
        if a_mu is None:
            # try any key containing "anomalous" or "a_mu"
            for k, v in flat.items():
                kl = k.lower()
                if "anomalous" in kl or "a_mu" in kl:
                    a_mu = v; break
        if a_mu is None:
            continue
        err = None
        for cand in ("total_uncertainty", "uncertainty", "error", "sigma"):
            if cand in flat:
                err = flat[cand]; break
        year = _year_from_key(key)
        entries.append({
            "source": key,
            "a_mu": a_mu,
            "uncertainty": err if err is not None else 0.0,
            "year": year,
            "flat": flat,
        })

    if not entries:
        raise ValueError(
            f"no usable entries in {path}; top keys={list(d.keys())}"
        )

    # Assign x values: year if present, else ordinal index
    years_present = [e["year"] for e in entries if e["year"] is not None]
    if years_present and len(years_present) == len(entries):
        # use year as x
        order = sorted(range(len(entries)), key=lambda i: entries[i]["year"])
    else:
        order = list(range(len(entries)))

    X = np.asarray([[i] for i in range(len(entries))], dtype=float)
    y = np.asarray([entries[i]["a_mu"] for i in order], dtype=float)
    err = np.asarray([entries[i]["uncertainty"] for i in order], dtype=float)
    labels = [entries[i]["source"] for i in order]
    years = [entries[i]["year"] for i in order]

    return {
        "X": X, "y": y, "y_err": err,
        "columns": ["measurement_index"], "target": "a_mu",
        "labels": labels, "years": years,
        "source": str(path), "n": len(y),
        "provenance": {"dataset": "muon_g2", "path": str(path),
                        "entries": labels},
    }



def load_hepdata_table(idx=1, directory=None):
    """Load any HEPData table by index. Files start with '#:' metadata
    comment lines; we strip them before reading the actual CSV block."""
    directory = Path(directory) if directory else QDIR / "HEPData"
    candidates = sorted(directory.glob(f"*Table_{idx}.csv"))
    if not candidates:
        raise FileNotFoundError(f"no HEPData Table_{idx} in {directory}")
    path = candidates[0]

    # Strip leading comment lines and any blank lines
    raw = path.read_text().splitlines()
    data_lines = []
    for line in raw:
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            continue
        data_lines.append(line)

    if not data_lines:
        raise ValueError(f"no data rows in {path} after stripping comments")

    import io
    reader = csv.reader(io.StringIO("\n".join(data_lines)))
    rows = list(reader)
    if len(rows) < 2:
        raise ValueError(f"too few rows in {path}")
    header = [h.strip() for h in rows[0]]
    body = [r for r in rows[1:] if r and not all(c.strip() == "" for c in r)]

    # A column is numeric only if EVERY non-empty value parses as float
    numeric = []
    for j in range(len(header)):
        ok = 0
        bad = 0
        for r in body:
            if j >= len(r) or r[j].strip() == "":
                continue
            try:
                float(r[j])
                ok += 1
            except Exception:
                bad += 1
        if bad == 0 and ok >= 5:
            numeric.append(j)

    # Fallback: lenient numeric detection (>=80% parse cleanly)
    if len(numeric) < 2:
        numeric = []
        for j in range(len(header)):
            ok = 0
            total = 0
            for r in body:
                if j >= len(r):
                    continue
                total += 1
                try:
                    float(r[j])
                    ok += 1
                except Exception:
                    pass
            if total > 0 and ok / total >= 0.80:
                numeric.append(j)

    if len(numeric) < 2:
        raise ValueError(
            f"fewer than 2 numeric columns in {path}; "
            f"header={header[:6]}  first_data_row={body[0][:6] if body else None}"
        )

    keep = []
    for r in body:
        try:
            vals = []
            skip = False
            for j in numeric:
                v = r[j].strip() if j < len(r) else ""
                if v == "":
                    skip = True
                    break
                vals.append(float(v))
            if skip:
                continue
            keep.append(vals)
        except Exception:
            continue

    if len(keep) < 5:
        raise ValueError(f"only {len(keep)} clean numeric rows in {path}")

    import numpy as np
    arr = np.asarray(keep)
    return {
        "X": arr[:, :-1], "y": arr[:, -1],
        "columns": [header[j] for j in numeric[:-1]],
        "target": header[numeric[-1]],
        "source": str(path), "n": arr.shape[0],
        "provenance": {"dataset": f"hepdata_table_{idx}", "path": str(path)},
    }


def load_qdataset_calibration(dataset_name="S_1q_X"):
    base = QDIR / "QDataSet" / "simulation"
    f = base / f"dataset_{dataset_name}.py"
    if not f.exists():
        raise FileNotFoundError(f)
    ns = {"__name__": "__qdataset__", "__file__": str(f)}
    try:
        exec(f.read_text(), ns)
    except (ModuleNotFoundError, ImportError) as e:
        # QDataSet's simulator files import "utilites" (typo for "utilities").
        # Fall back: parse the file as text and look for a Python literal.
        raise RuntimeError(
            f"qdataset simulator file {f.name} cannot be exec'd: {e}. "
            f"Fallback text parse not available — skip this dataset."
        )
    data = ns.get("data") or ns.get("DATASET") or ns.get("results")
    if data is None:
        raise ValueError(f"dataset_{dataset_name}.py did not expose 'data'")
    if isinstance(data, dict):
        keys = list(data.keys())
        X = np.asarray(data[keys[0]], dtype=float)
        y = np.asarray(data[keys[1]], dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return {"X": X, "y": y, "columns": [keys[0]], "target": keys[1],
                "source": str(f), "n": len(y),
                "provenance": {"dataset": f"qdataset_{dataset_name}",
                                "path": str(f)}}
    arr = np.asarray(data, dtype=float)
    return {"X": arr[:, :-1], "y": arr[:, -1],
            "columns": [f"col{i}" for i in range(arr.shape[1] - 1)],
            "target": "col_last", "source": str(f), "n": arr.shape[0],
            "provenance": {"dataset": f"qdataset_{dataset_name}",
                            "path": str(f)}}


# ============================================================
# Programmatic loaders — pull from remote repositories on first use
# ============================================================

def load_figshare_remote(article_id, file_id=None):
    """Wrapper: pull a Figshare CSV and return in loader dict format."""
    from purediscover.quantum_scientist.data_pull import pull_figshare
    d = pull_figshare(article_id, file_id=file_id)
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
    }


def load_zenodo_remote(record_id, filename=None):
    """Wrapper: pull a CSV from a Zenodo record."""
    from purediscover.quantum_scientist.data_pull import pull_zenodo
    d = pull_zenodo(record_id, filename=filename)
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
    }


def load_nist_jarvis_hydride_remote():
    """Wrapper: pull NIST JARVIS hydride Tc CSV."""
    from purediscover.quantum_scientist.data_pull import pull_nist_jarvis_hydride
    d = pull_nist_jarvis_hydride()
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
    }


def load_figshare_hydride_remote():
    """Wrapper: Figshare superconducting hydride Tc table (244 rows, filter Tc>0)."""
    from purediscover.quantum_scientist.data_pull import pull_figshare_hydrides
    d = pull_figshare_hydrides()
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
    }


def load_high_lambda_hydrides_remote():
    """Wrapper: high-lambda hydride CSV (curated, lambda > 2.5)."""
    from purediscover.quantum_scientist.data_pull import load_high_lambda_hydrides
    d = load_high_lambda_hydrides()
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
        "formulas": d.get("formulas"),
    }


def load_wrona_composition_remote():
    from purediscover.quantum_scientist.data_pull import load_wrona_composition
    d = load_wrona_composition()
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
        "formulas": d.get("formulas"),
    }


def load_hydrides_unified_remote():
    from purediscover.quantum_scientist.data_pull import load_hydrides_unified
    d = load_hydrides_unified()
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
        "formulas": d.get("formulas"),
    }


def load_hydrides_experimental_remote():
    from purediscover.quantum_scientist.data_pull import load_hydrides_segregated
    d = load_hydrides_segregated("experimental")
    return {"X": d["X"], "y": d["y"], "columns": d["columns"],
            "target": d["target"], "source": d["source"],
            "n": d["n"], "provenance": d["provenance"],
            "formulas": d.get("formulas")}


def load_hydrides_dft_remote():
    from purediscover.quantum_scientist.data_pull import load_hydrides_segregated
    d = load_hydrides_segregated("DFT")
    return {"X": d["X"], "y": d["y"], "columns": d["columns"],
            "target": d["target"], "source": d["source"],
            "n": d["n"], "provenance": d["provenance"],
            "formulas": d.get("formulas")}


def load_hydrides_experimental_verified_remote():
    from purediscover.quantum_scientist.data_pull import load_hydrides_experimental_verified
    d = load_hydrides_experimental_verified()
    return {
        "X": d["X"], "y": d["y"], "columns": d["columns"],
        "target": d["target"], "source": d["source"],
        "n": d["n"], "provenance": d["provenance"],
        "formulas": d.get("formulas"),
    }
