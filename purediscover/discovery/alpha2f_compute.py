"""Compute lambda and omega_log from an alpha^2 F(omega) spectral function.

Does not need the paper to report lambda or omega_log — both follow from
the standard Eliashberg integrals once you have alpha^2 F.

    lambda = 2 * integral( alpha^2F(omega) / omega domega )
    omega_log = exp( (2/lambda) * integral( alpha^2F(omega) * ln(omega) / omega domega ) )

Accepts:
  - two-column text/CSV (omega in meV or cm^-1, alpha^2F value)
  - whitespace-delimited .dat
  - JSON {"omega": [...], "alpha2f": [...]}
"""
import json
from pathlib import Path
import numpy as np


def load_alpha2f(path, omega_unit="meV"):
    """Load alpha^2F from common file formats."""
    p = Path(path)
    text = p.read_text(errors="replace")

    # Try JSON
    if p.suffix == ".json":
        d = json.loads(text)
        omega = np.asarray(d.get("omega") or d.get("w") or d.get("x"), float)
        a2f = np.asarray(d.get("alpha2f") or d.get("a2f") or d.get("y"), float)
        return _apply_unit(omega, omega_unit), a2f

    # Try numeric rows
    omega, a2f = [], []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("!"):
            continue
        parts = s.replace(",", " ").split()
        if len(parts) < 2:
            continue
        try:
            w = float(parts[0])
            f = float(parts[1])
        except ValueError:
            continue
        omega.append(w)
        a2f.append(f)

    if len(omega) < 5:
        raise ValueError(f"could not parse alpha2F from {p}: {len(omega)} rows")

    return _apply_unit(np.asarray(omega, float), omega_unit), np.asarray(a2f, float)


def _apply_unit(omega, unit):
    """Convert omega to Kelvin (the natural unit for McMillan formulas)."""
    factor = {
        "meV": 11.6045,   # 1 meV = 11.6045 K
        "cm-1": 1.4388,   # 1 cm^-1 = 1.4388 K
        "cm^-1": 1.4388,
        "K": 1.0,
        "THz": 47.9924,   # 1 THz = 47.9924 K
        "Ry": 157887.0,
    }
    f = factor.get(unit)
    if f is None:
        raise ValueError(f"unknown omega unit {unit!r}")
    return omega * f


def compute_lambda_omega_log(omega_K, a2f):
    """Return (lambda, omega_log_K) from alpha^2F on omega grid.

    Both integrals are done with trapezoidal integration over the sorted grid.
    """
    order = np.argsort(omega_K)
    w = omega_K[order]
    a = a2f[order]

    # Filter non-positive omega (avoid divide-by-zero)
    mask = w > 1e-6
    w = w[mask]
    a = a[mask]

    if len(w) < 5:
        raise ValueError("need at least 5 points on positive omega grid")

    # lambda = 2 int (a/w) dw
    integrand_lambda = a / w
    lam = 2.0 * np.trapz(integrand_lambda, w)

    if lam <= 1e-9:
        raise ValueError(f"computed lambda is {lam} — grid may not contain alpha2F data")

    # omega_log = exp( (2/lambda) int (a ln(w) / w) dw )
    integrand_olog = a * np.log(w) / w
    num = 2.0 / lam * np.trapz(integrand_olog, w)
    omega_log = np.exp(num)

    return float(lam), float(omega_log)


def from_epw_out(epw_out_path):
    """Extract alpha^2F table from an EPW output file and compute lambda/omega_log."""
    text = Path(epw_out_path).read_text(errors="replace")
    # EPW writes the Eliashberg function table after "Eliashberg spectral function"
    # or "lambda...wlog..." summary lines. Two paths:
    #
    # 1. If EPW summary exists, use the reported values directly (they are the
    #    same integrals, computed by the code)
    import re
    m = re.search(r"lambda\s*[:=]\s*([\d.]+)", text)
    lam_reported = float(m.group(1)) if m else None
    m = re.search(r"wlog\s*[:=]\s*([\d.]+)", text)
    wlog_reported = float(m.group(1)) if m else None

    if lam_reported and wlog_reported:
        return lam_reported, wlog_reported, "from_epw_summary"

    # 2. Otherwise parse the raw table
    # Look for a block after "Eliashberg spectral function"
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "Eliashberg spectral function" in ln:
            start = i + 1
            break
    if start is None:
        raise ValueError(f"no alpha2F block found in {epw_out_path}")

    omega, a2f = [], []
    for ln in lines[start:start + 200]:
        s = ln.strip()
        if not s:
            break
        parts = s.split()
        if len(parts) < 2:
            continue
        try:
            omega.append(float(parts[0]))
            a2f.append(float(parts[1]))
        except ValueError:
            continue

    if len(omega) < 5:
        raise ValueError(f"could not parse alpha2F block: {len(omega)} rows")

    lam, olog = compute_lambda_omega_log(
        _apply_unit(np.asarray(omega), "meV"),
        np.asarray(a2f),
    )
    return lam, olog, "from_parsed_alpha2f"
