"""Fetch crystal structures for hydride candidates from public databases.

Sources (all no-auth):
    AFLOW (aflow.org)            — REST, has most inorganic crystals
    Materials Project (mp)       — API key required, high quality
    COD (crystallography open)   — REST, no key, experimental CIFs
    OQMD (oqmd.org)              — REST, DFT structures

The fetcher tries sources in order, returns first success.
"""
import json
import urllib.request
import urllib.parse
import re
from pathlib import Path

CACHE = Path(".cache/structures")
CACHE.mkdir(parents=True, exist_ok=True)
UA = "purediscover/0.5"


def _http(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_aflow(formula):
    """AFLOW REST. Returns dict with lattice/species/xred or None."""
    # AFLOW REST API v1
    url = (
        "https://aflowlib.duke.edu/search/API/?"
        f"aflowlib_formula({formula})," 
        "$paging(0),"
        "aflowlib_compound,AFLOWLIB_GEOMETRY"
    )
    try:
        data = _http(url).decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  AFLOW {formula}: {type(e).__name__}: {e}")
        return None

    # AFLOW returns JSONL or AURL. Try JSON first.
    try:
        obj = json.loads(data)
        if isinstance(obj, dict) and "aflowlib_compound" in obj:
            return _aflow_parse(obj)
    except json.JSONDecodeError:
        pass

    # Try line-by-line
    for line in data.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                return _aflow_parse(obj)
        except json.JSONDecodeError:
            continue

    print(f"  AFLOW {formula}: no parseable result")
    return None


def _aflow_parse(obj):
    """Extract lattice + species + positions from AFLOW response."""
    # AFLOW geometry field is base64-encoded CIF
    import base64
    geom = obj.get("AFLOWLIB_GEOMETRY") or obj.get("geometry")
    if not geom:
        return None
    try:
        cif = base64.b64decode(geom).decode("utf-8", errors="replace")
    except Exception:
        return None
    return _parse_cif(cif)


def fetch_cod(formula):
    """COD search by formula, fetch first CIF."""
    url = (
        "https://www.crystallography.net/cod/result?"
        f"formula={urllib.parse.quote(formula)}&format=json"
    )
    try:
        data = json.loads(_http(url))
    except Exception as e:
        print(f"  COD {formula}: {type(e).__name__}: {e}")
        return None

    if not isinstance(data, list) or not data:
        return None

    # Take the first COD entry
    entry = data[0]
    cod_id = entry.get("file")
    if not cod_id:
        return None
    cif_url = f"https://www.crystallography.net/cod/{cod_id}.cif"
    try:
        cif = _http(cif_url).decode("utf-8", errors="replace")
    except Exception:
        return None
    return _parse_cif(cif)


def fetch_materials_project(formula):
    """Materials Project. Requires MP_API_KEY env var."""
    import os
    key = os.environ.get("MP_API_KEY")
    if not key:
        return None
    # New MP API
    url = (
        "https://api.materialsproject.org/materials/summary/?"
        f"_fields=lattice,structure&formula={formula}"
    )
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "X-API-KEY": key,
    })
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
    except Exception as e:
        print(f"  MP {formula}: {type(e).__name__}: {e}")
        return None

    materials = data.get("data", [])
    if not materials:
        return None

    mat = materials[0]
    struct = mat.get("structure")
    if not struct:
        return None

    # MP returns structure as pymatgen dict
    return {
        "lattice": struct.get("lattice", {}).get("matrix", []),
        "species": [site["species"][0]["element"]
                    for site in struct.get("sites", [])],
        "xred": [site["abc"] for site in struct.get("sites", [])],
    }


def _parse_cif(cif_text):
    """Minimal CIF parser. Extracts lattice + fractional coords + elements.

    Not a full CIF parser — handles the common case (P1 + symmetry-expanded
    positions). Falls back to raw positions if symmetry is absent.
    """
    lines = [l.strip() for l in cif_text.splitlines()
             if l.strip() and not l.startswith("#")]

    # Cell parameters — CIF uses either _a or _cell_length_a (both legal)
    cell = {}
    tag_variants = {
        "a":     ["_cell_length_a", "_a", "_cell.a"],
        "b":     ["_cell_length_b", "_b", "_cell.b"],
        "c":     ["_cell_length_c", "_c", "_cell.c"],
        "alpha": ["_cell_angle_alpha", "_alpha", "_cell.alpha"],
        "beta":  ["_cell_angle_beta",  "_beta",  "_cell.beta"],
        "gamma": ["_cell_angle_gamma", "_gamma", "_cell.gamma"],
    }
    for key, tags in tag_variants.items():
        for tag in tags:
            for line in lines:
                m = re.match(rf"{re.escape(tag)}\s+([\d.]+)", line)
                if m:
                    cell[key] = float(m.group(1))
                    break
            if key in cell:
                break

    if len(cell) < 6:
        return None

    # Convert to lattice vectors
    import math
    a, b, c = cell["a"], cell["b"], cell["c"]
    al = math.radians(cell["alpha"])
    be = math.radians(cell["beta"])
    ga = math.radians(cell["gamma"])

    va = [a, 0, 0]
    vb = [b * math.cos(ga), b * math.sin(ga), 0]
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cz = math.sqrt(c**2 - cx**2 - cy**2)
    vc = [cx, cy, cz]

    # Loop over _atom_site rows
    # Typical columns: _atom_site_type_symbol, _atom_site_fract_x/y/z
    in_loop = False
    headers = []
    atoms = []
    for i, line in enumerate(lines):
        if line.startswith("loop_"):
            in_loop = False
            headers = []
            continue
        if line.startswith("_atom_site_"):
            headers.append(line.split()[0])
            in_loop = True
            continue
        if in_loop and headers:
            parts = line.split()
            if len(parts) < len(headers):
                continue
            row = dict(zip(headers, parts))
            try:
                el = row.get("_atom_site_type_symbol", "H")
                el = re.sub(r"[^A-Za-z]", "", el)[:2] or "H"
                fx = float(row["_atom_site_fract_x"])
                fy = float(row["_atom_site_fract_y"])
                fz = float(row["_atom_site_fract_z"])
                atoms.append((el, [fx, fy, fz]))
            except (KeyError, ValueError):
                continue

    if not atoms:
        return None

    return {
        "lattice": [va, vb, vc],
        "species": [a[0] for a in atoms],
        "xred": [a[1] for a in atoms],
    }


def fetch_any(formula, doi=None):
    """Try sources in order: local CIF → cached JSON → databases → arXiv."""
    # 1. Hand-placed CIF takes priority (user transcribed from paper)
    cache_cif = CACHE / f"{formula}.cif"
    if cache_cif.exists():
        try:
            cif_text = cache_cif.read_text()
            struct = _parse_cif(cif_text)
            if struct:
                print(f"  {formula}: using hand-placed CIF ({len(struct['species'])} atoms)")
                # Cache as JSON for faster future calls
                (CACHE / f"{formula}.json").write_text(
                    json.dumps(struct, indent=2)
                )
                return struct
        except Exception as e:
            print(f"  {formula}: local CIF parse failed: {e}")

    # 2. Cached JSON
    cache_file = CACHE / f"{formula}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            if cached:
                print(f"  {formula}: using cached JSON")
                return cached
        except Exception:
            pass

    # Try structured databases
    for name, fn in [
        ("MaterialsProject", fetch_materials_project),
        ("AFLOW", fetch_aflow),
        ("COD", fetch_cod),
    ]:
        result = fn(formula)
        if result:
            cache_file.write_text(json.dumps(result, indent=2))
            return result

    # Try arXiv supplementary
    if doi:
        try:
            from purediscover.discovery.structure_from_arxiv import fetch_structure_from_paper
            result = fetch_structure_from_paper(doi, formula)
            if result:
                return result
        except Exception as e:
            print(f"  arXiv fallback failed: {e}")

    return None


def fetch_any_old(formula):
    """Try sources in order, cache the result."""
    cache_file = CACHE / f"{formula}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            if cached:
                return cached
        except Exception:
            pass

    for name, fn in [
        ("MaterialsProject", fetch_materials_project),
        ("AFLOW", fetch_aflow),
        ("COD", fetch_cod),
    ]:
        print(f"  trying {name} for {formula}...")
        result = fn(formula)
        if result:
            cache_file.write_text(json.dumps(result, indent=2))
            print(f"  {name}: FOUND")
            return result

    print(f"  {formula}: no structure in any source")
    return None
