"""Fetch structures from arXiv supplementary for high-pressure hydrides.

Pipeline:
    DOI from Wrona → arXiv ID (via arxiv.org/abs lookup or doi2arxiv) →
    arXiv tarball/source → extract POSCAR/CIF
"""
import io
import re
import tarfile
import urllib.request
import urllib.parse
import gzip
import json
from pathlib import Path

CACHE = Path(".cache/structures")
CACHE.mkdir(parents=True, exist_ok=True)
UA = "purediscover/0.5 (structure-fetch)"


def _http(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def doi_to_arxiv(doi):
    """Look up arXiv ID for a DOI via export.arxiv.org."""
    if doi:
        # Normalize: strip https://doi.org/ or doi: prefix
        doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
        doi = doi.replace("https://dx.doi.org/", "").replace("doi:", "").strip()
    try:
        url = f"https://export.arxiv.org/api/query?search_query=doi:{doi}&max_results=1"
        data = _http(url).decode("utf-8", errors="replace")
        m = re.search(r"<arxiv:doi[^>]*>" + re.escape(doi) + r"</arxiv:doi>", data)
        if not m:
            return None
        m2 = re.search(r"<id>http://arxiv.org/abs/([\d.]+)</id>", data)
        return m2.group(1) if m2 else None
    except Exception:
        return None


def fetch_arxiv_source(arxiv_id):
    """Download arXiv source tarball (contains .tex + supplementary data)."""
    url = f"https://arxiv.org/e-print/{arxiv_id}"
    try:
        raw = _http(url, timeout=60)
    except Exception as e:
        print(f"  arXiv {arxiv_id}: {type(e).__name__}: {e}")
        return None

    # arXiv e-print is gzipped tarball OR gzipped single file
    try:
        decompressed = gzip.decompress(raw)
    except Exception:
        decompressed = raw

    # Try tar
    try:
        tar = tarfile.open(fileobj=io.BytesIO(decompressed))
        return tar
    except Exception:
        return None


def extract_structure_from_tar(tar, formula):
    """Look for POSCAR/CIF/xyz files and parse one matching the formula."""
    structure_files = []
    for member in tar.getmembers():
        name = member.name.lower()
        if any(name.endswith(ext) for ext in
               (".cif", ".poscar", ".vasp", ".xyz", "_poscar")):
            structure_files.append(member)

    if not structure_files:
        return None

    for member in structure_files:
        try:
            f = tar.extractfile(member)
            if f is None:
                continue
            text = f.read().decode("utf-8", errors="replace")
        except Exception:
            continue

        # Check if this file mentions the elements of our formula
        elements_in_formula = set(re.findall(r"[A-Z][a-z]?", formula))
        elements_in_file = set(re.findall(r"\b[A-Z][a-z]?\b", text))
        if not elements_in_formula.issubset(elements_in_file):
            continue

        # Try to parse as CIF or POSCAR
        from purediscover.discovery.structure_fetch import _parse_cif, _parse_poscar
        parsed = _parse_cif(text)
        if parsed is None:
            parsed = _parse_poscar(text)
        if parsed:
            return parsed

    return None


def fetch_structure_from_paper(doi, formula):
    """Top-level: try to get structure from paper supplementary."""
    arxiv_id = doi_to_arxiv(doi)
    if not arxiv_id:
        print(f"  {formula}: no arXiv ID found for DOI {doi}")
        return None

    print(f"  {formula}: found arXiv {arxiv_id}")
    tar = fetch_arxiv_source(arxiv_id)
    if tar is None:
        return None

    struct = extract_structure_from_tar(tar, formula)
    if struct:
        cache_file = CACHE / f"{formula}.json"
        cache_file.write_text(json.dumps(struct, indent=2))
        print(f"  {formula}: extracted {len(struct['species'])} atoms from arXiv")
        return struct

    print(f"  {formula}: arXiv source has no matching structure file")
    return None


# Minimal POSCAR parser
def _parse_poscar(text):
    lines = text.splitlines()
    if len(lines) < 7:
        return None
    try:
        # Line 2: scale factor
        scale = float(lines[1].split()[0])
        # Lines 3-5: lattice vectors
        lattice = []
        for i in range(2, 5):
            vec = [float(x) * scale for x in lines[i].split()[:3]]
            lattice.append(vec)
        # Line 6: element symbols
        species = lines[5].split()
        # Line 7: atom counts
        counts = [int(x) for x in lines[6].split()]
        if len(species) != len(counts):
            return None
        # Check for selective dynamics / Direct
        idx = 7
        if lines[idx].strip().startswith(("s", "S")):
            idx += 1
        coord_type = lines[idx].strip()[0]
        idx += 1
        # Read positions
        species_expanded = []
        for el, n in zip(species, counts):
            species_expanded.extend([el] * n)
        xred = []
        for i in range(idx, idx + len(species_expanded)):
            parts = lines[i].split()
            coords = [float(x) for x in parts[:3]]
            if coord_type.upper() == "C":
                # Cartesian → fractional
                import numpy as np
                M = np.array(lattice).T
                coords = list(np.linalg.solve(M, np.array(coords) * scale))
            xred.append(coords)
        return {"lattice": lattice, "species": species_expanded, "xred": xred}
    except Exception:
        return None
