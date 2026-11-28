"""Download arXiv source and locate tables containing lambda/omega_log/Tc."""
import gzip, io, re, tarfile, urllib.request, urllib.parse, json
from pathlib import Path

UA = "purediscover/0.5"
CACHE = Path(".cache/arxiv_scrape")
CACHE.mkdir(parents=True, exist_ok=True)


def doi_to_arxiv(doi):
    doi = doi.replace("https://doi.org/", "").replace("doi:", "").strip()
    url = f"https://export.arxiv.org/api/query?search_query=doi:{doi}&max_results=1"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    m = re.search(r"<id>http://arxiv.org/abs/([\d.]+)</id>", text)
    return m.group(1) if m else None


def fetch_source(arxiv_id):
    cache = CACHE / f"{arxiv_id}.tar.gz"
    if cache.exists():
        return cache.read_bytes()
    url = f"https://arxiv.org/e-print/{arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except Exception as e:
        print(f"  arxiv {arxiv_id}: download failed: {e}")
        return None
    cache.write_bytes(data)
    return data


def extract_tex(data):
    """Extract .tex files from arXiv source (tar.gz or single gzipped .tex)."""
    try:
        decompressed = gzip.decompress(data)
    except Exception:
        decompressed = data
    try:
        tar = tarfile.open(fileobj=io.BytesIO(decompressed))
        texts = []
        for m in tar.getmembers():
            if m.name.endswith(".tex"):
                f = tar.extractfile(m)
                if f:
                    texts.append(f.read().decode("utf-8", errors="replace"))
        return texts
    except Exception:
        # Single .tex file, gzipped
        return [decompressed.decode("utf-8", errors="replace")]


def find_tables_with_lambda(texts):
    """Return tables (as text blocks) that mention lambda + omega."""
    hits = []
    for t in texts:
        # Split on table environments
        blocks = re.split(r"\\begin\{table\*?\}", t)
        for i, b in enumerate(blocks[1:], 1):
            body = b.split("\\end{table", 1)[0]
            has_lambda = bool(re.search(r"\\(?:lambda|lam)\b", body, re.I))
            has_omega = bool(re.search(r"\\(?:omega|wlog|omega_log|omega_ln)", body, re.I))
            has_tc = bool(re.search(r"T_?c|T_\{c\}|critical", body, re.I))
            if has_lambda and has_omega and has_tc:
                hits.append((i, body))
    return hits


def scrape_doi(doi, formula):
    arxiv_id = doi_to_arxiv(doi)
    if not arxiv_id:
        print(f"  {formula}: no arXiv ID for {doi}")
        return None
    print(f"  {formula}: arXiv {arxiv_id}")
    data = fetch_source(arxiv_id)
    if not data:
        return None
    texts = extract_tex(data)
    hits = find_tables_with_lambda(texts)
    if not hits:
        print(f"  {formula}: no matching table found in {len(texts)} tex files")
        return None
    print(f"  {formula}: {len(hits)} candidate table(s)")
    for i, body in hits:
        print(f"    --- table #{i} preview ---")
        print("    " + body[:400].replace("\n", "\n    "))
    return hits


if __name__ == "__main__":
    import sys
    doi = sys.argv[1] if len(sys.argv) > 1 else "10.1103/PhysRevB.98.100102"
    formula = sys.argv[2] if len(sys.argv) > 2 else "LaH10"
    scrape_doi(doi, formula)
