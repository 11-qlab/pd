"""Autonomous paper finder — arXiv search based on agenda gaps.

Takes a query, returns DOIs/PDFs of candidate papers. Downloads the PDF
for offline extraction with pdf_extract.py.

Usage:
    python3 -m purediscover.discovery.paper_finder \
        --query "hydride superconductor Tc experimental pressure" \
        --max 10 --download
"""
import argparse
import json
import re
import urllib.request
import urllib.parse
from pathlib import Path

ARXIV_API = "https://export.arxiv.org/api/query"
PDF_DIR = Path(".cache/paper_pdfs")
PDF_DIR.mkdir(parents=True, exist_ok=True)
UA = "purediscover/0.5"


def search_arxiv(query, max_results=10):
    """Search arXiv. Returns list of {id, title, abstract, pdf_url, published}."""
    url = (
        f"{ARXIV_API}?search_query={urllib.parse.quote(query)}"
        f"&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
    )
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        xml = r.read().decode("utf-8", errors="replace")

    entries = re.findall(r"<entry>(.*?)</entry>", xml, re.DOTALL)
    results = []
    for e in entries:
        arxiv_id = re.search(r"<id>http://arxiv.org/abs/([^<]+)</id>", e)
        title = re.search(r"<title>(.*?)</title>", e, re.DOTALL)
        abstract = re.search(r"<summary>(.*?)</summary>", e, re.DOTALL)
        published = re.search(r"<published>([^<]+)</published>", e)
        if not arxiv_id:
            continue
        aid = arxiv_id.group(1).strip()
        results.append({
            "arxiv_id": aid,
            "title": (title.group(1) if title else "").strip().replace("\n", " "),
            "abstract": (abstract.group(1) if abstract else "").strip().replace("\n", " "),
            "published": published.group(1) if published else "",
            "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf",
            "abs_url": f"https://arxiv.org/abs/{aid}",
        })
    return results


def download_pdf(arxiv_id):
    """Download PDF of an arXiv paper."""
    out = PDF_DIR / f"{arxiv_id.replace('/', '_')}.pdf"
    if out.exists() and out.stat().st_size > 10_000:
        return out
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) < 10_000:
            return None
        out.write_bytes(data)
        return out
    except Exception as e:
        print(f"  download failed: {e}")
        return None


def classify_relevance(result):
    """Score relevance to 'experimental hydride Tc with λ and ω_log'."""
    text = (result["title"] + " " + result["abstract"]).lower()
    score = 0
    if "hydride" in text or "superhydride" in text: score += 3
    if "superconduct" in text: score += 2
    if "experiment" in text or "measure" in text or "synthes" in text: score += 2
    if "lambda" in text or "λ" in text or "electron-phonon" in text: score += 1
    if "theoretical" in text or "predict" in text or "dft" in text: score -= 1
    if "room temperature" in text or "room-temperature" in text: score += 1
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--max", type=int, default=10)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default=".cache/discovery/papers.json")
    args = ap.parse_args()

    print(f"[find] query: {args.query}")
    results = search_arxiv(args.query, args.max)
    print(f"[find] {len(results)} results\n")

    # Score and sort
    for r in results:
        r["score"] = classify_relevance(r)
    results.sort(key=lambda r: -r["score"])

    for i, r in enumerate(results, 1):
        print(f"{i:2d}. [{r['score']:+d}] {r['published'][:10]}  {r['arxiv_id']}")
        print(f"    {r['title'][:90]}")
        if args.download and r["score"] >= 5:
            pdf = download_pdf(r["arxiv_id"])
            r["pdf_path"] = str(pdf) if pdf else None
            if pdf:
                print(f"    → downloaded {pdf.name}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\n[find] wrote {args.out}")


if __name__ == "__main__":
    main()
