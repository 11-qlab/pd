"""Search Materials Cloud for alpha2F data by compound formula."""
import json
import urllib.request
import urllib.parse
from pathlib import Path

UA = "purediscover/0.5 (materialscloud-search)"
BASE = "https://archive.materialscloud.org/api/records"


def search_mc(query, size=20):
    """Search Materials Cloud records. Returns list of {id, title, doi, files}."""
    url = f"{BASE}?q={urllib.parse.quote(query)}&size={size}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
    except Exception as e:
        print(f"[mc] search failed: {e}")
        return []

    hits = data.get("hits", {}).get("hits", [])
    results = []
    for h in hits:
        meta = h.get("metadata", {})
        files = h.get("files", []) or meta.get("files", [])
        results.append({
            "id": h.get("id", ""),
            "title": meta.get("title", ""),
            "doi": meta.get("doi", ""),
            "files": [f.get("key", "") for f in files] if files else [],
        })
    return results


def find_alpha2f(formula):
    """Search for a compound, return any records that likely have alpha2F."""
    hits = search_mc(formula)
    candidates = []
    for h in hits:
        # Filter by formula in title or presence of a2f/alpha file
        in_title = formula.lower() in h["title"].lower()
        has_a2f = any(".dat" in f.lower() or "a2f" in f.lower()
                       or "alpha" in f.lower() for f in h["files"])
        if in_title or has_a2f:
            candidates.append(h)
    return candidates


if __name__ == "__main__":
    import sys
    formula = sys.argv[1] if len(sys.argv) > 1 else "LaH10"
    print(f"Searching Materials Cloud for: {formula}")
    for h in find_alpha2f(formula):
        print(f"  {h['doi']}  {h['title'][:70]}")
        print(f"    files: {h['files'][:5]}")
